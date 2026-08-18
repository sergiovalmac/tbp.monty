# Copyright 2026 Thousand Brains Project
# Copyright (c) Microsoft Corporation.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import importlib
import logging
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from tbp.monty.frameworks.actions.actions import (
    LookDown,
    LookUp,
    MoveForward,
    MoveTangentially,
    OrientHorizontal,
    OrientVertical,
    SetAgentPose,
    SetSensorRotation,
    TurnLeft,
    TurnRight,
)
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.sensors import SensorConfig, SensorID
from tbp.monty.math import QuaternionWXYZ, VectorXYZ
from tbp.monty.simulators.mujoco.actions import SetGripperState
from tbp.monty.simulators.mujoco.agents import (
    DEFAULT_CAMERA_FOVH,
    Embodiment,
    zoom_fovy,
)
from tbp.monty.simulators.mujoco.inverse_kinematics import (
    ik_solve_damped_ls,
    ik_solve_incremental,
)

if TYPE_CHECKING:
    from tbp.monty.simulators.mujoco import MuJoCoSimulator

logger = logging.getLogger(__name__)

ROBOT_AGENT_PREFIX = "robot:"

# Namespace prefix applied to a mounted gripper's bodies/joints/actuators
# when it is composed into the arm spec, keeping names from clashing.
GRIPPER_NAMESPACE = "gripper/"

# Grasp/tool-center point in the gripper base frame (between the fingers,
# along the +Z approach axis), used to aim the wrist camera and detect
# grasps. Matches the 2F-85's finger reach (~15 cm).
GRIPPER_TCP_OFFSET = (0.0, 0.0, 0.15)

# Mounting offset of the wrist camera in the gripper base frame: off to the
# side and slightly back from the fingers so they don't occlude the grasp.
WRIST_CAMERA_OFFSET = (0.06, 0.0, 0.04)

# Kinematic grasp: max distance (m) from the TCP within which an object is
# captured on close, plus the commanded finger actuator ctrl and the
# (approximate) closed driver-joint angle used for a visible finger motion.
GRASP_DISTANCE_THRESHOLD = 0.1
GRIPPER_CLOSED_CTRL = 255.0
GRIPPER_OPEN_CTRL = 0.0
GRIPPER_CLOSED_DRIVER_ANGLE = 0.7


def _quat_wxyz_to_xyzw(rotation_quat) -> tuple[float, float, float, float]:
    """Normalize a quaternion (tuple or numpy-quaternion) to scipy's XYZW order.

    Returns:
        The quaternion as an ``(x, y, z, w)`` tuple.
    """
    if hasattr(rotation_quat, "w"):
        return (
            float(rotation_quat.x),
            float(rotation_quat.y),
            float(rotation_quat.z),
            float(rotation_quat.w),
        )
    w, x, y, z = rotation_quat
    return (float(x), float(y), float(z), float(w))


def rotation_from_quat(quat) -> Rotation:
    """Create a scipy rotation from a ``(w, x, y, z)`` quaternion.

    Returns:
        The equivalent scipy ``Rotation``.
    """
    quat = np.asarray(quat)
    return Rotation.from_quat(quat[..., [1, 2, 3, 0]])


def rotation_as_quat(rot: Rotation) -> np.ndarray:
    """Return the ``(w, x, y, z)`` quaternion for a scipy rotation."""
    return rot.as_quat()[..., [3, 0, 1, 2]]


class RobotAgentBase(Embodiment):
    """Base class for robot-controlled agents using inverse kinematics.

    Attaches cameras to a "virtual" body that tracks the robot's
    end-effector.  On every action the desired end-effector pose is computed
    with the same math as the corresponding free-floating agent, then solved
    for joint positions using damped least-squares IK.

    Subclasses add the action methods appropriate for their policy
    (e.g. look/turn for :class:`RobotDistantAgent`, orient/tangential for
    :class:`RobotSurfaceAgent`).

    Args:
        simulator: The parent MuJoCo simulator.
        agent_id: Unique identifier for this agent.
        sensor_configs: Camera/sensor configuration per sensor ID.
        robot_name: Robot identifier, e.g. ``"robot:ur5e"``.
        position: Initial position (overridden by forward kinematics on
            reset when *home_qpos* is provided).
        rotation: Initial rotation (overridden by forward kinematics on
            reset when *home_qpos* is provided).
        ik_method: Which IK solver to use (``"damped_ls"`` or
            ``"incremental"``).
        ik_args: Parameters forwarded to the IK solver.  Required keys
            depend on the chosen *ik_method*.
        ee_site_name: Name of the MuJoCo site that marks the end-effector.
        ee_rotation_offset: Quaternion (WXYZ) rotating the EE frame so the
            camera looks outward.
        home_qpos: Joint angles to set on reset.  If ``None`` all joints
            start at zero.
    """

    def __init__(
        self,
        simulator: MuJoCoSimulator,
        agent_id: AgentID,
        sensor_configs: dict[SensorID, SensorConfig],
        robot_name: str,
        position: VectorXYZ,
        rotation: QuaternionWXYZ,
        ik_method: str,
        ik_args: dict,
        ee_site_name: str = "attachment_site",
        ee_rotation_offset: QuaternionWXYZ = (0.0, 1.0, 0.0, 0.0),
        home_qpos: tuple[float, ...] | None = None,
        gripper_name: str | None = None,
        wrist_sensor_configs: dict[SensorID, SensorConfig] | None = None,
    ):
        # Load the robot MJCF into the spec before the base class adds the
        # agent body.  ``spec.from_file`` replaces the spec contents, so this
        # must happen first; then ``super().__init__`` appends the camera body
        # on top of the robot.
        self._load_robot_into_spec(simulator, robot_name)

        # Optionally mount a gripper (e.g. ``"robotiq_2f85_v4"``) onto the
        # arm's end-effector flange. This composes the gripper's kinematic
        # tree, actuators, tendons and contacts into the spec under
        # ``GRIPPER_NAMESPACE`` so the arm is still driven by IK while the
        # gripper rides along.
        self._gripper_name = gripper_name
        self._gripper_namespace = GRIPPER_NAMESPACE if gripper_name else None
        if gripper_name:
            self._attach_gripper(simulator, gripper_name, ee_site_name)

        # Wrist cameras live on the gripper, not the agent sensor body, so
        # they are registered as world-frame sensors (the base class skips
        # creating their cameras and reads their pose from the model).
        self._wrist_sensor_configs = dict(wrist_sensor_configs or {})
        if self._wrist_sensor_configs and not gripper_name:
            raise ValueError(
                "wrist_sensor_configs requires a gripper_name to mount the cameras on."
            )
        all_sensor_configs = {**sensor_configs, **self._wrist_sensor_configs}

        super().__init__(
            simulator,
            agent_id,
            all_sensor_configs,
            position,
            rotation,
            world_frame_sensor_ids=set(self._wrist_sensor_configs),
        )

        # Mount the wrist camera(s) on the gripper now that it is attached.
        if self._wrist_sensor_configs:
            self._add_wrist_cameras(simulator)
        self._robot_name = robot_name
        self._ee_site_name = ee_site_name
        self._ee_rotation_offset = Rotation.from_quat(
            [
                ee_rotation_offset[1],
                ee_rotation_offset[2],
                ee_rotation_offset[3],
                ee_rotation_offset[0],
            ]
        )
        self._ik_method = ik_method
        self._ik_args = ik_args
        self._home_qpos = home_qpos

        # Populated lazily after the model is compiled with robot bodies.
        self._robot_initialized = False
        self._ee_site_id: int = -1
        self._robot_joint_ids: list[int] = []
        self._robot_dof_ids: list[int] = []
        self._robot_qpos_addrs: list[int] = []
        self._gripper_root_body_id: int = -1
        # Kinematic grasp state: a captured object's free-joint qpos
        # address and its pose relative to the gripper base.
        self._gripper_closed = False
        self._held_object_qadr: int | None = None
        self._held_object_body_id: int | None = None
        self._held_rel_pos: np.ndarray | None = None
        self._held_rel_rot: np.ndarray | None = None

    @staticmethod
    def _load_robot_into_spec(simulator: MuJoCoSimulator, robot_name: str) -> None:
        """Load a robot MJCF into the simulator's spec.

        This uses ``spec.from_file`` which replaces the spec contents, so it
        must be called before any other bodies (agents, objects) are added.

        Args:
            simulator: The simulator whose spec will be populated.
            robot_name: Robot identifier, e.g. ``"robot:ur5e"``.

        Raises:
            ValueError: If no robot description module exists for *robot_name*.
        """
        bare_name = (
            robot_name[len(ROBOT_AGENT_PREFIX) :]
            if robot_name.startswith(ROBOT_AGENT_PREFIX)
            else robot_name
        )
        module_name = f"robot_descriptions.{bare_name}_mj_description"
        try:
            mod = importlib.import_module(module_name)
        except ModuleNotFoundError as e:
            raise ValueError(
                f"Robot description not found for {bare_name!r}. "
                f"Expected module {module_name} from the robot_descriptions "
                f"package."
            ) from e

        simulator.spec = mujoco.MjSpec.from_file(str(mod.MJCF_PATH))

        # Remove keyframes — their qpos sizes are for the original model and
        # become invalid once additional bodies (e.g. agents) are added.
        for key in list(simulator.spec.keys):
            simulator.spec.delete(key)

    @staticmethod
    def _attach_gripper(
        simulator: MuJoCoSimulator,
        gripper_name: str,
        mount_site_name: str,
    ) -> None:
        """Mount a gripper MJCF onto the arm's end-effector flange.

        Loads the gripper description and attaches its kinematic tree
        (joints, actuators, tendons, contacts) into ``simulator.spec``
        under ``GRIPPER_NAMESPACE``, positioned at the arm's
        *mount_site_name* site. A ``tcp`` site is added at the grasp point
        between the fingers.

        Args:
            simulator: The simulator whose spec already holds the arm.
            gripper_name: Gripper identifier, e.g. ``"robotiq_2f85_v4"``.
            mount_site_name: Name of the arm site to mount the gripper on.

        Raises:
            ValueError: If the gripper description module is not found.
        """
        bare_name = (
            gripper_name[len(ROBOT_AGENT_PREFIX) :]
            if gripper_name.startswith(ROBOT_AGENT_PREFIX)
            else gripper_name
        )
        module_name = f"robot_descriptions.{bare_name}_mj_description"
        try:
            mod = importlib.import_module(module_name)
        except ModuleNotFoundError as e:
            raise ValueError(
                f"Gripper description not found for {bare_name!r}. "
                f"Expected module {module_name} from the robot_descriptions "
                f"package."
            ) from e

        gripper_spec = mujoco.MjSpec.from_file(str(mod.MJCF_PATH))
        for key in list(gripper_spec.keys):
            gripper_spec.delete(key)

        # Attach the gripper's root body at a frame matching the arm's
        # flange site, namespacing all of its elements.
        mount_site = simulator.spec.site(mount_site_name)
        frame = mount_site.parent.add_frame(pos=mount_site.pos, quat=mount_site.quat)
        frame.attach_body(gripper_spec.worldbody, GRIPPER_NAMESPACE, "")

        # Tool-center-point site at the grasp location between the fingers.
        gripper_base = simulator.spec.body(f"{GRIPPER_NAMESPACE}base")
        tcp_site = gripper_base.add_site(
            name=f"{GRIPPER_NAMESPACE}tcp", pos=GRIPPER_TCP_OFFSET
        )
        # Functional anchor only (grasp distance + wrist-camera aim), so
        # keep it invisible instead of rendering as a stray marker sphere.
        tcp_site.rgba = (0.0, 0.0, 0.0, 0.0)

    def _add_wrist_cameras(self, simulator: MuJoCoSimulator) -> None:
        """Mount the wrist camera(s) on the gripper, aimed at the grasp point.

        Each wrist camera is attached to the gripper base body and oriented
        to look at the tool-center-point between the fingers, so it observes
        whatever the gripper is holding.

        Args:
            simulator: The simulator whose spec holds the mounted gripper.
        """
        gripper_base = simulator.spec.body(f"{GRIPPER_NAMESPACE}base")
        for sensor_id, sensor_cfg in self._wrist_sensor_configs.items():
            # Per-camera mount offset in the gripper base frame. A non-zero
            # ``position`` in the sensor config places the camera there;
            # an omitted or zero position falls back to the default
            # WRIST_CAMERA_OFFSET. A side/diagonal offset avoids the fingers
            # occluding the view.
            pos = getattr(sensor_cfg, "position", None)
            cam_pos = (
                tuple(pos) if pos is not None and any(pos) else WRIST_CAMERA_OFFSET
            )
            quat = self._look_at_quat(cam_pos, GRIPPER_TCP_OFFSET)
            gripper_base.add_camera(
                name=f"{self.id}.{sensor_id}",
                pos=cam_pos,
                quat=quat,
                fovy=zoom_fovy(
                    base_fovh=DEFAULT_CAMERA_FOVH,
                    resolution=sensor_cfg.resolution,
                    zoom=sensor_cfg.zoom,
                ),
            )

    @staticmethod
    def _look_at_quat(
        cam_pos: VectorXYZ,
        target: VectorXYZ,
        up_hint: VectorXYZ = (0.0, 0.0, 1.0),
    ) -> QuaternionWXYZ:
        """Quaternion orienting a camera at *cam_pos* to look at *target*.

        MuJoCo cameras look along their local -Z axis with +Y up. Returns a
        ``(w, x, y, z)`` quaternion in the camera's parent frame.

        Returns:
            The look-at orientation as a ``(w, x, y, z)`` quaternion.
        """
        forward = np.array(target, dtype=float) - np.array(cam_pos, dtype=float)
        forward = forward / np.linalg.norm(forward)
        z_axis = -forward
        up = np.array(up_hint, dtype=float)
        x_axis = np.cross(up, z_axis)
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = np.cross(np.array([0.0, 1.0, 0.0]), z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        rot = Rotation.from_matrix(np.column_stack([x_axis, y_axis, z_axis]))
        quat = rotation_as_quat(rot)
        return (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))

    # ------------------------------------------------------------------
    # Lazy robot discovery
    # ------------------------------------------------------------------

    @property
    def class_name(self) -> str:
        """The concrete agent class name, used in log messages."""
        return type(self).__name__

    def _init_robot(self) -> bool:
        """Discover robot joints and EE site after model compilation.

        Returns:
            ``True`` if the robot was successfully initialised.
        """
        if self._robot_initialized:
            return True

        model = self.sim.model
        try:
            self._ee_site_id = model.site(self._ee_site_name).id
        except KeyError:
            return False

        # Walk up from EE site body to find the robot's root body.
        ee_body_id = model.site_bodyid[self._ee_site_id]
        robot_root = ee_body_id
        while model.body_parentid[robot_root] != 0:
            robot_root = model.body_parentid[robot_root]

        # Collect joints that belong to the robot subtree.
        agent_jnt_ids = {self.agent_joint.id, self.pitch_joint.id}
        self._robot_joint_ids = []
        self._robot_dof_ids = []
        self._robot_qpos_addrs = []

        # Resolve the mounted-gripper subtree root (if any) so its
        # finger joints are excluded from the arm IK solve.
        gripper_root = -1
        if self._gripper_namespace is not None:
            try:
                gripper_root = model.body(f"{self._gripper_namespace}base").id
            except KeyError:
                gripper_root = -1
        self._gripper_root_body_id = gripper_root

        for i in range(model.njnt):
            if i in agent_jnt_ids:
                continue
            body_id = model.jnt_bodyid[i]
            if gripper_root != -1 and self._is_descendant_of(body_id, gripper_root):
                continue
            if self._is_descendant_of(body_id, robot_root):
                self._robot_joint_ids.append(i)
                self._robot_dof_ids.append(model.jnt_dofadr[i])
                self._robot_qpos_addrs.append(model.jnt_qposadr[i])

        if not self._robot_joint_ids:
            logger.warning("%s: no robot joints found", self.class_name)
            return False

        self._robot_initialized = True
        logger.info(
            "%s: discovered %d robot joints, EE site '%s'",
            self.class_name,
            len(self._robot_joint_ids),
            self._ee_site_name,
        )
        return True

    def _is_descendant_of(self, body_id: int, ancestor_id: int) -> bool:
        """Check whether *body_id* is a descendant of *ancestor_id*.

        Returns:
            ``True`` if *body_id* is *ancestor_id* or below it in the tree.
        """
        while body_id != 0:
            if body_id == ancestor_id:
                return True
            body_id = self.sim.model.body_parentid[body_id]
        return False

    # ------------------------------------------------------------------
    # Inverse kinematics
    # ------------------------------------------------------------------

    def _ik_solve(self, target_pos: np.ndarray, target_mat: np.ndarray) -> None:
        """Solve IK for the desired end-effector pose.

        Dispatches to either the simple damped least-squares solver or the
        incremental substep solver based on ``self._ik_method``.

        Args:
            target_pos: Desired end-effector world position (3,).
            target_mat: Desired end-effector world rotation matrix (3, 3).

        Raises:
            ValueError: If ``self._ik_method`` is not a known solver.
        """
        solvers = {
            "damped_ls": ik_solve_damped_ls,
            "incremental": ik_solve_incremental,
        }
        solver = solvers.get(self._ik_method)
        if solver is None:
            raise ValueError(
                f"Unknown ik_method {self._ik_method!r}. "
                f"Expected one of {list(solvers)}."
            )
        solver(
            model=self.sim.model,
            data=self.sim.data,
            target_pos=target_pos,
            target_mat=target_mat,
            ee_site_id=self._ee_site_id,
            robot_dof_ids=self._robot_dof_ids,
            robot_joint_ids=self._robot_joint_ids,
            robot_qpos_addrs=self._robot_qpos_addrs,
            **self._ik_args,
        )

    # ------------------------------------------------------------------
    # Agent body ↔ end-effector synchronisation
    # ------------------------------------------------------------------

    def _get_desired_ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Combine free-joint rotation and pitch hinge into a single EE target.

        The agent body carries the ``ee_rotation_offset`` so that the camera
        looks outward.  Before sending the target to the IK solver we undo
        the offset to get the physical EE orientation.

        Returns:
            ``(position, rotation_matrix)`` — the desired world-frame EE pose.
        """
        pos = np.array(self.position)
        agent_rot = rotation_from_quat(self.rotation)
        pitch_addr = self.sim.model.jnt_qposadr[self.pitch_joint.id]
        pitch_angle = self.sim.data.qpos[pitch_addr]
        pitch_rot = Rotation.from_euler("x", pitch_angle)
        combined = agent_rot * pitch_rot * self._ee_rotation_offset.inv()
        return pos, combined.as_matrix()

    def _sync_agent_to_ee(
        self,
        sync_position: bool = False,
        sync_rotation: bool = False,
    ) -> None:
        """Optionally sync the virtual camera body to the actual EE pose.

        By default neither position nor rotation is synced from the real
        end-effector.  The body pose is left as set by the action methods
        so the orbit math exactly mirrors :class:`SurfaceAgent` behaviour
        and tiny IK position residuals do not accumulate over time.

        During :meth:`reset` both flags are set to ``True`` so that the
        body starts in the correct pose derived from forward kinematics.
        """
        mujoco.mj_forward(self.sim.model, self.sim.data)

        if sync_position:
            ee_pos = self.sim.data.site_xpos[self._ee_site_id].copy()
            self.position = tuple(ee_pos)

        if sync_rotation:
            ee_mat = self.sim.data.site_xmat[self._ee_site_id].reshape(3, 3)
            camera_rot = Rotation.from_matrix(ee_mat) * self._ee_rotation_offset
            pitch_addr = self.sim.model.jnt_qposadr[self.pitch_joint.id]
            pitch_angle = self.sim.data.qpos[pitch_addr]
            pitch_rot = Rotation.from_euler("x", pitch_angle)
            free_joint_rot = camera_rot * pitch_rot.inv()
            self.rotation = rotation_as_quat(free_joint_rot)

    def _move_along_local_axis(self, distance: float, axis: int) -> None:
        """Translate ``self.position`` along a local body axis.

        Args:
            distance: Signed distance to move (metres).
            axis: Local axis index (0=x, 1=y, 2=z).
        """
        direction = np.zeros(3)
        direction[axis] = distance
        agent_rot = rotation_from_quat(self.rotation)
        world_delta = agent_rot.apply(direction)
        self.position = tuple(np.array(self.position) + world_delta)

    def _actuate_yaw(self, degrees: float) -> None:
        """Rotate ``self.rotation`` about the agent body's local Y (up) axis.

        Positive ``degrees`` rotates left, mirroring the convention used by
        :class:`DistantAgent` actions.
        """
        delta = Rotation.from_euler("y", np.deg2rad(degrees))
        current = rotation_from_quat(self.rotation)
        self.rotation = rotation_as_quat(current * delta)

    def _actuate_pitch_body(self, degrees: float) -> None:
        """Rotate ``self.rotation`` about the agent body's local X axis.

        Mirrors :meth:`Embodiment.pitch` used by :class:`SurfaceAgent` for
        OrientVertical: it tilts the whole camera body, unlike
        :meth:`_actuate_pitch`, which moves the sensor pitch hinge (used by
        LookUp/LookDown). Positive ``degrees`` matches the
        ``SurfaceAgent.actuate_orient_vertical`` sign convention.
        """
        delta = Rotation.from_euler("x", np.deg2rad(degrees))
        current = rotation_from_quat(self.rotation)
        self.rotation = rotation_as_quat(current * delta)

    def _actuate_pitch(self, degrees: float) -> None:
        """Increment the pitch hinge joint by ``degrees``.

        Positive ``degrees`` tilts the camera up (matches LookUp semantics).
        """
        pitch_addr = self.sim.model.jnt_qposadr[self.pitch_joint.id]
        self.sim.data.qpos[pitch_addr] += np.deg2rad(degrees)

    def _solve_and_sync(self) -> None:
        """IK-solve for the desired EE pose.

        The body position and rotation are left as set by the action
        methods — only the robot joints are updated.  A forward-kinematics
        pass is run so that subsequent sensor renders reflect the new joint
        configuration.
        """
        target_pos, target_mat = self._get_desired_ee_pose()
        self._ik_solve(target_pos, target_mat)
        mujoco.mj_forward(self.sim.model, self.sim.data)
        self._update_held_object()

    # ------------------------------------------------------------------
    # Surface-agent actions (same intent, routed through IK)
    # ------------------------------------------------------------------

    def actuate_move_forward(self, action: MoveForward) -> None:
        self._init_robot()
        self._move_along_local_axis(-action.distance, 2)
        self._solve_and_sync()

    def actuate_turn_right(self, action: TurnRight) -> None:
        self._init_robot()
        self._actuate_yaw(-action.rotation_degrees)
        self._solve_and_sync()

    def actuate_turn_left(self, action: TurnLeft) -> None:
        self._init_robot()
        self._actuate_yaw(action.rotation_degrees)
        self._solve_and_sync()

    def actuate_set_sensor_rotation(self, action: SetSensorRotation) -> None:
        """Set the sensor body's rotation relative to the agent body.

        The sensor body in this embodiment has a single hinge (the pitch
        joint) about its local X axis, so we extract the X component of the
        requested quaternion and use it as the hinge angle. The agent body
        pose is left unchanged; the IK solver then drives the robot joints
        so the EE matches the new combined (body * pitch) pose.
        """
        self._init_robot()
        rot = Rotation.from_quat(_quat_wxyz_to_xyzw(action.rotation_quat))
        # Extract intrinsic X (pitch). For the typical inputs (identity or a
        # pure pitch rotation) this is exact; for arbitrary rotations only the
        # pitch component can be represented by the single hinge.
        pitch_angle = rot.as_euler("xyz")[0]
        pitch_addr = self.sim.model.jnt_qposadr[self.pitch_joint.id]
        self.sim.data.qpos[pitch_addr] = float(pitch_angle)
        self._solve_and_sync()

    def actuate_set_agent_pose(self, action: SetAgentPose) -> None:
        """Jump the agent body to an absolute world pose and IK-solve.

        The pitch hinge is zeroed so the requested rotation fully describes the
        camera orientation. The robot joints are then driven so the EE matches
        the new virtual-body pose.
        """
        self._init_robot()
        self.position = tuple(action.location)
        x, y, z, w = _quat_wxyz_to_xyzw(action.rotation_quat)
        self.rotation = (w, x, y, z)
        pitch_addr = self.sim.model.jnt_qposadr[self.pitch_joint.id]
        self.sim.data.qpos[pitch_addr] = 0.0
        self._solve_and_sync()

    def actuate_look_up(self, action: LookUp) -> None:
        self._init_robot()
        self._actuate_pitch(action.rotation_degrees)
        self._solve_and_sync()

    def actuate_look_down(self, action: LookDown) -> None:
        self._init_robot()
        self._actuate_pitch(-action.rotation_degrees)
        self._solve_and_sync()

    # ------------------------------------------------------------------
    # Gripper (kinematic grasp)
    # ------------------------------------------------------------------

    def actuate_set_gripper_state(self, action: SetGripperState) -> None:
        """Open or close the gripper, capturing/releasing a nearby object.

        Closing drives the finger actuator and, if a graspable object lies
        within ``GRASP_DISTANCE_THRESHOLD`` of the tool-center-point,
        kinematically attaches it so it rides with the gripper. Opening
        releases any held object.
        """
        self._init_robot()
        if self._gripper_namespace is None:
            logger.warning(
                "%s: no gripper mounted; ignoring SetGripperState",
                self.class_name,
            )
            return
        self._set_finger_ctrl(action.closed)
        if action.closed:
            self._attach_nearest_object()
        else:
            self._held_object_qadr = None
            self._held_object_body_id = None
        self._gripper_closed = action.closed
        mujoco.mj_forward(self.sim.model, self.sim.data)
        self._update_held_object()

    def grasp(self) -> bool:
        """Capture the nearest graspable object at the current gripper pose.

        Records a kinematic attachment so the object rides with the gripper.
        Unlike :meth:`actuate_set_gripper_state`, this does **not** change
        the finger pose, so a caller can first pose the fingers (e.g. close
        them onto the object) and then lock in the grasp.

        Returns:
            ``True`` if an object was captured.
        """
        self._init_robot()
        if self._gripper_namespace is None:
            return False
        self._attach_nearest_object()
        self._gripper_closed = self._held_object_qadr is not None
        self._update_held_object()
        return self._held_object_qadr is not None

    def close_fingers(self, close: float | str | None = None) -> None:
        """Kinematically pose the gripper fingers to hold the object.

        The simulator is kinematic (``mj_forward``, no dynamics), so the
        finger linkage does not close by simply commanding the actuator.
        This settles the gripper closing on empty space with a short
        dynamics rollout, records the finger-joint trajectory (restoring
        state afterwards), then kinematically applies the pose matching the
        requested closure. Any held object is re-slaved to the gripper.

        Args:
            close: ``None`` leaves the fingers unchanged. A float in
                ``[0, 1]`` closes to that fraction of a full close.
                ``"fit"`` closes just enough to touch the held object.

        Raises:
            ValueError: If *close* is a string other than ``"fit"``.
        """
        if close is None or self._gripper_namespace is None:
            return
        if isinstance(close, str) and close != "fit":
            raise ValueError(f"close must be a fraction, 'fit', or None; got {close!r}")
        self._init_robot()
        addrs, trajectory = self._capture_close_trajectory()
        if not trajectory:
            return
        if isinstance(close, str):
            index = self._close_fit_index(trajectory)
        else:
            frac = min(max(float(close), 0.0), 1.0)
            index = round(frac * (len(trajectory) - 1))
        self._apply_gripper_qpos(addrs, trajectory[index][1])
        self._gripper_closed = index > 0
        self._update_held_object()

    def _gripper_joint_addrs(self) -> list[int]:
        """Qpos addresses of every joint belonging to the gripper.

        Returns:
            The qpos addresses of the gripper's joints.
        """
        model = self.sim.model
        addrs = []
        for j in range(model.njnt):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if name.startswith(self._gripper_namespace):
                addrs.append(int(model.jnt_qposadr[j]))
        return addrs

    def _pad_separation(self) -> float:
        """World distance between the two finger pads.

        Returns:
            The distance between the left and right pad bodies.
        """
        model, data = self.sim.model, self.sim.data
        ns = self._gripper_namespace
        lpad = model.body(f"{ns}left_pad").id
        rpad = model.body(f"{ns}right_pad").id
        return float(np.linalg.norm(data.xpos[lpad] - data.xpos[rpad]))

    def _capture_close_trajectory(
        self, steps: int = 800, samples: int = 40
    ) -> tuple[list[int], list[tuple[float, np.ndarray]]]:
        """Settle the gripper closing on empty space and record poses.

        Returns ``(joint_addrs, trajectory)`` where trajectory is a list of
        ``(pad_separation, gripper_qpos)`` from open to closed. The full
        simulator state is restored before returning.

        Args:
            steps: Number of dynamics steps to settle the close.
            samples: Approximate number of trajectory snapshots to record.

        Returns:
            The gripper joint qpos addresses and the recorded trajectory.
        """
        model, data = self.sim.model, self.sim.data
        ns = self._gripper_namespace
        try:
            finger = model.actuator(f"{ns}fingers_actuator").id
        except KeyError:
            return [], []
        # Hold every non-finger actuator at its current joint position.
        for i in range(model.nu):
            if i == finger:
                continue
            data.ctrl[i] = data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]]
        addrs = self._gripper_joint_addrs()
        saved = (
            data.qpos.copy(),
            data.qvel.copy(),
            data.ctrl.copy(),
            data.act.copy(),
        )
        data.ctrl[finger] = GRIPPER_CLOSED_CTRL
        trajectory: list[tuple[float, np.ndarray]] = []
        every = max(1, steps // samples)
        for k in range(steps):
            mujoco.mj_step(model, data)
            if k % every == 0:
                trajectory.append(
                    (
                        self._pad_separation(),
                        np.array([data.qpos[a] for a in addrs]),
                    )
                )
        trajectory.append(
            (self._pad_separation(), np.array([data.qpos[a] for a in addrs]))
        )
        data.qpos[:], data.qvel[:], data.ctrl[:], data.act[:] = saved
        mujoco.mj_forward(model, data)
        return addrs, trajectory

    def _apply_gripper_qpos(self, addrs: list[int], snapshot: np.ndarray) -> None:
        """Set the gripper joint qpos and refresh kinematics."""
        for addr, value in zip(addrs, snapshot):
            self.sim.data.qpos[addr] = value
        mujoco.mj_forward(self.sim.model, self.sim.data)

    def _object_width_along(self, geom_id: int, axis: np.ndarray) -> float:
        """Extent of a geom's bounding box projected onto a world *axis*.

        Returns:
            The projected width of the geom along *axis*.
        """
        model, data = self.sim.model, self.sim.data
        aabb = model.geom_aabb[geom_id]
        center, half = aabb[:3], aabb[3:]
        rot = data.geom_xmat[geom_id].reshape(3, 3)
        pos = data.geom_xpos[geom_id]
        projections = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    corner = center + np.array([sx, sy, sz]) * half
                    projections.append(float(np.dot(pos + rot @ corner, axis)))
        return max(projections) - min(projections)

    def _close_fit_index(self, trajectory) -> int:
        """Trajectory index that closes just onto the held object.

        Returns:
            The index of the snapshot whose pad gap matches the object.
        """
        if self._held_object_body_id is None:
            return len(trajectory) - 1
        _, base_rot = self._gripper_base_pose()
        pad_axis = base_rot[:, 0]
        geom_id = int(self.sim.model.body_geomadr[self._held_object_body_id])
        width = self._object_width_along(geom_id, pad_axis)
        closed_sep = trajectory[-1][0]
        target = width + closed_sep
        return min(
            range(len(trajectory)),
            key=lambda i: abs(trajectory[i][0] - target),
        )

    def _set_finger_ctrl(self, closed: bool) -> None:
        """Command the finger actuator and set a visible driver angle."""
        model, data = self.sim.model, self.sim.data
        ns = self._gripper_namespace
        try:
            act_id = model.actuator(f"{ns}fingers_actuator").id
        except KeyError:
            return
        data.ctrl[act_id] = GRIPPER_CLOSED_CTRL if closed else GRIPPER_OPEN_CTRL
        angle = GRIPPER_CLOSED_DRIVER_ANGLE if closed else 0.0
        for joint_name in ("left_driver_joint", "right_driver_joint"):
            try:
                jid = model.joint(f"{ns}{joint_name}").id
            except KeyError:
                continue
            data.qpos[model.jnt_qposadr[jid]] = angle

    def _gripper_base_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the gripper base body's world ``(position, rotation)``."""
        body = self.sim.data.body(f"{self._gripper_namespace}base")
        return np.array(body.xpos), np.array(body.xmat).reshape(3, 3)

    def _attach_nearest_object(self) -> None:
        """Capture the graspable object closest to the TCP, if within range."""
        model, data = self.sim.model, self.sim.data
        tcp = np.array(data.site(f"{self._gripper_namespace}tcp").xpos)
        best_name = None
        best_dist = GRASP_DISTANCE_THRESHOLD
        for body_name in self.sim.graspable_object_bodies:
            try:
                bid = model.body(body_name).id
            except KeyError:
                continue
            dist = float(np.linalg.norm(np.array(data.xpos[bid]) - tcp))
            if dist <= best_dist:
                best_dist = dist
                best_name = body_name
        if best_name is None:
            self._held_object_qadr = None
            self._held_object_body_id = None
            return
        bid = model.body(best_name).id
        jnt = model.body_jntadr[bid]
        self._held_object_qadr = int(model.jnt_qposadr[jnt])
        self._held_object_body_id = int(bid)
        gp, g_rot = self._gripper_base_pose()
        obj_pos = np.array(data.xpos[bid])
        obj_rot = np.array(data.xmat[bid]).reshape(3, 3)
        self._held_rel_pos = g_rot.T @ (obj_pos - gp)
        self._held_rel_rot = g_rot.T @ obj_rot

    def _update_held_object(self) -> None:
        """Slave the held object's free joint to the gripper pose."""
        if self._held_object_qadr is None:
            return
        gp, g_rot = self._gripper_base_pose()
        world_pos = gp + g_rot @ self._held_rel_pos
        world_rot = g_rot @ self._held_rel_rot
        quat = rotation_as_quat(Rotation.from_matrix(world_rot))
        qadr = self._held_object_qadr
        self.sim.data.qpos[qadr : qadr + 3] = world_pos
        self.sim.data.qpos[qadr + 3 : qadr + 7] = quat
        mujoco.mj_forward(self.sim.model, self.sim.data)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        # Release any held object and reset grasp state on re-home.
        self._held_object_qadr = None
        self._held_object_body_id = None
        self._gripper_closed = False
        if self._init_robot():
            # Reset robot joints to home configuration.
            if self._home_qpos is not None:
                for i, addr in enumerate(self._robot_qpos_addrs):
                    self.sim.data.qpos[addr] = self._home_qpos[i]
            else:
                for addr in self._robot_qpos_addrs:
                    self.sim.data.qpos[addr] = 0.0
            # Zero pitch hinge so the sync starts with a clean decomposition.
            pitch_addr = self.sim.model.jnt_qposadr[self.pitch_joint.id]
            self.sim.data.qpos[pitch_addr] = 0.0
            self._sync_agent_to_ee(sync_position=True, sync_rotation=True)
        else:
            super().reset()


class RobotDistantAgent(RobotAgentBase):
    """A robot-controlled agent for sensing an object from a distance.

    Uses the same look/turn/move actions as :class:`DistantAgent`, routed
    through inverse kinematics so a physical robot arm tracks the camera.
    """

    pass


class RobotSurfaceAgent(RobotAgentBase):
    """A robot-controlled agent for sensing an object up close.

    Extends :class:`RobotAgentBase` with the surface-exploration actions
    (orient and tangential movement) used by :class:`SurfaceAgent`.
    """

    def actuate_move_tangentially(self, action: MoveTangentially) -> None:
        self._init_robot()
        if action.distance == 0.0:
            return
        direction = np.array(action.direction)
        direction_length = np.linalg.norm(direction)
        if np.isclose(direction_length, 0.0):
            return
        direction = direction / direction_length

        rotation = rotation_from_quat(self.rotation)
        direction_rel_world = rotation.apply(direction)
        self.position = np.array(self.position) + direction_rel_world * action.distance
        self._solve_and_sync()

    def actuate_orient_horizontal(self, action: OrientHorizontal) -> None:
        self._init_robot()
        self._move_along_local_axis(-action.left_distance, 0)
        self._actuate_yaw(-action.rotation_degrees)
        self._move_along_local_axis(-action.forward_distance, 2)
        self._solve_and_sync()

    def actuate_orient_vertical(self, action: OrientVertical) -> None:
        self._init_robot()
        self._move_along_local_axis(-action.down_distance, 1)
        self._actuate_pitch_body(action.rotation_degrees)
        self._move_along_local_axis(-action.forward_distance, 2)
        self._solve_and_sync()
