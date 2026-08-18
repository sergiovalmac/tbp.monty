# Copyright 2026 Thousand Brains Project
# Copyright (c) Microsoft Corporation.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Environment interface for observing an object held in a robot gripper.

This implements a "turntable" setup for MuJoCo experiments: a robot arm
(the *holder* agent) rigidly grasps the primary target object and holds it
stationary, while a separate *observer* agent moves its camera around the held
object to build or match a model. Because the held object is stationary in the
world, this reduces to the standard Monty protocol (fixed object, moving
sensor), so no changes to the learning module or motor system are required --
Monty only ever drives the observer agent.

The holder agent must be listed *before* the observer in the environment's
``agents`` list, because loading the robot replaces the MuJoCo spec (via
``spec.from_file``) and would otherwise wipe out the observer's cameras.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.spatial.transform import Rotation

from tbp.monty.experiment.environment import OneObjectPerEpisodeInterface

logger = logging.getLogger(__name__)


class MuJoCoHeldObjectInterface(OneObjectPerEpisodeInterface):
    """One-object interface that places the target in a robot gripper.

    The primary target object is placed at the holder agent's gripper
    tool-center-point (TCP) and grasped, so it is held stationary in front of
    the observer agent. Per-episode object rotation (from the object init
    sampler) is applied when the object is placed, giving the usual variety of
    object orientations across episodes.

    Where the object sits in the gripper can be tuned in the gripper frame
    via ``object_offset`` (position offset from the TCP) and
    ``object_angles`` (a fixed mounting orientation).
    """

    def __init__(
        self,
        *args,
        holder_agent_id: str = "agent_id_1",
        tcp_site_name: str = "gripper/tcp",
        object_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        object_angles: tuple[float, float, float] = (0.0, 0.0, 0.0),
        finger_close: float | str | None = None,
        **kwargs,
    ):
        """Initialize the held-object interface.

        Args:
            *args: Passed to :class:`OneObjectPerEpisodeInterface`.
            holder_agent_id: Agent id of the robot that grasps and holds the
                object. Must be created before the observer agent.
            tcp_site_name: Name of the gripper tool-center-point site at which
                the object is placed and grasped.
            object_offset: Object position offset from the TCP, expressed in
                the gripper base frame (metres). Selects which part of the
                object ends up at the grasp point.
            object_angles: Fixed object orientation in the gripper base frame
                as XYZ Euler angles (degrees). Composed with the per-episode
                sampler rotation.
            finger_close: How far to close the gripper fingers after the
                grasp. ``None`` (default) leaves them open for an
                unoccluded view; a float in ``[0, 1]`` closes to that
                fraction; ``"fit"`` closes just enough to touch the object.
            **kwargs: Passed to :class:`OneObjectPerEpisodeInterface`.
        """
        super().__init__(*args, **kwargs)
        self._holder_agent_id = holder_agent_id
        self._tcp_site_name = tcp_site_name
        self._object_offset = tuple(object_offset)
        self._object_angles = tuple(object_angles)
        self._finger_close = finger_close

    def pre_episode(self, rng) -> None:
        """Re-establish the grasp after the per-episode agent reset.

        Monty's ``pre_episode`` resets the agent, which releases any held
        object. The object itself stays in the scene, so we simply re-grasp
        it (the fingers remain closed from placement) — this keeps the
        object riding with the gripper as the arm moves during the episode,
        matching the standalone hold-object script.

        Args:
            rng: The episode's random number generator.
        """
        super().pre_episode(rng)
        holder = self.env._agents[self._holder_agent_id]
        if not holder.grasp():
            logger.warning(
                "Holder %s failed to re-grasp the held object in pre_episode",
                self._holder_agent_id,
            )

    def change_object_by_idx(self, idx: int) -> None:
        """Place object ``idx`` in the holder's gripper and grasp it.

        Args:
            idx: Index of the object (and its init params) to load.

        Raises:
            IndexError: If ``idx`` is outside ``[0, n_objects)``.
        """
        if not 0 <= idx < self.n_objects:
            raise IndexError(f"idx must satisfy 0 <= idx < {self.n_objects}, got {idx}")
        self.env.remove_all_objects()

        # Re-home the holder so the gripper TCP is at its nominal pose, then
        # place the object there and lock in a kinematic grasp.
        holder = self.env._agents[self._holder_agent_id]
        holder.reset()
        tcp = np.array(self.env.data.site(self._tcp_site_name).xpos)
        _, base_rot = holder._gripper_base_pose()

        # Pose the object in the gripper frame: shift it from the TCP by
        # object_offset and orient it by object_angles, then apply the
        # per-episode sampler rotation on top for turntable coverage.
        position = tuple(tcp + base_rot @ np.array(self._object_offset))
        mount = Rotation.from_euler("xyz", self._object_angles, degrees=True)
        episode = Rotation.from_quat(self.object_params["rotation"])
        obj_mat = base_rot @ (mount * episode).as_matrix()
        quat_xyzw = Rotation.from_matrix(obj_mat).as_quat()
        rotation = tuple(quat_xyzw[[3, 0, 1, 2]])  # xyzw -> wxyz for MuJoCo

        semantic_id = self.semantic_label_to_id[self.object_names[idx]]
        self.env.add_object(
            name=self.object_names[idx],
            position=position,
            rotation=rotation,
            scale=self.object_params["scale"],
            semantic_id=semantic_id,
            graspable=True,
        )
        if not holder.grasp():
            logger.warning(
                "Holder %s failed to grasp object %s at the TCP",
                self._holder_agent_id,
                self.object_names[idx],
            )
        holder.close_fingers(self._finger_close)

        self.current_object = idx
        self.primary_target = {
            "object": self.object_names[idx],
            "semantic_id": semantic_id,
            **self.object_params,
        }
        logger.info(f"New held primary target: {self.primary_target['object']}")
