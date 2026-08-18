# Copyright 2026 Thousand Brains Project
# Copyright (c) Microsoft Corporation.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Tests for mounting a Robotiq 2F-85 gripper on the UR5e robot agent.

Covers three capabilities:
  * mounting the gripper via spec composition (and excluding its finger joints
    from the arm IK solve),
  * the wrist camera exposed as a real Monty sensor (observations + state), and
  * the kinematic grasp (capture / follow / release).
"""

from __future__ import annotations

import math
import tempfile
import unittest
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import quaternion as qt

from tbp.monty.frameworks.actions.actions import (
    ActionJSONEncoder,
    MoveForward,
    TurnLeft,
)
from tbp.monty.frameworks.sensors import Resolution2D, SensorConfig
from tbp.monty.simulators.mujoco.actions import (
    MuJoCoActionJSONDecoder,
    SetGripperState,
)
from tbp.monty.simulators.mujoco.robot_agents import (
    GRIPPER_NAMESPACE,
    RobotDistantAgent,
)
from tbp.monty.simulators.mujoco.simulator import MuJoCoSimulator

AGENT_ID = "agent_id_0"
GRIPPER = "robotiq_2f85_v4"
HOME_QPOS = (0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0)
IK_ARGS = {"max_iter": 500, "tol": 1e-4, "damping": 0.05}
SENSOR_CONFIGS = {
    "patch": SensorConfig(
        position=(0, 0, 0),
        rotation=(1, 0, 0, 0),
        resolution=Resolution2D(height=64, width=64),
        zoom=10.0,
    ),
}
WRIST_CONFIGS = {
    "wrist": SensorConfig(
        position=(0, 0, 0),
        rotation=(1, 0, 0, 0),
        resolution=Resolution2D(height=64, width=64),
        zoom=1.0,
    ),
}


def _make_sim(with_wrist=False):
    args = dict(
        agent_id=AGENT_ID,
        sensor_configs=SENSOR_CONFIGS,
        robot_name="robot:ur5e",
        position=(0.0, 0.0, 0.0),
        rotation=(1.0, 0.0, 0.0, 0.0),
        ik_method="damped_ls",
        ik_args=IK_ARGS,
        home_qpos=HOME_QPOS,
        gripper_name=GRIPPER,
    )
    if with_wrist:
        args["wrist_sensor_configs"] = WRIST_CONFIGS
    sim = MuJoCoSimulator(agents=[partial(RobotDistantAgent, **args)])
    return sim, sim._agents[AGENT_ID]


class GripperMountTest(unittest.TestCase):
    def test_gripper_bodies_and_tcp_present(self):
        sim, _ = _make_sim()
        names = [
            mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, i)
            for i in range(sim.model.nbody)
        ]
        self.assertTrue(any(n and n.startswith(GRIPPER_NAMESPACE) for n in names))
        # TCP site exists.
        self.assertGreaterEqual(sim.model.site(f"{GRIPPER_NAMESPACE}tcp").id, 0)
        # Finger actuator carried over.
        self.assertGreaterEqual(
            sim.model.actuator(f"{GRIPPER_NAMESPACE}fingers_actuator").id, 0
        )

    def test_ik_excludes_gripper_joints(self):
        sim, agent = _make_sim()
        agent._init_robot()
        # Only the 6 arm joints are IK-controlled.
        self.assertEqual(len(agent._robot_joint_ids), 6)
        names = [
            mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            for j in agent._robot_joint_ids
        ]
        self.assertNotIn(f"{GRIPPER_NAMESPACE}left_driver_joint", names)

    def test_wrist_config_without_gripper_raises(self):
        args = dict(
            agent_id=AGENT_ID,
            sensor_configs=SENSOR_CONFIGS,
            robot_name="robot:ur5e",
            position=(0.0, 0.0, 0.0),
            rotation=(1.0, 0.0, 0.0, 0.0),
            ik_method="damped_ls",
            ik_args=IK_ARGS,
            home_qpos=HOME_QPOS,
            wrist_sensor_configs=WRIST_CONFIGS,
        )
        with self.assertRaises(ValueError):
            MuJoCoSimulator(agents=[partial(RobotDistantAgent, **args)])


class WristSensorTest(unittest.TestCase):
    def test_wrist_observation_and_state_round_trip(self):
        sim, agent = _make_sim(with_wrist=True)
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)

        obs = agent.observations
        self.assertIn("wrist", obs)
        wrist = obs["wrist"]
        depth = wrist["depth"] if isinstance(wrist, dict) else wrist.depth
        self.assertEqual(np.asarray(depth).shape, (64, 64))

        state = agent.state
        self.assertIn("wrist", state.sensors)
        ws = state.sensors["wrist"]
        agent_rot = qt.as_rotation_matrix(state.rotation)
        world_pos = np.array(state.position) + agent_rot @ np.array(ws.position)
        cam = sim.data.camera(f"{AGENT_ID}.wrist")
        np.testing.assert_allclose(world_pos, cam.xpos, atol=1e-6)
        world_rot = qt.as_rotation_matrix(state.rotation * ws.rotation)
        np.testing.assert_allclose(world_rot, cam.xmat.reshape(3, 3), atol=1e-6)

    def test_patch_sensor_unaffected(self):
        sim, agent = _make_sim(with_wrist=True)
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)
        patch = agent.state.sensors["patch"]
        np.testing.assert_allclose(np.array(patch.position), np.zeros(3), atol=1e-9)


class GraspTest(unittest.TestCase):
    def _grasp_setup(self):
        sim, agent = _make_sim(with_wrist=True)
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)
        tcp = np.array(sim.data.site(f"{GRIPPER_NAMESPACE}tcp").xpos)
        sim.add_object(
            "sphere", position=tuple(tcp), scale=(0.02, 0.02, 0.02), graspable=True
        )
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)
        body = sim.graspable_object_bodies[0]
        bid = sim.model.body(body).id
        return sim, agent, bid

    def test_close_captures_and_object_follows(self):
        sim, agent, bid = self._grasp_setup()
        SetGripperState(AGENT_ID, closed=True).act(agent)
        self.assertIsNotNone(agent._held_object_qadr)
        self.assertTrue(agent._gripper_closed)

        g0 = agent._gripper_base_pose()[0].copy()
        TurnLeft(AGENT_ID, rotation_degrees=15).act(agent)
        MoveForward(AGENT_ID, distance=0.05).act(agent)
        mujoco.mj_forward(sim.model, sim.data)
        g1, g_rot1 = agent._gripper_base_pose()
        obj1 = np.array(sim.data.xpos[bid]).copy()
        # The gripper moved and the object moved with it (rel pose preserved).
        self.assertGreater(np.linalg.norm(g1 - g0), 1e-3)
        residual = np.linalg.norm(g_rot1.T @ (obj1 - g1) - agent._held_rel_pos)
        self.assertLess(residual, 1e-6)

    def test_open_releases(self):
        sim, agent, bid = self._grasp_setup()
        SetGripperState(AGENT_ID, closed=True).act(agent)
        SetGripperState(AGENT_ID, closed=False).act(agent)
        self.assertIsNone(agent._held_object_qadr)
        obj0 = np.array(sim.data.xpos[bid]).copy()
        MoveForward(AGENT_ID, distance=0.05).act(agent)
        mujoco.mj_forward(sim.model, sim.data)
        obj1 = np.array(sim.data.xpos[bid]).copy()
        np.testing.assert_allclose(obj0, obj1, atol=1e-9)

    def test_out_of_range_object_not_captured(self):
        sim, agent = _make_sim(with_wrist=True)
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)
        # Object far from the TCP.
        sim.add_object(
            "sphere", position=(0.4, 0.4, 0.4), scale=(0.02, 0.02, 0.02), graspable=True
        )
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)
        SetGripperState(AGENT_ID, closed=True).act(agent)
        self.assertIsNone(agent._held_object_qadr)

    def test_reset_releases_held_object(self):
        _sim, agent, _ = self._grasp_setup()
        SetGripperState(AGENT_ID, closed=True).act(agent)
        self.assertIsNotNone(agent._held_object_qadr)
        agent.reset()
        self.assertIsNone(agent._held_object_qadr)
        self.assertFalse(agent._gripper_closed)


class GraspableObjectTest(unittest.TestCase):
    def test_add_object_graspable_primitive(self):
        sim, _ = _make_sim()
        sim.add_object(
            "box", position=(0.5, 0.0, 0.5), scale=(0.02, 0.02, 0.02), graspable=True
        )
        self.assertEqual(len(sim.graspable_object_bodies), 1)

    def test_add_graspable_mesh_is_grasped(self):
        import trimesh  # noqa: PLC0415

        mesh = trimesh.creation.box(extents=(0.03, 0.03, 0.03))
        with tempfile.TemporaryDirectory() as tmp:
            stl_path = str(Path(tmp) / "widget.stl")
            mesh.export(stl_path)
            sim, agent = _make_sim(with_wrist=True)
            agent.reset()
            mujoco.mj_forward(sim.model, sim.data)
            tcp = tuple(np.array(sim.data.site(f"{GRIPPER_NAMESPACE}tcp").xpos))
            sim.add_object(stl_path, position=tcp, graspable=True)
            agent.reset()
            mujoco.mj_forward(sim.model, sim.data)
            self.assertEqual(len(sim.graspable_object_bodies), 1)
            bid = sim.model.body(sim.graspable_object_bodies[0]).id
            SetGripperState(AGENT_ID, closed=True).act(agent)
            self.assertIsNotNone(agent._held_object_qadr)
            obj0 = np.array(sim.data.xpos[bid]).copy()
            MoveForward(AGENT_ID, distance=0.05).act(agent)
            mujoco.mj_forward(sim.model, sim.data)
            obj1 = np.array(sim.data.xpos[bid]).copy()
            self.assertGreater(np.linalg.norm(obj1 - obj0), 1e-3)


class GraspApiTest(unittest.TestCase):
    def test_grasp_captures_at_current_finger_pose(self):
        sim, agent = _make_sim()
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)
        tcp = tuple(np.array(sim.data.site(f"{GRIPPER_NAMESPACE}tcp").xpos))
        sim.add_object("sphere", position=tcp, scale=(0.02, 0.02, 0.02), graspable=True)
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)
        driver = sim.model.joint(f"{GRIPPER_NAMESPACE}left_driver_joint").id
        addr = sim.model.jnt_qposadr[driver]
        before = float(sim.data.qpos[addr])
        captured = agent.grasp()
        self.assertTrue(captured)
        self.assertIsNotNone(agent._held_object_qadr)
        # grasp() must not move the fingers.
        self.assertEqual(float(sim.data.qpos[addr]), before)

    def test_grasp_without_object_returns_false(self):
        sim, agent = _make_sim()
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)
        self.assertFalse(agent.grasp())

    def _grasp_box(self):
        sim, agent = _make_sim()
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)
        tcp = tuple(np.array(sim.data.site(f"{GRIPPER_NAMESPACE}tcp").xpos))
        sim.add_object("box", position=tcp, scale=(0.01, 0.02, 0.03), graspable=True)
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)
        agent.grasp()
        return sim, agent

    def test_close_fingers_fraction_reduces_pad_gap(self):
        _sim, agent = self._grasp_box()
        open_gap = agent._pad_separation()
        agent.close_fingers(1.0)
        self.assertLess(agent._pad_separation(), open_gap)

    def test_close_fingers_fit_reduces_pad_gap(self):
        _sim, agent = self._grasp_box()
        open_gap = agent._pad_separation()
        agent.close_fingers("fit")
        self.assertLess(agent._pad_separation(), open_gap)

    def test_close_fingers_none_is_noop(self):
        sim, agent = _make_sim()
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)
        gap = agent._pad_separation()
        agent.close_fingers(None)
        self.assertEqual(agent._pad_separation(), gap)

    def test_close_fingers_invalid_string_raises(self):
        _, agent = _make_sim()
        with self.assertRaises(ValueError):
            agent.close_fingers("nope")


class GripperSimMiscTest(unittest.TestCase):
    def test_tcp_marker_is_hidden(self):
        sim, _ = _make_sim()
        rgba = sim.model.site(f"{GRIPPER_NAMESPACE}tcp").rgba
        self.assertEqual(float(rgba[3]), 0.0)

    def test_remove_all_objects_clears_graspable(self):
        sim, _ = _make_sim()
        sim.add_object(
            "sphere", position=(0.5, 0.0, 0.5), scale=(0.02, 0.02, 0.02), graspable=True
        )
        self.assertEqual(len(sim.graspable_object_bodies), 1)
        sim.remove_all_objects()
        self.assertEqual(len(sim.graspable_object_bodies), 0)

    def test_wrist_sensor_larger_than_agent_sensors_renders(self):
        # A wrist camera larger than the agent sensors would overflow the
        # offscreen framebuffer if wrist sensors were excluded from the
        # buffer sizing (regression test).
        big_wrist = {
            "wrist": SensorConfig(
                position=(0, 0, 0),
                rotation=(1, 0, 0, 0),
                resolution=Resolution2D(height=128, width=128),
                zoom=1.0,
            )
        }
        args = dict(
            agent_id=AGENT_ID,
            sensor_configs=SENSOR_CONFIGS,
            robot_name="robot:ur5e",
            position=(0.0, 0.0, 0.0),
            rotation=(1.0, 0.0, 0.0, 0.0),
            ik_method="damped_ls",
            ik_args=IK_ARGS,
            home_qpos=HOME_QPOS,
            gripper_name=GRIPPER,
            wrist_sensor_configs=big_wrist,
        )
        sim = MuJoCoSimulator(agents=[partial(RobotDistantAgent, **args)])
        agent = sim._agents[AGENT_ID]
        agent.reset()
        mujoco.mj_forward(sim.model, sim.data)
        wrist = agent.observations["wrist"]
        depth = wrist["depth"] if isinstance(wrist, dict) else wrist.depth
        self.assertEqual(np.asarray(depth).shape, (128, 128))


class GripperActionTest(unittest.TestCase):
    def test_action_name_and_dict(self):
        a = SetGripperState(AGENT_ID, closed=True)
        self.assertEqual(a.name, "set_gripper_state")
        self.assertEqual(dict(a)["closed"], True)

    def test_json_round_trip(self):
        a = SetGripperState(AGENT_ID, closed=True)
        encoded = ActionJSONEncoder().encode(a)
        decoded = MuJoCoActionJSONDecoder().decode(encoded)
        self.assertIsInstance(decoded, SetGripperState)
        self.assertEqual(decoded.agent_id, AGENT_ID)
        self.assertTrue(decoded.closed)

    def test_decoder_delegates_base_actions(self):
        # The MuJoCo decoder must still handle the shared framework actions.
        move = MoveForward(AGENT_ID, distance=0.1)
        encoded = ActionJSONEncoder().encode(move)
        decoded = MuJoCoActionJSONDecoder().decode(encoded)
        self.assertIsInstance(decoded, MoveForward)


if __name__ == "__main__":
    unittest.main()
