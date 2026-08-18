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

import unittest
from functools import partial

import mujoco
import numpy as np

from tbp.monty.frameworks.actions.actions import TurnLeft
from tbp.monty.frameworks.environments.object_init_samplers import Predefined
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.sensors import Resolution2D, SensorConfig
from tbp.monty.simulators.mujoco.agents import DistantAgent
from tbp.monty.simulators.mujoco.held_object_interface import (
    MuJoCoHeldObjectInterface,
)
from tbp.monty.simulators.mujoco.robot_agents import RobotDistantAgent
from tbp.monty.simulators.mujoco.simulator import MuJoCoSimulator

HOLDER = "agent_id_1"
OBSERVER = "agent_id_0"
GRIP_HOME = (-0.095009, -1.816478, 2.003392, -2.509802, -1.318308, 1.575927)


def _make_sim() -> MuJoCoSimulator:
    holder = partial(
        RobotDistantAgent,
        agent_id=HOLDER,
        sensor_configs={
            "h": SensorConfig(
                position=(0, 0, 0),
                rotation=(1, 0, 0, 0),
                resolution=Resolution2D(32, 32),
                zoom=1.0,
            )
        },
        robot_name="robot:ur5e",
        gripper_name="robotiq_2f85_v4",
        position=(0, 0, 0),
        rotation=(1, 0, 0, 0),
        ik_method="damped_ls",
        ik_args={"max_iter": 200, "tol": 1e-4, "damping": 0.05},
        home_qpos=GRIP_HOME,
    )
    observer = partial(
        DistantAgent,
        agent_id=OBSERVER,
        sensor_configs={
            "patch": SensorConfig(
                position=(0, 0, 0),
                rotation=(1, 0, 0, 0),
                resolution=Resolution2D(32, 32),
                zoom=10.0,
            ),
            "view_finder": SensorConfig(
                position=(0, 0, 0),
                rotation=(1, 0, 0, 0),
                resolution=Resolution2D(32, 32),
                zoom=1.0,
            ),
        },
        position=(-0.536, 0.3, 0.394),
        rotation=(0.70710678, -0.70710678, 0.0, 0.0),
    )
    # Holder first so its spec.from_file doesn't wipe the observer's cameras.
    return MuJoCoSimulator(agents=[holder, observer])


def _camera_names(model) -> list[str]:
    return [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
        for i in range(model.ncam)
    ]


class MuJoCoHeldObjectInterfaceTest(unittest.TestCase):
    def _make_interface(self, **iface_kwargs) -> MuJoCoHeldObjectInterface:
        return MuJoCoHeldObjectInterface(
            env=_make_sim(),
            rng=np.random.RandomState(0),
            seed=0,
            experiment_mode=ExperimentMode.TRAIN,
            transform=None,
            object_names=["sphere"],
            object_init_sampler=Predefined(
                positions=[[0.0, 0.0, 0.0]],
                rotations=[[0.0, 0.0, 0.0]],
                scales=[[0.03, 0.03, 0.03]],
            ),
            holder_agent_id=HOLDER,
            **iface_kwargs,
        )

    def test_holder_before_observer_keeps_observer_cameras(self):
        # The robot spec.from_file must not wipe the observer's cameras.
        cams = _camera_names(_make_sim().model)
        self.assertIn(f"{OBSERVER}.patch", cams)
        self.assertIn(f"{OBSERVER}.view_finder", cams)

    def test_change_object_places_at_tcp_and_grasps(self):
        iface = self._make_interface()
        iface.change_object_by_idx(0)
        sim = iface.env

        # A single graspable (free-joint) body was added.
        self.assertEqual(len(sim.graspable_object_bodies), 1)

        # The holder captured the object.
        holder = sim._agents[HOLDER]
        self.assertIsNotNone(holder._held_object_qadr)

        # The object sits at the gripper tool-center-point.
        tcp = np.array(sim.data.site("gripper/tcp").xpos)
        body_id = sim.model.body(sim.graspable_object_bodies[0]).id
        obj_pos = np.array(sim.data.xpos[body_id])
        self.assertLess(float(np.linalg.norm(obj_pos - tcp)), 0.05)

        # Primary-target metadata reflects the placed object.
        self.assertEqual(iface.primary_target["object"], "sphere")
        self.assertIn("semantic_id", iface.primary_target)

    def test_object_offset_shifts_object_in_gripper_frame(self):
        offset = 0.06
        iface = self._make_interface(object_offset=(offset, 0.0, 0.0))
        iface.change_object_by_idx(0)
        sim = iface.env
        tcp = np.array(sim.data.site("gripper/tcp").xpos)
        body_id = sim.model.body(sim.graspable_object_bodies[0]).id
        obj_pos = np.array(sim.data.xpos[body_id])
        # The object is shifted from the TCP by |offset| (in gripper frame).
        self.assertAlmostEqual(float(np.linalg.norm(obj_pos - tcp)), offset, places=3)

    def test_object_follows_after_pre_episode_regrasp(self):
        # Monty's pre_episode resets the agent (releasing the grasp); the
        # interface must re-grasp so the object still rides with the arm.
        iface = self._make_interface()
        iface.change_object_by_idx(0)
        sim = iface.env
        holder = sim._agents[HOLDER]
        body_id = sim.model.body(sim.graspable_object_bodies[0]).id
        iface.pre_episode(np.random.RandomState(1))
        self.assertIsNotNone(holder._held_object_qadr)
        before = np.array(sim.data.xpos[body_id]).copy()
        holder.actuate_turn_left(TurnLeft(HOLDER, rotation_degrees=8))
        after = np.array(sim.data.xpos[body_id])
        self.assertGreater(float(np.linalg.norm(after - before)), 1e-4)

    def test_object_follows_holder_after_grasp(self):
        iface = self._make_interface()
        iface.change_object_by_idx(0)
        sim = iface.env
        holder = sim._agents[HOLDER]
        body_id = sim.model.body(sim.graspable_object_bodies[0]).id

        gp, g_rot = holder._gripper_base_pose()
        rel = g_rot.T @ (np.array(sim.data.xpos[body_id]) - gp)

        # Move the holder; the held object must ride along rigidly.
        holder.actuate_turn_left(TurnLeft(HOLDER, rotation_degrees=5))
        gp2, g_rot2 = holder._gripper_base_pose()
        rel2 = g_rot2.T @ (np.array(sim.data.xpos[body_id]) - gp2)
        np.testing.assert_allclose(rel, rel2, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
