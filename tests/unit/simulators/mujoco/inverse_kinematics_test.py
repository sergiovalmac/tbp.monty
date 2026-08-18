# Copyright 2026 Thousand Brains Project
# Copyright (c) Microsoft Corporation.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Tests for the MuJoCo inverse-kinematics solvers.

Both solvers (:func:`ik_solve_damped_ls` and :func:`ik_solve_incremental`)
must drive the robot end-effector to a requested Cartesian pose. The robot
joint layout is discovered using the same code path the robot agents use, so
these tests exercise the solvers against a real UR5e model. No rendering is
performed, so the tests stay headless and fast.
"""

from __future__ import annotations

import math
import unittest
from functools import partial

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from tbp.monty.frameworks.sensors import Resolution2D, SensorConfig
from tbp.monty.simulators.mujoco.inverse_kinematics import (
    ik_solve_damped_ls,
    ik_solve_incremental,
)
from tbp.monty.simulators.mujoco.robot_agents import RobotDistantAgent
from tbp.monty.simulators.mujoco.simulator import MuJoCoSimulator

AGENT_ID = "agent_id_0"
HOME_QPOS = (0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0)
SENSOR_CONFIGS = {
    "patch": SensorConfig(
        position=(0, 0, 0),
        rotation=(1, 0, 0, 0),
        resolution=Resolution2D(height=64, width=64),
        zoom=10.0,
    ),
}


def _build_robot():
    """Build a UR5e robot agent at its home pose and discover joint indices.

    Returns:
        A tuple of the simulator, the robot agent, and a kwargs dict holding
        the discovered ``ee_site_id``/``robot_*`` indices ready to splat into
        an IK solver call.
    """
    sim = MuJoCoSimulator(
        agents=[
            partial(
                RobotDistantAgent,
                agent_id=AGENT_ID,
                sensor_configs=SENSOR_CONFIGS,
                robot_name="robot:ur5e",
                position=(0.0, 0.0, 0.0),
                rotation=(1.0, 0.0, 0.0, 0.0),
                ik_method="damped_ls",
                ik_args={"max_iter": 500, "tol": 1e-4, "damping": 0.05},
                home_qpos=HOME_QPOS,
            )
        ],
    )
    agent = sim._agents[AGENT_ID]
    # Resets the agent to the home pose and populates the robot joint indices
    # (without rendering observations).
    agent.reset()
    mujoco.mj_forward(sim.model, sim.data)
    ik_ids = {
        "ee_site_id": agent._ee_site_id,
        "robot_dof_ids": agent._robot_dof_ids,
        "robot_joint_ids": agent._robot_joint_ids,
        "robot_qpos_addrs": agent._robot_qpos_addrs,
    }
    return sim, agent, ik_ids


def _current_ee_pose(sim, ee_site_id):
    pos = sim.data.site_xpos[ee_site_id].copy()
    mat = sim.data.site_xmat[ee_site_id].reshape(3, 3).copy()
    return pos, mat


class InverseKinematicsTest(unittest.TestCase):
    def setUp(self):
        self.sim, self.agent, self.ik_ids = _build_robot()
        self.ee_site_id = self.ik_ids["ee_site_id"]

    def _ee_pos_error(self, target_pos):
        mujoco.mj_forward(self.sim.model, self.sim.data)
        cur_pos = self.sim.data.site_xpos[self.ee_site_id]
        return float(np.linalg.norm(cur_pos - target_pos))

    def _ee_rot_error_deg(self, target_mat):
        mujoco.mj_forward(self.sim.model, self.sim.data)
        cur_mat = self.sim.data.site_xmat[self.ee_site_id].reshape(3, 3)
        err = Rotation.from_matrix(cur_mat) * Rotation.from_matrix(target_mat).inv()
        return float(np.degrees(np.linalg.norm(err.as_rotvec())))

    def test_damped_ls_reaches_small_translation_target(self):
        """The damped LS solver reaches a small Cartesian translation target."""
        start_pos, start_mat = _current_ee_pose(self.sim, self.ee_site_id)
        target_pos = start_pos + np.array([0.02, -0.015, 0.01])
        ik_solve_damped_ls(
            self.sim.model,
            self.sim.data,
            target_pos,
            start_mat,
            max_iter=500,
            tol=1e-4,
            damping=0.05,
            **self.ik_ids,
        )
        self.assertLess(self._ee_pos_error(target_pos), 1e-3)
        self.assertLess(self._ee_rot_error_deg(start_mat), 1.0)

    def test_incremental_reaches_large_pose_target(self):
        """The incremental solver reaches a larger combined pose target."""
        start_pos, start_mat = _current_ee_pose(self.sim, self.ee_site_id)
        target_pos = start_pos + np.array([0.10, 0.05, -0.05])
        target_mat = (
            Rotation.from_euler("xyz", [15, 10, -20], degrees=True)
            * Rotation.from_matrix(start_mat)
        ).as_matrix()
        ik_solve_incremental(
            self.sim.model,
            self.sim.data,
            target_pos,
            target_mat,
            max_iter=500,
            tol=1e-4,
            damping=0.05,
            max_step=0.2,
            **self.ik_ids,
        )
        self.assertLess(self._ee_pos_error(target_pos), 1e-3)
        self.assertLess(self._ee_rot_error_deg(target_mat), 1.0)

    def test_target_at_current_pose_is_stable(self):
        """Solving for the current pose leaves the joints essentially unchanged."""
        start_pos, start_mat = _current_ee_pose(self.sim, self.ee_site_id)
        qpos_before = self.sim.data.qpos[self.ik_ids["robot_qpos_addrs"]].copy()
        ik_solve_damped_ls(
            self.sim.model,
            self.sim.data,
            start_pos,
            start_mat,
            max_iter=500,
            tol=1e-4,
            damping=0.05,
            **self.ik_ids,
        )
        qpos_after = self.sim.data.qpos[self.ik_ids["robot_qpos_addrs"]]
        np.testing.assert_allclose(qpos_after, qpos_before, atol=1e-3)
        self.assertLess(self._ee_pos_error(start_pos), 1e-3)


if __name__ == "__main__":
    unittest.main()
