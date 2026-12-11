"""Unit tests for the 2-DOF planar robotic arm MuJoCo simulation."""

from __future__ import annotations

import unittest

import numpy as np

from controller import PDController
from simulation import (
    DEFAULT_MODEL_PATH,
    analytical_forward_kinematics,
    get_joint_info,
    load_model,
    run_pd_simulation,
)


class TestPlanar2DOFArm(unittest.TestCase):
    def setUp(self) -> None:
        self.model = load_model(DEFAULT_MODEL_PATH)

    def test_joint_info(self) -> None:
        info = get_joint_info(self.model, verbose=False)
        self.assertEqual(info.num_joints, 2)
        self.assertEqual(info.joint_names, ["joint1", "joint2"])
        self.assertIn("joint1", info.joint_limits)
        self.assertIn("joint2", info.joint_limits)
        self.assertAlmostEqual(info.joint_limits["joint1"][0], -np.pi, places=5)
        self.assertAlmostEqual(info.joint_limits["joint1"][1], np.pi, places=5)
        self.assertAlmostEqual(info.joint_limits["joint2"][0], -5 * np.pi / 6, places=5)
        self.assertAlmostEqual(info.joint_limits["joint2"][1], 5 * np.pi / 6, places=5)

    def test_pd_convergence_and_end_effector(self) -> None:
        q_target = np.array([0.5, -0.3])
        result = run_pd_simulation(
            model=self.model,
            q_target=q_target,
            q_init=(0.0, 0.0),
            timestep=0.001,
            error_threshold=0.01,
            max_duration=5.0,
            controller=PDController(),
        )

        self.assertTrue(result.converged)
        self.assertLess(result.elapsed_time, 5.0)
        self.assertLess(result.final_error_norm, 0.01)
        self.assertLess(result.final_max_abs_error, 0.01)

        # Verify MuJoCo end-effector position matches analytical forward kinematics
        expected_ee = analytical_forward_kinematics(result.final_q)
        np.testing.assert_allclose(result.final_ee_position, expected_ee, atol=1e-6)

    def test_timeout_at_max_duration(self) -> None:
        result = run_pd_simulation(
            model=self.model,
            q_target=(0.5, -0.3),
            q_init=(0.0, 0.0),
            timestep=0.001,
            error_threshold=0.01,
            max_duration=5.0,
            controller=PDController(kp=(0.0, 0.0), kd=(0.0, 0.0)),
        )
        self.assertFalse(result.converged)
        self.assertIsNone(result.converge_time)
        self.assertEqual(result.steps, 5000)
        self.assertAlmostEqual(result.elapsed_time, 5.0, places=5)

    def test_full_duration_steady_state_hold(self) -> None:
        result = run_pd_simulation(
            model=self.model,
            q_target=(0.5, -0.3),
            q_init=(0.0, 0.0),
            timestep=0.001,
            error_threshold=0.01,
            max_duration=5.0,
            controller=PDController(),
            stop_on_converge=False,
        )
        self.assertTrue(result.converged)
        self.assertIsNotNone(result.converge_time)
        self.assertLess(result.converge_time, 1.0)
        self.assertEqual(result.steps, 5000)
        self.assertAlmostEqual(result.elapsed_time, 5.0, places=5)
        self.assertLess(result.final_error_norm, 1e-4)


if __name__ == "__main__":
    unittest.main()
