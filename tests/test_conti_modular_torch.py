"""Targeted contract checks for the measured modular Torch environment."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from robots.conti import experimental_profile
from robots.conti.modular_torch_config import load_config, resolve_profile_path
from robots.conti.modular_torch_env import (
    GoalBank,
    MeasuredPose,
    ModularTorchEnv,
    ModularVectorEnv,
    ObservationLayout,
    build_goal_bank,
    load_goal_bank,
    save_goal_bank,
)


class ModularTorchEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.profile_path = resolve_profile_path(cls.config)

    def _model_and_profile(self, dual=False):
        model, _, profile = experimental_profile.make_model(
            self.profile_path, imu_boundary=2 if dual else None)
        return model, profile

    def _small_bank(self, model):
        qpos = np.zeros(model.nq, dtype=np.float64)
        qvel = np.zeros(model.nv, dtype=np.float64)
        cells = ((0, 0, 0), (10, 0, 0), (0, 10, 0), (-10, 0, 0))
        train = tuple(
            MeasuredPose(qpos.copy(), qvel.copy(), np.full(model.nu, 0.005 * i),
                         np.asarray([cell[0] * 0.005, cell[1] * 0.005, 0.39]), cell)
            for i, cell in enumerate(cells)
        )
        validation = (MeasuredPose(qpos.copy(), qvel.copy(), np.zeros(model.nu),
                                   np.asarray([0.0, -0.10, 0.39]), (0, -20, 0)),)
        test = (MeasuredPose(qpos.copy(), qvel.copy(), np.zeros(model.nu),
                             np.asarray([0.10, 0.10, 0.39]), (20, 20, 0)),)
        return GoalBank(train, validation, test, 16, 16, 16, {}, 0.0)

    def test_goal_bank_splits_measured_cells_without_overlap(self):
        model, profile = self._model_and_profile()
        config = load_config()
        config["goal_bank"].update(
            torque_levels_nm=[0.0, 0.01], cell_size_m=0.005,
            train_cells=6, validation_cells=5, test_cells=5)

        def fake_settle(_model, data, _profile, torque, _bank_config):
            bits = sum((1 << index) for index, value in enumerate(torque) if value > 0)
            tcp = np.asarray([bits * 0.02, 0.0, 0.39], dtype=np.float64)
            return MeasuredPose(data.qpos.copy(), data.qvel.copy(), np.asarray(torque).copy(),
                                tcp, (0, 0, 0)), "settled"

        with patch("robots.conti.modular_torch_env._settled_pose", side_effect=fake_settle):
            bank = build_goal_bank(model, profile, config)
        self.assertEqual(bank.candidate_count, 16)
        self.assertEqual(bank.stable_count, 16)
        self.assertEqual(bank.unique_count, 16)
        train_cells = {pose.cell for pose in bank.train}
        validation_cells = {pose.cell for pose in bank.validation}
        test_cells = {pose.cell for pose in bank.test}
        self.assertFalse(train_cells & validation_cells)
        self.assertFalse(train_cells & test_cells)
        self.assertFalse(validation_cells & test_cells)

    def test_safe_goal_bank_round_trip_uses_numeric_arrays(self):
        model, _ = self._model_and_profile()
        bank = self._small_bank(model)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "goal_bank.npz"
            save_goal_bank(path, bank)
            with np.load(path, allow_pickle=False) as archive:
                self.assertIn("train_qpos", archive.files)
                self.assertFalse(any(archive[key].dtype.hasobject for key in archive.files))
            restored = load_goal_bank(path)
        self.assertEqual(restored.train[1].cell, bank.train[1].cell)
        np.testing.assert_array_equal(restored.validation[0].tcp_m, bank.validation[0].tcp_m)

    def test_actor_layout_and_motor_action_endpoints(self):
        model, profile = self._model_and_profile()
        bank = self._small_bank(model)
        config = load_config()
        config["observation"]["sensor_dr"] = {
            "accelerometer_noise_std": 0.0,
            "gyro_noise_std": 0.0,
            "accelerometer_bias_std": 0.0,
            "gyro_bias_std": 0.0,
            "gain_std": 0.0,
        }
        config["goal_bank"]["minimum_goal_start_distance_m"] = 0.01
        env = ModularTorchEnv(model, profile, config, bank, seed=7)
        obs_a, _ = env.reset(seed=22, options={"start_index": 0, "target_index": 1})
        obs_b, _ = env.reset(seed=22, options={"start_index": 0, "target_index": 1})
        np.testing.assert_array_equal(obs_a, obs_b)
        self.assertEqual(obs_a.dtype, np.float32)
        self.assertEqual(obs_a.shape, (21,))

        _, _, _, _, info = env.step(np.full(4, -1.0, dtype=np.float32))
        np.testing.assert_allclose(info["motor_torque_nm"], np.zeros(4), atol=1e-8)
        _, _, _, _, info = env.step(np.full(4, 1.0, dtype=np.float32))
        np.testing.assert_allclose(info["motor_torque_nm"], np.full(4, profile.operating_limit_nm), atol=1e-7)
        env.close()

    def test_dual_imu_adds_exactly_six_channels(self):
        model, _ = self._model_and_profile(dual=True)
        layout = ObservationLayout(model, dual_imu=True)
        self.assertEqual(len(layout.sensor_indices), 12)
        self.assertEqual(layout.size, 27)

    def test_vector_env_keeps_terminal_snapshot_before_auto_reset(self):
        model, profile = self._model_and_profile()
        bank = self._small_bank(model)
        config = load_config()
        config["max_episode_steps"] = 1
        config["goal_bank"]["minimum_goal_start_distance_m"] = 0.01
        envs = ModularVectorEnv(model, profile, config, bank, count=2, seed=17)
        envs.reset()
        _, _, terminated, truncated, infos = envs.step(np.zeros((2, 4), dtype=np.float32))
        self.assertTrue(np.all(truncated | terminated))
        for info in infos:
            self.assertIn("terminal_observation", info)
            self.assertEqual(info["terminal_observation"].shape, (21,))
            self.assertIn("reset_info", info)


if __name__ == "__main__":
    unittest.main()

