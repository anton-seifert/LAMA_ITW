"""Targeted contract checks for the measured modular Torch environment."""

from __future__ import annotations

from pathlib import Path
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from robots.conti import modular_profile
from robots.conti.modular_torch_config import load_config, resolve_profile_path, validate_config
from robots.conti.modular_torch_env import (
    GoalBank,
    MeasuredPose,
    ModularTorchEnv,
    ModularVectorEnv,
    ObservationLayout,
    TorchPolicyVectorAdapter,
    WarpTorchVectorEnv,
    action_to_motor_torque,
    bending_excess_radians,
    build_goal_bank,
    load_goal_bank,
    reward_components,
    compose_actor_observation,
    save_goal_bank,
    task_status,
)


class ModularTorchEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.profile_path = resolve_profile_path(cls.config)

    def _model_and_profile(self, dual=False):
        model, _, profile = modular_profile.make_model(
            self.profile_path, imu_boundary=2 if dual else None)
        return model, profile

    def _write_five_module_profile(self, folder: Path) -> Path:
        payload = json.loads(self.profile_path.read_text(encoding="utf-8"))
        payload["profile_id"] = "five_module_train_path_test"
        payload["module_count"] = 5
        payload["segments"] = [
            {"id": "proximal", "modules": [
                {"elements_per_module": 2, "module_length_m": 0.08},
                {"elements_per_module": 1, "module_length_m": 0.09},
            ]},
            {"id": "distal", "modules": [
                {"elements_per_module": 3, "module_length_m": 0.12},
                {"elements_per_module": 2},
                {"elements_per_module": 1},
            ]},
        ]
        path = folder / "five_module_train_path.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def _small_bank(self, model):
        qpos = np.zeros(model.nq, dtype=np.float64)
        qvel = np.zeros(model.nv, dtype=np.float64)
        cells = ((0, 0, 0), (10, 0, 0), (0, 10, 0), (-10, 0, 0))
        train = tuple(
            MeasuredPose(qpos.copy(), qvel.copy(), np.full(model.nu, 0.005 * i / 3),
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
        config["action_limit_nm"] = 0.01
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
        np.testing.assert_allclose(info["motor_torque_nm"], np.full(4, config["action_limit_nm"]), atol=1e-7)
        env.close()

    def test_shared_action_status_and_reward_contracts_match_numpy_and_torch(self):
        import torch

        model, profile = self._model_and_profile()
        config = load_config()
        actions = np.asarray([-1.2, -1.0, 0.0, 1.2], dtype=np.float32)
        cpu_torque = action_to_motor_torque(
            actions, config["action_limit_nm"], model.actuator_ctrlrange)
        torch_torque = action_to_motor_torque(
            torch.as_tensor(actions), config["action_limit_nm"], model.actuator_ctrlrange)
        np.testing.assert_allclose(torch_torque.numpy(), cpu_torque, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(cpu_torque, [0.0, 0.0, 0.0025, 0.005], atol=1e-8)

        cpu_status = task_status(
            0.005, 1, 3, False, goal_radius_m=0.01,
            hold_steps_required=2, max_episode_steps=3)
        torch_status = task_status(
            torch.tensor([0.005]), torch.tensor([1]), torch.tensor([3]),
            torch.tensor([False]), goal_radius_m=0.01,
            hold_steps_required=2, max_episode_steps=3)
        self.assertEqual(cpu_status[:4], (True, 2, True, True))
        self.assertEqual(bool(torch_status[0][0]), cpu_status[0])
        self.assertEqual(int(torch_status[1][0]), cpu_status[1])
        self.assertEqual(bool(torch_status[2][0]), cpu_status[2])
        self.assertEqual(bool(torch_status[3][0]), cpu_status[3])
        self.assertEqual(bool(torch_status[4][0]), cpu_status[4])
        self.assertEqual(bool(torch_status[5][0]), cpu_status[5])

        bend = np.asarray([48.0, 35.0, 46.0, 10.0])
        cpu_terms = reward_components(
            0.005, 0.007, cpu_status[0], cpu_status[2], False, cpu_status[5],
            bend, cpu_torque, np.zeros(4), profile.module_values("bend_reward_threshold_deg"),
            config["reward"],
        )
        torch_terms = reward_components(
            torch.tensor([0.005]), torch.tensor([0.007]), torch.tensor([cpu_status[0]]),
            torch.tensor([cpu_status[2]]), torch.tensor([False]),
            torch.tensor([cpu_status[5]]), torch.as_tensor(bend[None, :], dtype=torch.float32),
            torch.as_tensor(cpu_torque[None, :], dtype=torch.float32),
            torch.zeros((1, 4)), profile.module_values("bend_reward_threshold_deg"),
            config["reward"],
        )
        for name, value in cpu_terms.items():
            self.assertAlmostEqual(float(torch_terms[name][0]), float(value), delta=2e-6,
                                   msg=name)

    def test_actor_observation_join_order_is_shared_for_numpy_and_torch(self):
        import torch

        fields = (
            np.asarray([1.0, 2.0]), np.asarray([3.0]), np.asarray([4.0, 5.0]),
            np.asarray([6.0, 7.0]), np.asarray([8.0, 9.0, 10.0]),
        )
        expected = np.arange(1.0, 11.0)
        np.testing.assert_array_equal(compose_actor_observation(*fields), expected)
        batched = [torch.as_tensor(field[None, :], dtype=torch.float32) for field in fields]
        actual = compose_actor_observation(*batched)
        self.assertEqual(tuple(actual.shape), (1, 10))
        np.testing.assert_array_equal(actual.numpy()[0], expected)

    def test_cpu_and_warp_share_policy_substep_count(self):
        model, _ = self._model_and_profile()
        self.assertEqual(
            modular_profile.control_substeps(model, self.config["control_timestep_s"]), 100)
        with self.assertRaisesRegex(ValueError, "integer number"):
            modular_profile.control_substeps(model, self.config["control_timestep_s"] + 1e-8)

    def test_torch_policy_adapter_preserves_terminal_observation(self):
        import torch

        model, profile = self._model_and_profile()
        bank = self._small_bank(model)
        config = load_config()
        config["max_episode_steps"] = 1
        config["goal_bank"]["minimum_goal_start_distance_m"] = 0.01
        cpu_vector = ModularVectorEnv(model, profile, config, bank, count=2, seed=19)
        env = TorchPolicyVectorAdapter(cpu_vector, torch.device("cpu"))
        initial = env.reset()
        next_obs, rewards, terminated, truncated, infos, terminal_obs = env.step_torch(
            torch.zeros((2, model.nu), dtype=torch.float32))
        self.assertEqual(tuple(initial.shape), (2, 21))
        self.assertTrue(bool((terminated | truncated).all()))
        self.assertTrue(bool(torch.isfinite(rewards).all()))
        np.testing.assert_array_equal(
            terminal_obs.numpy(),
            np.stack([info["terminal_observation"] for info in infos]),
        )
        self.assertEqual(tuple(next_obs.shape), (2, 21))

    def test_bending_penalty_excess_is_in_radians_for_nonzero_error(self):
        import torch

        angle_deg = np.asarray([50.0, 90.0, 44.0, 0.0], dtype=np.float64)
        threshold_deg = 45.0
        cpu_excess = bending_excess_radians(angle_deg, threshold_deg)
        torch_excess = bending_excess_radians(
            torch.as_tensor(angle_deg, dtype=torch.float32), threshold_deg).numpy()
        expected = np.deg2rad(np.maximum(angle_deg - threshold_deg, 0.0))
        np.testing.assert_allclose(cpu_excess, expected, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(torch_excess, expected, rtol=0.0, atol=1e-7)
        self.assertGreater(float(np.square(cpu_excess).sum()), 0.0)

    def test_dual_imu_adds_exactly_six_channels(self):
        model, _ = self._model_and_profile(dual=True)
        layout = ObservationLayout(model, dual_imu=True)
        self.assertEqual(len(layout.sensor_indices), 12)
        self.assertEqual(layout.size, 27)

    def test_trainer_model_loader_supports_five_module_segments_and_boundary_four(self):
        from robots.conti.modular_train import _profile_model

        with tempfile.TemporaryDirectory() as directory:
            config = load_config()
            config["profile_path"] = str(self._write_five_module_profile(Path(directory)))
            config["observation"]["dual_imu"] = True
            config["observation"]["imu_boundary"] = 4
            validate_config(config)
            model, _data, profile, _path, boundary = _profile_model(config)
            layout = ObservationLayout(model, dual_imu=True)

            self.assertEqual(boundary, 4)
            self.assertEqual(profile.module_count, 5)
            self.assertEqual(profile.module_segment_ids,
                             ("proximal", "proximal", "distal", "distal", "distal"))
            self.assertEqual((model.nq, model.nv, model.nu, model.nsensordata),
                             (27, 27, 4, 12))
            self.assertEqual(layout.size, 27)

            data = mujoco.MjData(model)
            modular_profile.apply_profile_forces(model, data, profile)
            mujoco.mj_forward(model, data)
            pose = MeasuredPose(
                np.asarray(data.qpos).copy(), np.asarray(data.qvel).copy(),
                np.zeros(model.nu, dtype=np.float64),
                np.asarray(data.site_xpos[model.site("tcp").id]).copy(), (0, 0, 0))
            bank = GoalBank((pose,), (pose,), (pose,), 1, 1, 1, {}, 0.0)
            config["goal_bank"]["minimum_goal_start_distance_m"] = 0.0
            config["max_episode_steps"] = 2
            config["hold_steps"] = 1
            env = ModularTorchEnv(model, profile, config, bank, seed=7)
            try:
                observation, _info = env.reset(seed=7)
                self.assertEqual(observation.shape, (27,))
                next_observation, reward, terminated, truncated, _info = env.step(
                    np.zeros(model.nu, dtype=np.float32))
                self.assertTrue(np.isfinite(next_observation).all())
                self.assertTrue(np.isfinite(reward))
                self.assertFalse(terminated and truncated)
            finally:
                env.close()

            config["observation"]["imu_boundary"] = 5
            validate_config(config)
            with self.assertRaisesRegex(ValueError, "internal module boundary"):
                _profile_model(config)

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

    @unittest.skipUnless(importlib.util.find_spec("mujoco_warp") is not None
                         and importlib.util.find_spec("warp") is not None,
                         "optional MuJoCo-Warp dependencies are unavailable")
    def test_warp_vector_adapter_resets_and_keeps_terminal_state(self):
        import torch

        from robots.conti.warp_backend_contract import create_modular_backends
        from robots.conti.modular_train import (
            ActorCritic, TorchRunningNormalizer, _collect_rollout, _ppo_update,
        )

        model, _ = self._model_and_profile()
        bank = self._small_bank(model)
        config = load_config()
        config["max_episode_steps"] = 1
        config["hold_steps"] = 2
        config["goal_bank"]["minimum_goal_start_distance_m"] = 0.01
        _cpu, backend = create_modular_backends(
            self.profile_path, worlds=2, warp_device="cpu",
            policy_period_s=config["control_timestep_s"])
        env = WarpTorchVectorEnv(
            backend, backend.model, backend.profile, config, bank,
            count=2, seed=41, split="train")
        observations = env.reset()
        self.assertEqual(tuple(observations.shape), (2, 21))
        self.assertEqual(observations.dtype, torch.float32)
        next_obs, rewards, terminated, truncated, infos, terminal_obs = env.step_torch(
            torch.zeros((2, 4), dtype=torch.float32))
        self.assertEqual(tuple(next_obs.shape), (2, 21))
        self.assertEqual(tuple(terminal_obs.shape), (2, 21))
        self.assertEqual(tuple(rewards.shape), (2,))
        self.assertTrue(bool(torch.isfinite(rewards).all()))
        self.assertTrue(bool((terminated | truncated).all()))
        self.assertTrue(all("distance_m" in info for info in infos))
        self.assertEqual(tuple(backend.torch_state_views()["target_xyz"].shape), (2, 3))
        config["ppo"].update(n_steps=2, batch_size=2, n_epochs=1)
        policy = ActorCritic(21, 4, config["network"])
        normalizer = TorchRunningNormalizer(21, torch.device("cpu"))
        normalizer.update(next_obs)
        rollout, _, stats = _collect_rollout(
            policy, normalizer, env, config, torch.device("cpu"), next_obs)
        self.assertEqual(tuple(rollout["observations"].shape), (4, 21))
        self.assertEqual(len(stats["episodes"]), 4)
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        self.assertEqual(len(_ppo_update(policy, optimizer, rollout, config,
                                         torch.device("cpu"))), 3)

    @unittest.skipUnless(importlib.util.find_spec("mujoco_warp") is not None
                         and importlib.util.find_spec("warp") is not None,
                         "optional MuJoCo-Warp dependencies are unavailable")
    def test_warp_vector_reset_pair_selects_explicit_measured_case(self):
        import torch

        from robots.conti.warp_backend_contract import create_modular_backends

        model, _ = self._model_and_profile()
        bank = self._small_bank(model)
        config = load_config()
        config["goal_bank"]["minimum_goal_start_distance_m"] = 0.01
        _cpu, backend = create_modular_backends(
            self.profile_path, worlds=1, warp_device="cpu",
            policy_period_s=config["control_timestep_s"])
        env = WarpTorchVectorEnv(
            backend, backend.model, backend.profile, config, bank,
            count=1, seed=41, split="test")
        target_index = len(bank.test) - 1
        start_index = int(env._valid_starts[target_index][0])
        observation = env.reset_pair(start_index, target_index, seed=991)
        self.assertEqual(tuple(observation.shape), (21,))
        self.assertEqual(int(env._start_indices[0]), start_index)
        self.assertEqual(int(env._target_indices[0]), target_index)
        np.testing.assert_array_equal(
            observation[-3:].detach().cpu().numpy(), bank.test[target_index].tcp_m.astype(np.float32))

    @unittest.skipUnless(importlib.util.find_spec("mujoco_warp") is not None
                         and importlib.util.find_spec("warp") is not None,
                         "optional MuJoCo-Warp dependencies are unavailable")
    def test_warp_matches_cpu_policy_step_for_single_and_dual_imu(self):
        import torch

        from robots.conti.warp_backend_contract import create_modular_backends

        for dual in (False, True):
            with self.subTest(dual_imu=dual):
                model, profile = self._model_and_profile(dual=dual)
                bank = self._small_bank(model)
                config = load_config()
                config["observation"]["dual_imu"] = dual
                config["observation"]["sensor_dr"] = {
                    "accelerometer_noise_std": 0.0,
                    "gyro_noise_std": 0.0,
                    "accelerometer_bias_std": 0.0,
                    "gyro_bias_std": 0.0,
                    "gain_std": 0.0,
                }
                _cpu, backend = create_modular_backends(
                    self.profile_path, worlds=1, warp_device="cpu",
                    policy_period_s=config["control_timestep_s"],
                    imu_boundary=2 if dual else None)
                warp_env = WarpTorchVectorEnv(
                    backend, backend.model, backend.profile, config, bank,
                    count=1, seed=71, split="train")
                start_index = int(warp_env._start_indices[0])
                target_index = int(warp_env._target_indices[0])
                cpu_env = ModularTorchEnv(model, profile, config, bank,
                                          seed=71, split="train")
                cpu_obs, _ = cpu_env.reset(
                    options={"start_index": start_index, "target_index": target_index})
                warp_obs = warp_env.reset().detach().cpu().numpy()[0]
                np.testing.assert_allclose(warp_obs, cpu_obs, rtol=2e-4, atol=2e-4)

                action = np.asarray([0.3, -0.1, 0.2, 0.0], dtype=np.float32)
                cpu_next, cpu_reward, _, _, cpu_info = cpu_env.step(action)
                warp_next, warp_reward, _, _, warp_infos, _ = warp_env.step_torch(
                    torch.as_tensor(action[None, :], dtype=torch.float32))
                np.testing.assert_allclose(
                    warp_next[0].detach().cpu().numpy(), cpu_next, rtol=3e-4, atol=3e-4)
                self.assertAlmostEqual(float(warp_reward[0]), cpu_reward, delta=3e-4)
                self.assertAlmostEqual(warp_infos[0].get("distance_m", cpu_info["distance_m"]),
                                       cpu_info["distance_m"], delta=3e-4)
                np.testing.assert_allclose(
                    warp_env.last_step["motor_torque_nm"][0].detach().cpu().numpy(),
                    cpu_info["motor_torque_nm"], rtol=0.0, atol=1e-7)
                for name, value in cpu_info["reward_components"].items():
                    self.assertAlmostEqual(
                        float(warp_env.last_step["reward_components"][name][0]),
                        float(value), delta=3e-4, msg=f"{name} component")


if __name__ == "__main__":
    unittest.main()
