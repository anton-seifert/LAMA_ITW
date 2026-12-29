"""Physical transmission, episode boundaries and fixed-benchmark regressions."""

from copy import deepcopy
import json
import tempfile
from pathlib import Path
import unittest

import mujoco
import numpy as np
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from robots.conti.config_baseline import get_config
from robots.conti.env import RobotWorldEnv
from robots.conti.runtime import snapshot_xml
from robots.conti.test_set import generate_cases, load_cases, physics_signature
from robots.conti.testing import test as evaluate, wilson_interval
from shared.models import model_paths
from shared.paths import PROJECT_ROOT


class ContiPipelineTests(unittest.TestCase):
    def test_standalone_viewer_uses_operating_range_with_separate_ceiling(self):
        config = get_config()
        for asset in ("continuums_robot.xml", "continuums_robot_spring.xml"):
            with self.subTest(asset=asset):
                xml = PROJECT_ROOT / "assets" / asset
                model = mujoco.MjModel.from_xml_path(str(xml))
                np.testing.assert_array_equal(model.actuator_ctrlrange[:, 1], config["max_control_torque_nm"])
                np.testing.assert_array_equal(model.actuator_forcerange[:, 1], config["max_motor_torque_nm"])
                data = mujoco.MjData(model)
                data.ctrl[0] = 4.6
                mujoco.mj_step(model, data, nstep=1000)
                self.assertAlmostEqual(data.actuator_force[0], config["max_control_torque_nm"])
                self.assertFalse(data.warning.number.any())

    def test_suite_matches_effective_motor_limits_and_preserves_old_runs(self):
        config = get_config()
        source = (PROJECT_ROOT / config["robot_model_path"]).read_text()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            # Reconstruct the old slider range. The environment overrides it before stepping.
            old = path / "old.xml"
            old.write_text(source.replace('ctrlrange="0 0.1"', 'ctrlrange="0 4.6"'))
            previous = dict(config, robot_model_path=str(old))
            old_signature = physics_signature(previous, source_only=True)
            self.assertNotEqual(old_signature, physics_signature(config, source_only=True))
            snapshot_xml(previous, path / "robot.xml")
            self.assertEqual(physics_signature(previous), physics_signature(config))
            self.assertEqual(len(load_cases(config=previous)["cases"]), 500)
            # Existing source-based diagnostic files must still work with their own checkpoint.
            saved = path / "diagnostics.json"
            saved.write_text(json.dumps({"version": 2, "physics": old_signature, "cases": [{"case_id": 1}]}))
            load_cases(saved, previous)
            with self.assertRaisesRegex(ValueError, "physics differs"):
                load_cases(saved, config)
            changed = path / "mass.xml"
            changed.write_text(source.replace('density="100"', 'density="90"'))
            with self.assertRaisesRegex(ValueError, "physics differs"):
                load_cases(config=dict(config, robot_model_path=str(changed)))

    def test_success_and_collision_take_precedence_at_timeout(self):
        from unittest.mock import patch
        env = RobotWorldEnv(dict(get_config(), max_steps=2, duration_in_target=1))
        self.addCleanup(env.close)
        for crash in (True, False):
            env.reset(options={"start_torque": [0] * 4, "target_pos": [0, 0, .6]})
            _, _, terminated, truncated, _ = env.step([-1] * 4)
            self.assertFalse(terminated or truncated)
            with patch.object(env, "check_floor_collision", return_value=crash):
                _, _, terminated, truncated, info = env.step([-1] * 4)
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertEqual(info["is_success"], not crash)

    def test_solver_warning_cannot_count_as_success(self):
        env = RobotWorldEnv(dict(get_config(), duration_in_target=0))
        self.addCleanup(env.close)
        env.reset(options={"start_torque": [0] * 4, "target_pos": [0, 0, .6]})
        env.data.warning.number[mujoco.mjtWarning.mjWARN_BADQPOS] = 1
        with self.assertRaisesRegex(FloatingPointError, "MuJoCo warning"):
            env.step([-1] * 4)

    def test_sensors_match_integrated_pose_and_invalid_actions_do_not_advance(self):
        env = RobotWorldEnv(get_config())
        self.addCleanup(env.close)
        obs, info = env.reset(seed=42)
        obs["target"][:] = 1
        np.testing.assert_array_equal(env.target_pos, info["target"])
        for action in ([0], [1, 0, np.nan, 0]):
            with self.assertRaises(ValueError):
                env.step(action)
        self.assertEqual(env.steps_passed, 0)
        obs, reward, _, _, info = env.step([1, 0, 0, 0])
        mujoco.mj_forward(env.model, env.data)
        np.testing.assert_allclose(info["tcp"], env.data.site("tcp").xpos, atol=1e-12)
        np.testing.assert_allclose(obs["sensors"], env.data.sensordata, rtol=1e-5, atol=1e-6)
        self.assertEqual(reward, sum(info["rewards"].values()))

    def test_transmission_endpoints_and_pull_direction(self):
        for asset in ("continuums_robot.xml", "continuums_robot_spring.xml"):
            config = get_config()
            config["robot_model_path"] = f"assets/{asset}"
            env = RobotWorldEnv(config)
            try:
                for action, torque in ((-2, 0), (-1, 0), (-.5, .025), (0, .05), (1, .1), (2, .1)):
                    env.reset(seed=3)
                    start_time = env.data.time
                    env.step(np.full(4, action, dtype=np.float32))
                    np.testing.assert_allclose(env.data.ctrl, torque)
                    np.testing.assert_allclose(env.data.actuator_force, torque)
                    np.testing.assert_allclose(env.model.actuator_gear[:, 0] * env.data.actuator_force, -100 * torque)
                    self.assertAlmostEqual(env.data.time - start_time, .01)
                    self.assertFalse(env.data.warning.number.any())
                # Virtual work: qfrc = tendon Jacobian transpose * (-torque/radius).
                mujoco.mj_forward(env.model, env.data)
                if env.data.ten_J.size == env.model.ntendon * env.model.nv:
                    jacobian = env.data.ten_J.reshape(env.model.ntendon, env.model.nv)
                    np.testing.assert_allclose(env.data.qfrc_actuator, jacobian.T @ np.full(4, -10), atol=1e-8)
            finally:
                env.close()

    def test_torque_history_and_legacy_mapping(self):
        config = get_config()
        for invalid in (0, 4.61, np.nan):
            with self.assertRaisesRegex(ValueError, "max_control_torque_nm"):
                RobotWorldEnv(dict(config, max_control_torque_nm=invalid))
        env = RobotWorldEnv(config)
        self.addCleanup(env.close)
        case = {"start_torque": [0.025] * 4, "target_pos": [0, 0, .4]}
        obs, _ = env.reset(options=case)
        np.testing.assert_allclose(obs["agent"][-4:], .025)
        np.testing.assert_allclose(env.last_action, -.5)
        _, _, _, _, info = env.step([-.5] * 4)
        self.assertEqual(info["energy"], 0)
        np.testing.assert_allclose(info["delta_torque_nm"], 0)
        np.testing.assert_allclose(env.model.actuator_forcerange[:, 1], 4.6)
        with self.assertRaisesRegex(ValueError, "start_torque"):
            env.reset(options=dict(case, start_torque=[.101] * 4))
        config.pop("max_control_torque_nm")
        config.pop("observation_mode")
        old = RobotWorldEnv(dict(config, legacy_checkpoint=True))
        self.addCleanup(old.close)
        old.reset(options=case)
        old.step([-1, 0, .5, 1])
        np.testing.assert_allclose(old.data.ctrl, [0, 0, 2.3, 4.6])

    def test_seeded_resets_and_extreme_rollouts(self):
        config = get_config()
        env = RobotWorldEnv(config)
        try:
            check_env(env, skip_render_check=True)
            first, _ = env.reset(seed=72)
            env.step(np.ones(4, dtype=np.float32))
            again, info = env.reset(seed=72)
            for key in first:
                np.testing.assert_array_equal(first[key], again[key])
            self.assertNotIn("stayed_in_target", info)
            self.assertEqual(env.get_rewards(), {})
            rng = np.random.default_rng(100)
            for episode in range(16):
                env.reset(seed=episode)
                for step in range(100):
                    action = np.eye(4, dtype=np.float32)[episode % 4] if episode < 4 else rng.uniform(-1, 1, 4).astype(np.float32)
                    obs, reward, terminated, truncated, info = env.step(action)
                    self.assertTrue(np.isfinite(reward))
                    self.assertTrue(all(np.isfinite(value).all() for value in obs.values()))
                    self.assertFalse(env.data.warning.number.any())
                    if terminated or truncated:
                        break
        finally:
            env.close()

    def test_terminal_info_survives_vector_autoreset(self):
        config = get_config()
        config["max_steps"] = 1
        env = DummyVecEnv([lambda: RobotWorldEnv(config)])
        try:
            env.seed(30)
            env.reset()
            _, _, done, infos = env.step(np.zeros((1, 4), dtype=np.float32))
            self.assertTrue(done[0])
            self.assertEqual(infos[0]["steps_passed"], 1)
            self.assertIn("distance_reward", infos[0]["rewards"])
            self.assertEqual(infos[0]["is_success"], infos[0]["stayed_in_target"])
            before = deepcopy(infos[0])
            env.reset()
            np.testing.assert_array_equal(infos[0]["tcp"], before["tcp"])
            np.testing.assert_array_equal(infos[0]["target"], before["target"])
        finally:
            env.close()

    def test_hold_failure_and_zero_distance_reward(self):
        config = get_config()
        env = RobotWorldEnv(config)
        try:
            env.reset(seed=3)
            # Existing contract counts elapsed intervals after first entry.
            for step in range(1, config["duration_in_target"] + 2):
                env.steps_passed = step
                reached, stayed, _ = env._update_progress(0)
                env.info["reached_target"] = reached
                self.assertEqual(stayed, step == config["duration_in_target"] + 1)
            env.steps_passed += 1
            env.info["reached_target"] = env._update_progress(1)[0]
            env.steps_passed += 1
            self.assertFalse(env._update_progress(0)[1])
            from unittest.mock import patch
            with patch.object(env, "check_floor_collision", return_value=True), \
                 patch.object(env, "_update_progress", return_value=(True, True, False)):
                _, _, terminated, _, info = env.step(np.zeros(4, dtype=np.float32))
                self.assertTrue(terminated)
                self.assertFalse(info["stayed_in_target"])
            info["distance"] = 0
            self.assertTrue(np.isfinite(env.calculate_reward(info)))
        finally:
            env.close()

    def test_fixed_suite_and_regeneration(self):
        config = get_config()
        suite = load_cases(config=config)
        self.assertEqual(len(suite["cases"]), 500)
        self.assertEqual(len({case["case_id"] for case in suite["cases"]}), 500)
        diagnostic = generate_cases(config, count=3, seed=90321)
        self.assertEqual(generate_cases(config, count=3, seed=90321), diagnostic)
        env = RobotWorldEnv(config)
        try:
            for case in diagnostic["cases"]:
                env.reset(seed=case["seed"], options=case)
                self.assertFalse(env.check_floor_collision())
                self.assertFalse(env.data.warning.number.any())
                env.reset(seed=case["seed"], options={"start_torque": case["target_generation_torque"], "target_pos": case["target_pos"]})
                np.testing.assert_allclose(env.data.site_xpos[env.tcp_id], case["target_pos"], atol=1e-10)
        finally:
            env.close()
        config["max_motor_torque_nm"] = 1
        with self.assertRaisesRegex(ValueError, "physics differs"):
            load_cases(config=config)

    def test_paths_missing_statistics_and_interval(self):
        config = get_config()
        self.assertEqual(model_paths(config, timestamp="abc")[0], PROJECT_ROOT / "logs/conti/abc/checkpoint/best_model.zip")
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "best_model.zip"
            model.touch()
            with self.assertRaisesRegex(FileNotFoundError, "vec_normalize.pkl"):
                evaluate(config, trained_model_path=model)
        lo, hi = wilson_interval(250, 500)
        self.assertAlmostEqual((lo + hi) / 2, .5)
        self.assertLess(hi - lo, .09)

    def test_budget_shorter_than_validation_saves_matching_pair(self):
        from unittest.mock import patch
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import ConvertCallback
        from stable_baselines3.common.vec_env import VecNormalize
        from robots.conti import train as trainer
        from robots.conti.testing import load_checkpoint_config

        config = get_config()
        config.update(PC="smoke", max_steps=2, timesteps_per_env=4, eval_freq=1000,
                      n_check_envs=1, timestamp="fallback")
        config["model_kwargs_PPO"].update(n_steps=4, batch_size=4, n_epochs=1)
        with tempfile.TemporaryDirectory() as directory:
            config["output_root"] = directory
            with patch.dict(trainer.N_ENV_MAP, {"smoke": 1}), \
                 patch.object(trainer, "SubprocVecEnv", DummyVecEnv), \
                 patch.object(trainer.wandb, "init"), patch.object(trainer.wandb, "save"), \
                 patch.object(trainer, "WandbCallback", return_value=ConvertCallback(lambda *_: True)):
                path = trainer.train(config)
                with self.assertRaises(FileExistsError):
                    trainer.train(config)
            for name in ("best_model.zip", "vec_normalize.pkl", "config.pkl", "config.json",
                         "robot.xml", "manifest.json", "checksums.json"):
                self.assertTrue(path.with_name(name).is_file())
            saved = load_checkpoint_config(path)
            xml = mujoco.MjModel.from_xml_path(str(path.with_name("robot.xml")))
            np.testing.assert_allclose(xml.actuator_ctrlrange[:, 1], config["max_control_torque_nm"])
            source = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / config["robot_model_path"]))
            np.testing.assert_array_equal(xml.jnt_range, source.jnt_range)
            env = DummyVecEnv([lambda: RobotWorldEnv(saved)])
            try:
                env = VecNormalize.load(str(path.with_name("vec_normalize.pkl")), env)
                env.training = False
                env.norm_reward = False
                model = PPO.load(path, env=env, device="cpu")
                counts = {key: value.count for key, value in env.obs_rms.items()}
                obs = env.reset()
                for _ in range(3):
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, _, _ = env.step(action)
                    self.assertTrue(np.isfinite(reward).all())
                self.assertEqual(counts, {key: value.count for key, value in env.obs_rms.items()})
            finally:
                env.close()
            for name in ("best_model.zip", "vec_normalize.pkl", "config.pkl", "robot.xml"):
                artifact = path.with_name(name)
                original = artifact.read_bytes()
                artifact.write_bytes(original + b"mismatch")
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "checksum"):
                    load_checkpoint_config(path)
                artifact.write_bytes(original)
            path.with_name("checksums.json").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "checksums.json"):
                load_checkpoint_config(path)


if __name__ == "__main__":
    unittest.main()
