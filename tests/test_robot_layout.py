"""Smoke tests for package boundaries, simulation, and saved-policy compatibility."""

import contextlib
import copy
from functools import partial
import importlib
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from shared.models import model_paths
from shared.paths import PROJECT_ROOT
from shared import render as renderer


@contextlib.contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def robot_config(robot):
    if robot == "conti":
        from robots.conti.config_baseline import get_config
        return get_config()
    return copy.deepcopy(importlib.import_module(f"robots.{robot}.config").Settings)


def environment(robot, config):
    cls = importlib.import_module(f"robots.{robot}.env").RobotWorldEnv
    kwargs = {"target_angle": config["target_angle_check"]} if robot == "dof3" else {}
    return cls(config=config, **kwargs)


class NoTrackingCallback(BaseCallback):
    def __init__(self, **kwargs):
        super().__init__()

    def _on_step(self):
        return True


class RobotLayoutTests(unittest.TestCase):
    def test_subprocess_environment_imports(self):
        for robot in ("dof2", "dof3", "conti"):
            with self.subTest(robot=robot):
                vec = SubprocVecEnv([partial(environment, robot, robot_config(robot))],
                                   start_method="spawn")
                try:
                    obs = vec.reset()
                    actions = np.zeros((1, *vec.action_space.shape), dtype=np.float32)
                    _, rewards, _, _ = vec.step(actions)
                    self.assertTrue(np.isfinite(rewards).all())
                finally:
                    vec.close()

    def test_environments_from_another_working_directory(self):
        with tempfile.TemporaryDirectory() as directory, working_directory(directory):
            for robot in ("dof2", "dof3", "conti"):
                with self.subTest(robot=robot):
                    config = robot_config(robot)
                    env = environment(robot, config)
                    try:
                        check_env(env, warn=True, skip_render_check=True)
                        obs, _ = env.reset(seed=42)
                        self.assertTrue(env.observation_space.contains(obs))
                        for _ in range(5):
                            obs, reward, terminated, truncated, _ = env.step(
                                np.zeros(env.action_space.shape, dtype=np.float32)
                            )
                            self.assertTrue(env.observation_space.contains(obs))
                            self.assertTrue(np.isfinite(reward))
                            if terminated or truncated:
                                obs, _ = env.reset(seed=42)
                    finally:
                        env.close()
                    # Absolute asset paths must preserve the same target sampling.
                    absolute_config = copy.deepcopy(config)
                    absolute_config["robot_model_path"] = str(PROJECT_ROOT / config["robot_model_path"])
                    absolute_env = environment(robot, absolute_config)
                    relative_env = environment(robot, config)
                    try:
                        actual, _ = absolute_env.reset(seed=123)
                        expected, _ = relative_env.reset(seed=123)
                        for key in actual:
                            np.testing.assert_array_equal(actual[key], expected[key])
                    finally:
                        absolute_env.close()
                        relative_env.close()

    def test_archived_models_and_shared_renderer(self):
        for robot, folder, config_name in (
            ("dof2", "2DOF", "config_test.py"),
            ("dof3", "3DOF", "config_3DOF.py"),
        ):
            with self.subTest(robot=robot):
                model_dir = PROJECT_ROOT / "Media&Models" / folder / "Model"
                config = runpy.run_path(str(model_dir / config_name))["Settings"]
                config["max_steps"] = 2
                model_path, stats_path = model_paths(config, trained_model_path=model_dir / "best_model.zip")
                self.assertEqual(stats_path, model_dir / "vec_normalize.pkl")
                vec = DummyVecEnv([lambda: environment(robot, config)])
                try:
                    vec = VecNormalize.load(str(stats_path), vec)
                    vec.training = False
                    vec.norm_reward = False
                    model = PPO.load(model_path, env=vec, device="cpu")
                    obs = vec.reset()
                    action, _ = model.predict(obs, deterministic=True)
                    _, rewards, _, _ = vec.step(action)
                    self.assertTrue(np.isfinite(rewards).all())
                finally:
                    vec.close()
                self.render_without_display(robot, config, model_path)

    def render_without_display(self, robot, config, model_path):
        cls = importlib.import_module(f"robots.{robot}.env").RobotWorldEnv
        # Exercise policy/normalization loading, env dispatch and final diagnostics;
        # only the GUI, plotting and delay are replaced.
        with patch.object(cls, "render", return_value=None), \
             patch.object(renderer.time, "sleep"), \
             patch.object(renderer, "collect_and_plot"), \
             patch.object(renderer.os, "makedirs"):
            renderer.render(config=config, trained_model_path=model_path, render_mode="human")

    def test_short_training_and_checkpoint_round_trip(self):
        for robot in ("dof2", "dof3", "conti"):
            with self.subTest(robot=robot), tempfile.TemporaryDirectory() as directory, working_directory(directory):
                trainer = importlib.import_module(f"robots.{robot}.train")
                config = robot_config(robot)
                config.update(PC="smoke", max_steps=2, timesteps_per_env=16,
                              eval_freq=4, n_check_envs=1, n_eval_episodes=1,
                              timestamp="smoke", device="cpu")
                if robot == "conti":
                    config["output_root"] = str(Path(directory) / "conti")
                key = "model_kwargs" if robot == "dof2" else "model_kwargs_PPO"
                config[key].update(n_steps=8, batch_size=8, n_epochs=1)
                with patch.dict(trainer.N_ENV_MAP, {"smoke": 1}), \
                     patch.object(trainer, "SubprocVecEnv", DummyVecEnv), \
                     patch.object(trainer.wandb, "init"), \
                     patch.object(trainer.wandb, "save") as upload, \
                     patch.object(trainer, "WandbCallback", NoTrackingCallback):
                    trainer.train(config)
                    if robot == "conti":
                        upload.assert_not_called()  # Never publish local Python source.
                        self.assertTrue(model_paths(config)[0].with_name("parameters.json").is_file())
                    else:
                        config_upload = Path(upload.call_args_list[0].args[0])
                        self.assertEqual(config_upload, PROJECT_ROOT / "robots" / robot / "config.py")
                        self.assertTrue(config_upload.is_file())
                model_path = Path(directory) / "models/PPO_training/best_models/best_model_smoke/best_model.zip"
                if robot == "conti":
                    model_path = model_paths(config)[0]
                self.assertTrue(model_path.is_file())
                self.assertTrue(model_path.with_name("vec_normalize.pkl").is_file())
                self.render_without_display(robot, config, model_path)
                if robot == "conti":
                    from robots.conti.testing import test as evaluate
                    import json
                    from robots.conti.test_set import generate_cases
                    cases_path = Path(directory) / "smoke.json"
                    cases_path.write_text(json.dumps(generate_cases(config, count=2, seed=86420)))
                    with patch("robots.conti.testing.get_config", side_effect=AssertionError):
                        result = evaluate(trained_model_path=model_path, cases_path=cases_path)
                    self.assertEqual(result["cases"], 2)
                    self.assertTrue((Path(result["report_dir"]) / "episodes.csv").is_file())
                    self.assertFalse((Path(directory) / "models").exists())

    def test_conti_default_configs_are_independent(self):
        from robots.conti.config_baseline import get_config, Settings

        with patch("robots.conti.config_baseline.time.strftime", return_value="fresh-run"):
            config = get_config()
        config["model_kwargs_PPO"]["policy_kwargs"]["net_arch"].append(1)
        self.assertEqual(config["timestamp"], "fresh-run")
        self.assertEqual(Settings["model_kwargs_PPO"]["policy_kwargs"]["net_arch"], [128, 128])
        self.assertEqual(get_config()["model_kwargs_PPO"]["policy_kwargs"]["net_arch"], [128, 128])

    def test_conti_training_failure_closes_resources(self):
        from robots.conti import train as trainer
        from unittest.mock import Mock

        config = robot_config("conti")
        config.update(PC="smoke", n_check_envs=1, timestamp="cleanup")
        created_envs = []
        make_envs = trainer._make_envs

        def record_env(*args, **kwargs):
            env = make_envs(*args, **kwargs)
            env.close = Mock(wraps=env.close)
            created_envs.append(env)
            return env

        with tempfile.TemporaryDirectory() as directory, working_directory(directory), \
             patch.dict(trainer.N_ENV_MAP, {"smoke": 1}), \
             patch.object(trainer, "SubprocVecEnv", DummyVecEnv), \
             patch.object(trainer, "_make_envs", side_effect=record_env), \
             patch.object(trainer.wandb, "init") as tracking, \
             patch.object(trainer.wandb, "save"), \
             patch.object(trainer, "WandbCallback", NoTrackingCallback), \
             patch.object(PPO, "learn", side_effect=RuntimeError("training interrupted")):
            config["output_root"] = str(Path(directory) / "conti")
            with self.assertRaisesRegex(RuntimeError, "training interrupted"):
                trainer.train(config)
            self.assertEqual(len(created_envs), 2)
            for env in created_envs:
                env.close.assert_called_once()
            tracking.return_value.finish.assert_called_once_with(exit_code=1)

    def test_saved_3dof_evaluation(self):
        from robots.dof3.testing import test as evaluate
        from robots.dof3.test_set import test_start_config

        model_dir = PROJECT_ROOT / "Media&Models/3DOF/Model"
        config = runpy.run_path(str(model_dir / "config_3DOF.py"))["Settings"]
        config["max_steps"] = 2
        result = evaluate(test_start_config[:2], config,
                          trained_model_path=model_dir / "best_model.zip", replay_failures=False)
        self.assertEqual(len(result), 5)
        self.assertTrue(np.isfinite(result).all())

    def test_module_entry_points(self):
        modules = [f"robots.{robot}.{entry}" for robot in ("dof2", "dof3", "conti")
                   for entry in ("run", "train")]
        modules += ["robots.dof3.testing", "robots.dof3.tune", "robots.conti.testing", "robots.conti.test_set", "shared.render"]
        for module in modules:
            with self.subTest(module=module):
                result = subprocess.run([sys.executable, "-m", module, "--help"],
                                        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
