"""Load and validate the JSON configuration for modular Torch PPO."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np


CONFIG_PATH = Path(__file__).with_name("modular_torch_config.json")


def default_config() -> dict:
    """Return a fresh config with a unique, filesystem-safe run identifier."""
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["run_id"] = f"{time.strftime('%Y%m%d-%H%M%S')}-modular-torch"
    return config


def load_config(path: str | Path | None = None) -> dict:
    """Read and validate a config without importing policy or simulation code."""
    source = CONFIG_PATH if path is None else Path(path)
    try:
        config = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read modular Torch config {source}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError("The modular Torch config must be a JSON object.")
    if not config.get("run_id"):
        config["run_id"] = f"{time.strftime('%Y%m%d-%H%M%S')}-modular-torch"
    validate_config(config)
    return deepcopy(config)


def resolve_profile_path(config: dict) -> Path:
    """Resolve the profile path from the package, independent of the CWD."""
    path = Path(config["profile_path"])
    if not path.is_absolute():
        path = Path(__file__).parent / path
    return path.resolve()


def validate_config(config: dict) -> None:
    """Reject malformed budgets, network shapes, and physical ranges early."""
    for key in ("seed", "num_envs", "total_timesteps", "max_episode_steps", "hold_steps"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if config["total_timesteps"] % config["num_envs"]:
        raise ValueError("total_timesteps must be divisible by num_envs for an exact transition budget.")
    if config.get("device") not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'.")
    physics_backend = config.setdefault("physics_backend", "auto")
    if physics_backend not in ("auto", "mujoco-cpu", "warp"):
        raise ValueError("physics_backend must be 'auto', 'mujoco-cpu', or 'warp'.")
    physics_device = config.setdefault("physics_device", "auto")
    if physics_device not in ("auto", "cpu", "cuda"):
        raise ValueError("physics_device must be 'auto', 'cpu', or 'cuda'.")
    if not isinstance(config.get("run_id"), str) or not config["run_id"].strip():
        raise ValueError("run_id must be a non-empty string.")
    if not isinstance(config.get("profile_path"), str) or not config["profile_path"]:
        raise ValueError("profile_path must name the experimental profile JSON.")
    if not isinstance(config.get("output_root"), str) or not config["output_root"]:
        raise ValueError("output_root must be a non-empty repository-relative path.")

    control_period = float(config.get("control_timestep_s", 0.0))
    if not np.isfinite(control_period) or control_period <= 0:
        raise ValueError("control_timestep_s must be finite and positive.")
    action_limit = float(config.get("action_limit_nm", 0.0))
    if not np.isfinite(action_limit) or action_limit <= 0:
        raise ValueError("action_limit_nm must be finite and positive.")
    radius = float(config.get("goal_radius_m", 0.0))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("goal_radius_m must be finite and positive.")

    bank = config.get("goal_bank")
    if not isinstance(bank, dict):
        raise ValueError("goal_bank must be a JSON object.")
    levels = np.asarray(bank.get("torque_levels_nm", []), dtype=float)
    if (levels.ndim != 1 or len(levels) < 2 or not np.isfinite(levels).all()
            or np.any(levels < 0) or not np.any(levels > 0)):
        raise ValueError("goal_bank.torque_levels_nm must contain zero and positive finite torques.")
    if np.any(levels > action_limit):
        raise ValueError("goal_bank.torque_levels_nm may not exceed action_limit_nm.")
    for key in ("train_cells", "validation_cells", "test_cells"):
        if type(bank.get(key)) is not int or bank[key] < 1:
            raise ValueError(f"goal_bank.{key} must be a positive integer.")
    cell_size = float(bank.get("cell_size_m", 0.0))
    if not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("goal_bank.cell_size_m must be finite and positive.")
    bank_seed = bank.get("split_seed")
    if type(bank_seed) is not int or bank_seed < 0:
        raise ValueError("goal_bank.split_seed must be a nonnegative integer.")
    if float(bank.get("settle_timeout_s", 0)) <= 0 or float(bank.get("settle_window_s", 0)) <= 0:
        raise ValueError("Goal-bank settle timeout and window must be positive.")

    observation = config.get("observation")
    if not isinstance(observation, dict):
        raise ValueError("observation must be a JSON object.")
    if type(observation.get("dual_imu")) is not bool:
        raise ValueError("observation.dual_imu must be true or false.")
    if observation["dual_imu"]:
        boundary = observation.get("imu_boundary")
        if type(boundary) is not int or boundary < 1:
            raise ValueError("dual IMU requires a positive integer imu_boundary.")
    sensor_dr = observation.get("sensor_dr")
    if not isinstance(sensor_dr, dict):
        raise ValueError("observation.sensor_dr must be a JSON object.")
    for key, value in sensor_dr.items():
        if not np.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"observation.sensor_dr.{key} must be finite and nonnegative.")

    reward = config.get("reward")
    if not isinstance(reward, dict) or not reward:
        raise ValueError("reward must be a non-empty JSON object of weights.")
    for key, value in reward.items():
        if not np.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"reward.{key} must be finite and nonnegative.")

    network = config.get("network")
    if not isinstance(network, dict):
        raise ValueError("network must be a JSON object.")
    if network.get("activation") not in ("tanh", "relu", "elu"):
        raise ValueError("network.activation must be tanh, relu, or elu.")
    for key in ("actor_hidden_sizes", "critic_hidden_sizes"):
        sizes = network.get(key)
        if (not isinstance(sizes, list) or not sizes
                or any(type(size) is not int or size < 1 for size in sizes)):
            raise ValueError(f"network.{key} must be a non-empty list of positive integers.")
    if not np.isfinite(float(network.get("initial_log_std", 0))):
        raise ValueError("network.initial_log_std must be finite.")

    ppo = config.get("ppo")
    if not isinstance(ppo, dict):
        raise ValueError("ppo must be a JSON object.")
    for key in ("n_steps", "batch_size", "n_epochs", "eval_freq", "eval_episodes"):
        if type(ppo.get(key)) is not int or ppo[key] < 1:
            raise ValueError(f"ppo.{key} must be a positive integer.")
    rollout = ppo["n_steps"] * config["num_envs"]
    if ppo["batch_size"] > rollout:
        raise ValueError("ppo.batch_size may not exceed n_steps × num_envs.")
    if any(not np.isfinite(float(ppo[key])) for key in ("learning_rate", "gamma", "gae_lambda", "clip_range", "vf_coef", "ent_coef", "max_grad_norm")):
        raise ValueError("PPO scalar hyperparameters must be finite.")
    if not 0 < float(ppo["learning_rate"]) or not 0 < float(ppo["gamma"]) <= 1:
        raise ValueError("PPO learning_rate must be positive and gamma must lie in (0, 1].")
    if not 0 <= float(ppo["gae_lambda"]) <= 1 or not 0 < float(ppo["clip_range"]) < 1:
        raise ValueError("PPO gae_lambda must lie in [0,1] and clip_range in (0,1).")
