"""Continuum experiment defaults for the motor-torque/pulley model.

Versioned reference. Edit config.py for local experiments. get_config() gives each default run an
independent copy and a fresh timestamp, including the nested algorithm settings.
"""

from copy import deepcopy
import time

import torch.nn as nn


Settings = {
    # Runtime and model selection.
    "PC": "An",  # Worker presets in train.py: An=26, Ar=30, IT=11.
    # Optional: add "n_train_envs": 4 to override the PC preset.
    "robot_model_path": "assets/continuums_robot.xml",
    "render_mode": "human",  # Used by the renderer; training does not open a viewer.
    "seed": 42,
    "device": "cpu",
    "env": "RobotWorldEnv",  # Retained for existing configuration consumers.
    "algo": "PPO",  # PPO or SAC.
    "output_root": "logs/conti",  # Relative to the repository, never to cwd.
    "robot": "conti",
    "observation_mode": "single_imu",  # dual_imu needs a second accel + gyro site in the XML.
    "home_angles_rad": None,  # None uses the straight XML reference. Or provide four calibrated angles.
    "max_motor_torque_nm": 4.6,
    "max_control_torque_nm": 0.1,  # Provisional nominal simulation range, not a hardware rating.
    "pulley_radius_m": 0.01,
    "reset_torque_fraction": 0.75,  # Fraction of the operating limit, not the motor rating.
    # Simulation thresholds measured on independent starts. Units apply per DOF.
    "settling_timeout_s": 7.0,
    "settling_window_s": 0.1,
    "settling_tcp_m_s": 0.004,
    "settling_angular_rad_s": 0.05,
    "settling_axial_m_s": 0.001,
    "reset_attempts": 8,
    "control_timestep_s": 0.01,  # Ten 1 ms physics substeps per action.
    "test_cases": 500,
    "test_seed": 20261224,  # Separate from training and callback evaluation.

    # Episode boundaries, measured in control steps (0.01 s for the default XML).
    "goal_distance": 0.05,  # Metres.
    "max_steps": 500,
    "truncated_distance_steps": 200,
    "duration_in_target": 50,

    # Reward weights. Historical keys are preserved for saved experiments.
    "distance_reward": 73,
    "energy_reward": 0,  # Squared action changes, not physical energy.
    "in_range_reward": 58,
    "goal_reward": 219,
    "bending_limit_deg": 45.0,  # Per module, measured between its two boundary axes.
    "bending_reward_weight": 100.0,  # Provisional coefficient per radian squared above the limit.
    "singularity_reward_factor": 0,  # Squared generalized velocity penalty.
    "truncated_distance_reward": 285,
    "crash_reward": 46,
    "floor_distance_reward": 26,

    # SB3 budget = timesteps_per_env * worker count; PPO may finish a rollout.
    "timesteps_per_env": 500_000,
    "eval_freq": 15_000,  # Vector steps between callbacks, not total transitions.
    "n_check_envs": 2,
    "n_eval_episodes": 20,  # Total episodes across the evaluation workers.

    "model_kwargs_PPO": {
        "learning_rate": 3e-4,
        "n_steps": 1024,
        "batch_size": 512,
        "clip_range": 0.2,
        "policy_kwargs": {
            "net_arch": [128, 128],
            "activation_fn": nn.Tanh,
            "ortho_init": True,
        },
    },
    "model_kwargs_SAC": {
        "learning_rate": 3e-4,
        "buffer_size": 500_000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "learning_starts": 100,
        "train_freq": 64,
        "gradient_steps": 64,
        "policy_kwargs": {
            "net_arch": {"pi": [256, 256], "qf": [256, 256]},
            "activation_fn": nn.ReLU,
        },
    },
    "score": None,  # Reserved experiment result field.
    "timestamp": time.strftime("%Y%m%d-%H%M%S"),
}


def get_config():
    """Return editable defaults for a new run without sharing nested dictionaries."""
    config = deepcopy(Settings)
    config["timestamp"] = time.strftime("%Y%m%d-%H%M%S")
    return config
