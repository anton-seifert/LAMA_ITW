"""Continuum experiment defaults for the motor-torque/pulley model.

Versioned reference. Edit config.py for local experiments. get_config() gives each default run an
independent copy and a fresh timestamp, including the nested algorithm settings.
"""

from copy import deepcopy
import time

import torch.nn as nn


Settings = {
    # Reward weights — each line describes the weighted contribution for one step.
    # d = TCP error [m], h = absolute TCP height above the floor [m], w = weight.
    "distance_reward":            73,    # −w · ln(d)
    "in_range_reward":            58,    # +w per step inside the goal radius
    "goal_reward":               219,    # +w on successful hold
    "truncated_distance_reward": 285,    # −w on stall outside the goal radius
    "crash_reward":               46,    # −w on floor contact
    "floor_distance_reward":      26,    # −w · exp(−h)
    "bending_reward_weight":     100.0,  # −w · sum of squared excess angles [rad²] per module
    "energy_reward":               0,    # −w · sum(Δaction²) · (1 + 10 · exp(−d))
    "singularity_reward_factor":   0,    # −w · sum(qvel²), generalized velocity

    # Task and episode limits. Durations count control steps, 10 ms each by default.
    "goal_distance": 0.05,  # Metres.
    "duration_in_target": 50,
    "truncated_distance_steps": 200,
    "max_steps": 500,
    "bending_limit_deg": 45.0,  # Soft reward threshold per module.

    # Robot and transmission. The --arm trial sets its own XML and limits in arm.py.
    "robot_model_path": "assets/continuums_robot.xml",
    "max_motor_torque_nm": 4.6,    # Actuator ceiling.
    "max_control_torque_nm": 0.1,  # Provisional operating range for the nominal simulation.
    "pulley_radius_m": 0.01,
    "control_timestep_s": 0.01,    # Ten 1 ms physics substeps per nominal action.

    # Sensor inputs and calibration.
    "observation_mode": "single_imu",  # dual_imu needs a second accel + gyro site in the XML.
    "home_angles_rad": None,  # Straight XML reference or four calibrated angles.

    # Reset under constant load. Angular and axial limits apply per DOF.
    "reset_torque_fraction": 0.75,  # Fraction of the operating limit.
    "reset_attempts": 8,
    "settling_timeout_s": 7.0,
    "settling_window_s": 0.1,
    "settling_tcp_m_s": 0.004,
    "settling_angular_rad_s": 0.05,
    "settling_axial_m_s": 0.001,

    # Training. Budget = timesteps_per_env × workers. PPO finishes its rollout.
    "algo": "PPO",  # PPO or SAC.
    "PC": "An",  # An=26, Ar=30, IT=11. Override with "n_train_envs": 4, for example.
    "timesteps_per_env": 500_000,
    "seed": 42,
    "device": "cpu",

    # Validation during training.
    "eval_freq": 15_000,  # Vector steps between evaluations.
    "n_check_envs": 2,
    "n_eval_episodes": 20,  # Total across the validation workers.

    # Held-out test suite.
    "test_cases": 500,
    "test_seed": 20261224,

    # Output and run identity.
    "output_root": "logs/conti",  # Relative to the repository.
    "render_mode": "human",
    "env": "RobotWorldEnv",
    "robot": "conti",
    "score": None,  # Reserved experiment result field.
    "timestamp": time.strftime("%Y%m%d-%H%M%S"),

    # Algorithm-specific settings.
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
}


def get_config():
    """Return editable defaults for a new run without sharing nested dictionaries."""
    config = deepcopy(Settings)
    config["timestamp"] = time.strftime("%Y%m%d-%H%M%S")
    return config
