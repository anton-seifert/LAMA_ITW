"""Opt-in operating point for the five-module arm. No hardware calibration implied."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from robots.conti.env import RobotWorldEnv
from robots.conti.model_generator import RobotParameters, generate_xml
from robots.conti.runtime import effective_xml
from robots.conti.test_set import settled_pose


PROFILE = "upright-v1"
TORQUE_NM = 0.010


def trial_parameters(elements=3, timestep_us=100):
    values = json.loads(Path(__file__).with_name("segment_parameters_upright_trial.json").read_text())
    return RobotParameters(**values, elements_per_segment=[elements] * 5, timestep_s=timestep_us / 1e6)


def arm_config(base, path, *, imu_boundary=None, elements=3, timestep_us=100):
    """Write the same operating range into the standalone XML and the policy config."""
    config = deepcopy(base)
    params = trial_parameters(elements, timestep_us)
    config.update(arm_profile=PROFILE, robot_model_path=str(Path(path).resolve()),
                  timestamp=config["timestamp"] + "-arm", control_timestep_s=.01,
                  max_control_torque_nm=TORQUE_NM, max_motor_torque_nm=params.max_motor_torque_nm,
                  pulley_radius_m=params.pulley_radius_m, reset_torque_fraction=.75,
                  bending_limit_deg=45., bending_reward_weight=100., goal_distance=.05,
                  imu_boundary=imu_boundary, home_angles_rad=None,
                  observation_mode="dual_imu" if imu_boundary is not None else "single_imu")
    xml = generate_xml(params, imu_boundary=imu_boundary, operating_limit_nm=TORQUE_NM)
    with Path(path).open("xb") as stream:
        stream.write(effective_xml(xml.encode(), config))
    return config


def add_targets(config):
    """Measure separate training and validation goals at actual steady-state poses."""
    # The nominal 0.5 m start separation is unreachable in this operating range.
    banks = {"training_targets_m": [(.008, 0), (.0098, .0035), (.0035, .0098)],
             "validation_targets_m": [(.0085, .0055), (.0055, .0085)]}
    with RobotWorldEnv(config) as env:
        for key, pulls in banks.items():
            config[key] = [
                settled_pose(env, np.roll([x, y, 0., 0.], turn), config["seed"]).tolist()
                for x, y in pulls for turn in range(4)
            ]


def pilot_config(config):
    """Small CPU PPO run with two validation windows. No nominal benchmark."""
    config.update(algo="PPO", device="cpu", n_train_envs=4, n_check_envs=1,
                  max_steps=160, timesteps_per_env=2048, eval_freq=1024, n_eval_episodes=8,
                  timestamp=config["timestamp"] + "-pilot")
    config["model_kwargs_PPO"].update(n_steps=256, batch_size=128, n_epochs=4)
