"""Four-tendon simulation profiles. No hardware calibration implied."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from robots.conti.env import RobotWorldEnv
from robots.conti.model_generator import RobotParameters, generate_xml
from robots.conti.runtime import effective_xml
from robots.conti.test_set import settled_pose


PROFILE = "upright-v1"
TORQUE_NM = 0.2


def trial_parameters(elements=3, timestep_us=100):
    values = json.loads(Path(__file__).with_name("segment_parameters_upright_trial.json").read_text())
    return RobotParameters(**values, elements_per_segment=[elements] * 5, timestep_s=timestep_us / 1e6)


def arm_config(base, path, *, imu_boundary=None, elements=3, timestep_us=100, parameters=None,
               goal_mm=None):
    """Write the same operating range into the standalone XML and the policy config."""
    config = deepcopy(base)
    params = trial_parameters(elements, timestep_us)
    limit = TORQUE_NM
    goal = .05
    if parameters is not None:
        # A partial JSON overrides the upright trial. Explicit arrays replace whole arrays.
        values = json.loads(Path(parameters).read_text())
        if not isinstance(values, dict):
            raise ValueError("Expected an arm parameter JSON object.")
        limit = values.pop("max_control_torque_nm", limit)
        goal = values.pop("goal_distance", goal)
        try:
            params = RobotParameters(**(asdict(params) | values))
        except TypeError as error:
            raise ValueError(str(error)) from error
    params.validate()
    if type(limit) not in (int, float) or not 0 < limit <= params.max_motor_torque_nm:
        raise ValueError("max_control_torque_nm must be positive and within the motor limit.")
    if goal_mm is not None:
        goal = goal_mm / 1000
    if type(goal) not in (int, float) or not np.isfinite(goal) or goal <= 0:
        raise ValueError("Expected a finite positive goal_distance (m) or --goal-mm (mm).")
    if not np.isclose(round(.01 / params.timestep_s) * params.timestep_s, .01, rtol=0, atol=1e-12):
        raise ValueError("Arm timestep_s must evenly divide the 10 ms control period.")
    config.update(arm_profile=PROFILE if parameters is None else "parametric",
                  arm_parameters=asdict(params), robot_model_path=str(Path(path).resolve()),
                  timestamp=config["timestamp"] + "-arm", control_timestep_s=.01,
                  max_control_torque_nm=limit, max_motor_torque_nm=params.max_motor_torque_nm,
                  pulley_radius_m=params.pulley_radius_m, reset_torque_fraction=.75,
                  bending_limit_deg=45., bending_reward_weight=100., goal_distance=float(goal),
                  imu_boundary=imu_boundary, home_angles_rad=None,
                  observation_mode="dual_imu" if imu_boundary is not None else "single_imu")
    xml = generate_xml(params, imu_boundary=imu_boundary, operating_limit_nm=limit)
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
