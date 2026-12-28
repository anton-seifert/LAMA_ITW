"""Record repeated normal RobotWorldEnv resets for the local Warp C1 check."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from robots.conti.config_baseline import Settings
from robots.conti.env import RobotWorldEnv
from robots.conti.warp_check import build_arm_xml
from robots.conti.warp_trajectory import _axial_limit_rows, _axial_qpos_metadata


def run_reset_probe(*, parameters: Path, seed: int = 613, repetitions: int = 2,
                    elements: int = 3, step_us: float = 100.0) -> dict:
    """Measure same-seed reset repeatability and its first neutral control step."""
    if repetitions < 2:
        raise ValueError("At least two repetitions are required for a repeatability check.")
    xml = build_arm_xml(parameters=parameters, elements=elements, step_us=step_us)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", prefix="conti-c1-reset-",
                                     delete=False) as stream:
        stream.write(xml)
        model_path = Path(stream.name)
    config = deepcopy(Settings)
    config.update(
        robot_model_path=str(model_path.resolve()),
        max_motor_torque_nm=4.6,
        max_control_torque_nm=0.010,
        pulley_radius_m=0.010,
        control_timestep_s=0.010,
        reset_torque_fraction=0.75,
        reset_attempts=8,
        settling_timeout_s=7.0,
        settling_window_s=0.1,
        settling_tcp_m_s=0.004,
        settling_angular_rad_s=0.05,
        settling_axial_m_s=0.001,
        arm_profile="parametric",
        arm_parameters={"elements_per_segment": [elements] * 5},
        render_mode=None,
    )

    import mujoco

    model = mujoco.MjModel.from_xml_string(xml)
    axial_slides = _axial_qpos_metadata(mujoco, model)
    axial_joint_ids = {slide["joint_id"] for slide in axial_slides}
    results = []
    try:
        with RobotWorldEnv(config) as env:
            for repetition in range(repetitions):
                started = time.perf_counter()
                observation, info = env.reset(seed=seed)
                wall_duration_s = time.perf_counter() - started
                qpos = np.asarray(env.data.qpos).copy()
                qvel = np.asarray(env.data.qvel).copy()
                result = {
                    "repetition": repetition + 1,
                    "wall_duration_s": float(wall_duration_s),
                    "settling_time_s": float(info["settling_time_s"]),
                    "attempts": int(info["reset_attempts"]),
                    "start_torque_nm": np.asarray(info["start_torque"]).tolist(),
                    "observation": {name: np.asarray(value).tolist()
                                    for name, value in observation.items()},
                    "qpos": qpos.tolist(),
                    "qvel": qvel.tolist(),
                    "tcp_site_xpos_m": np.asarray(env.data.site("tcp").xpos).tolist(),
                    "sensordata": np.asarray(env.data.sensordata).tolist(),
                    "actuator_force": np.asarray(env.data.actuator_force).tolist(),
                    "axial_qpos": [
                        {
                            "joint_name": slide["name"],
                            "qpos_m": float(qpos[slide["qpos_index"]]),
                            "upper_limit_clearance_m": float(
                                slide["upper_qpos"] - qpos[slide["qpos_index"]]),
                        }
                        for slide in axial_slides
                    ],
                    "nefc": int(env.data.nefc),
                    "axial_limit_rows": _axial_limit_rows(
                        mujoco, env.model, env.data, axial_joint_ids),
                }
                if repetition == 0:
                    action = np.zeros(env.action_space.shape, dtype=np.float32)
                    _, _, terminated, truncated, _ = env.step(action)
                    result["first_zero_action_step"] = {
                        "action": action.tolist(),
                        "applied_torque_nm": np.asarray(env.data.ctrl).tolist(),
                        "time_s": float(env.data.time),
                        "qpos": np.asarray(env.data.qpos).tolist(),
                        "qvel": np.asarray(env.data.qvel).tolist(),
                        "tcp_site_xpos_m": np.asarray(env.data.site("tcp").xpos).tolist(),
                        "sensordata": np.asarray(env.data.sensordata).tolist(),
                        "nefc": int(env.data.nefc),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                    }
                results.append(result)
    finally:
        model_path.unlink(missing_ok=True)

    repeat_comparison = {}
    for key in ("qpos", "qvel", "tcp_site_xpos_m", "sensordata", "actuator_force"):
        first, second = np.asarray(results[0][key]), np.asarray(results[1][key])
        repeat_comparison[key] = {
            "max_abs": float(np.max(np.abs(first - second))),
            "exact": bool(np.array_equal(first, second)),
        }
    repeat_comparison["observation"] = {}
    for key in results[0]["observation"]:
        first = np.asarray(results[0]["observation"][key])
        second = np.asarray(results[1]["observation"][key])
        repeat_comparison["observation"][key] = {
            "max_abs": float(np.max(np.abs(first - second))),
            "exact": bool(np.array_equal(first, second)),
        }
    return {
        "xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        "mujoco_version": mujoco.__version__,
        "parameters_file": str(Path(parameters).expanduser().resolve()),
        "reset_config": {
            "seed": seed,
            "control_limit_nm": 0.010,
            "reset_torque_fraction": 0.75,
            "settling_window_s": 0.1,
            "settling_timeout_s": 7.0,
            "attempt_limit": 8,
            "tcp_limit_m_s": 0.004,
            "angular_velocity_limit_rad_s": 0.05,
            "axial_velocity_limit_m_s": 0.001,
        },
        "scope": "regular RobotWorldEnv reset after random start torque and settling; separate from qpos0 trajectory",
        "repetitions": results,
        "same_seed_repeat_comparison": repeat_comparison,
    }


def cli(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path,
                        default=Path(__file__).with_name("arm_reference.json"))
    parser.add_argument("--seed", type=int, default=613)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--elements", type=int, default=3)
    parser.add_argument("--step-us", type=float, default=100.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = run_reset_probe(parameters=args.parameters, seed=args.seed,
                             repetitions=args.repetitions, elements=args.elements,
                             step_us=args.step_us)
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    cli()
