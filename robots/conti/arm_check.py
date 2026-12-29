"""Reproduce the tilt, load, reversal and release tests on the upright trial."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from robots.conti.arm import arm_config, TORQUE_NM
from robots.conti.config_baseline import get_config
from robots.conti.env import RobotWorldEnv
from robots.conti.test_set import measure_start


def stress(env, seed):
    """Probe the operating envelope. Retain all slide extrema, including between actions."""
    model, data = env.model, env.data
    mujoco.mj_resetData(model, data)
    data.qpos[0] = 1e-4  # Break the symmetry which can hide buckling under gravity.
    mujoco.mj_forward(model, data)
    slides = data.qpos[2::3].reshape(5, -1)
    peak_slide = -np.inf
    peak_compression = peak_angle = 0.
    min_z = np.inf
    holds = [[0] * 4, [1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [1] * 4, [0] * 4]
    switches = [[1, 0, 1, 0], [0] * 4, [1] * 4, [0] * 4, [1, 1, 0, 0], [0, 0, 1, 1]] * 4
    switches += np.random.default_rng(seed).integers(0, 2, (76, 4)).tolist()
    # Abrupt synchronous pulls from the XML start produced the largest compression.
    pulses = [[1] * 4, [0] * 4] * 10
    poses = []
    for index, pattern in enumerate(holds + switches + pulses):
        if index == len(holds) + len(switches):
            mujoco.mj_resetData(model, data)
            data.qpos[0] = 1e-4
        duration = 120 if index < len(holds) else 1
        if index >= len(holds) + len(switches):
            duration = 8
        data.ctrl[:] = np.array(pattern) * TORQUE_NM
        for _ in range(duration):
            for _ in range(env.frame_skip):
                mujoco.mj_step(model, data)
                if (data.warning.number.any() or not np.isfinite(data.qpos).all()
                        or not np.isfinite(data.qvel).all()):
                    raise FloatingPointError(f"Unstable physics at {data.time:g} s")
                peak_slide = max(peak_slide, slides.max())
                peak_compression = max(peak_compression, -slides.sum(axis=1).min())
            mujoco.mj_forward(model, data)
            min_z = min(min_z, data.site("tcp").xpos[2])
            peak_angle = max(peak_angle, env.bending.measure(data)[0].max())
        if index < len(holds):
            poses.append((data.site("tcp").xpos * 1000).tolist())
    # These are trial acceptance criteria, not mechanical limits in the simulation.
    passed = (peak_slide <= 1e-5 and peak_compression < .018 and min_z > .4
              and peak_angle < 45 and poses[5][2] > 490 and np.linalg.norm(poses[5][:2]) < 1)
    return dict(seed=seed, passed=bool(passed),
                max_control_torque_nm=float(np.max(model.actuator_ctrlrange[:, 1])),
                peak_extension_um=max(0., peak_slide * 1e6),
                peak_compression_mm=peak_compression * 1000, min_tcp_height_mm=min_z * 1000,
                max_module_deg=peak_angle, tcp_after_holds_mm=poses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, help="Also write a new, torque-limited standalone XML.")
    parser.add_argument("--seed", type=int, default=786321)
    parser.add_argument("--elements", type=int, choices=(1, 2, 3, 5), default=3)
    parser.add_argument("--step-us", type=int, choices=(5, 50, 100), default=100)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        path = args.xml or Path(tmp) / "trial.xml"
        cfg = arm_config(get_config(), path, elements=args.elements, timestep_us=args.step_us)
        with RobotWorldEnv(cfg) as env:
            _, drift, _ = measure_start(env, [0.] * 4, args.seed)
            result = stress(env, args.seed)
            result.update(elements=args.elements, timestep_us=args.step_us, reset_drift_mm=drift * 1000)
            result["passed"] &= drift <= .001
            print(json.dumps(result, indent=2, allow_nan=False))
            if not result["passed"]:
                raise SystemExit("Outside the tested upright operating envelope.")


if __name__ == "__main__":
    main()
