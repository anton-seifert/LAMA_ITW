"""Generate and load fixed simulation cases, separate from training resets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import mujoco

from robots.conti.config import get_config
from robots.conti.env import RobotWorldEnv, ResetError
from shared.paths import project_path

DEFAULT_CASES = Path(__file__).with_name("test_cases.json")


def settled_pose(env, torque, seed):
    """Verify an independent 100 ms hold, returning the pose at reset."""
    env.reset(seed=seed, options={"start_torque": torque, "target_pos": [0, 0, 0.5]})
    model, data = env.model, env.data
    xyz = data.site_xpos[env.tcp_id].copy()
    for _ in range(round(0.1 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        drift = np.linalg.norm(data.site_xpos[env.tcp_id] - xyz)
        if not np.isfinite(drift) or drift > 0.001 or data.warning.number.any() or env.check_floor_collision():
            raise ResetError("Pose failed the 100 ms hold check (drift > 1 mm, contact or warning).")
    return xyz


def physics_signature(config):
    return {
        "xml_sha256": config.get("source_xml_sha256") or hashlib.sha256(
            project_path(config["robot_model_path"]).read_bytes()).hexdigest(),
        "max_motor_torque_nm": config["max_motor_torque_nm"],
        "pulley_radius_m": config["pulley_radius_m"],
        "control_timestep_s": config["control_timestep_s"],
    }


def generate_cases(config, count=500, seed=20260911):
    """Sample starts and targets reached by the simulator under bounded torques.

    These targets are observed poses, not a guarantee of static equilibrium or
    a collision-free transition from every paired start. No policy is used.
    """
    if count < 1:
        raise ValueError("count must be positive")
    rng = np.random.default_rng(seed)
    cases = []
    env = RobotWorldEnv(config)
    try:
        for attempt in range(count * 100):
            start = rng.uniform(0, config["max_motor_torque_nm"] * config["reset_torque_fraction"], env.model.nu)
            # Log-spaced effort avoids concentrating goals in tightly folded poses.
            goal = (rng.uniform(0, 1, env.model.nu) * config["max_motor_torque_nm"]
                    * np.exp(rng.uniform(np.log(0.005), 0)))
            poses = []
            valid = True
            for torque in (start, goal):
                env.reset(seed=seed + attempt, options={"start_torque": torque, "target_pos": [0, 0, 0.5]})
                poses.append(env.data.site_xpos[env.tcp_id].copy())
                valid &= not env.check_floor_collision() and np.isfinite(env.data.qpos).all()
                valid &= not env.data.warning.number.any()
            radius = np.linalg.norm(poses[1])
            theta = np.arccos(np.clip(poses[1][2] / max(radius, 1e-12), -1, 1))
            in_training_sector = 0.2 <= radius <= 0.55 and 0.07 <= theta <= np.pi / 2
            if (not valid or not in_training_sector
                    or np.linalg.norm(poses[0] - poses[1]) <= 2 * config["goal_distance"]):
                continue
            cases.append({"case_id": len(cases), "seed": seed + attempt,
                          "start_torque": start.tolist(), "target_pos": poses[1].tolist(),
                          "target_generation_torque": goal.tolist()})
            if len(cases) == count:
                break
        if len(cases) != count:
            raise RuntimeError(f"Only found {len(cases)} valid cases after {count * 100} attempts.")
    finally:
        env.close()
    return {"version": 1, "seed": seed, "physics": physics_signature(config),
            "target_distribution": "Simulation-reached TCP poses in the training spherical sector; log-spaced motor effort",
            "cases": cases}


def load_cases(path=DEFAULT_CASES, config=None):
    suite = json.loads(Path(path).read_text())
    if suite["version"] != 1 or not suite["cases"]:
        raise ValueError("Unsupported or empty continuum test suite.")
    if config is not None and suite["physics"] != physics_signature(config):
        raise ValueError("Test suite physics differs from the checkpoint. Generate a separate matching suite.")
    return suite


def cli():
    parser = argparse.ArgumentParser(description="Generate a fixed continuum evaluation set.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; existing suites are preserved.")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260911)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new filename to preserve the benchmark.")
    suite = generate_cases(get_config(), args.count, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(suite, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {len(suite['cases'])} cases to {args.output}")


if __name__ == "__main__":
    cli()
