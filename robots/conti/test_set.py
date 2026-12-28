"""Generate and load fixed simulation cases, separate from training resets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import mujoco

from robots.conti.settings import get_config
from robots.conti.env import RobotWorldEnv, ResetError
from robots.conti.runtime import effective_xml
from shared.paths import project_path

LEGACY_CASES = Path(__file__).with_name("test_cases.json")
DEFAULT_CASES = Path(__file__).with_name("test_cases_v2.json")


def measure_start(env, torque, seed):
    """Measure the settled pose and peak TCP drift in the next 100 ms."""
    env.reset(seed=seed, options={"start_torque": torque, "target_pos": [0, 0, 0.5]})
    model, data = env.model, env.data
    xyz = data.site_xpos[env.tcp_id].copy()
    angles, _ = env.bending.measure(data)
    peak_drift = 0.0
    for _ in range(round(0.1 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        drift = np.linalg.norm(data.site_xpos[env.tcp_id] - xyz)
        if not np.isfinite(drift) or data.warning.number.any() or env.check_floor_collision():
            raise ResetError("Non-finite TCP, contact or warning during the 100 ms hold.")
        peak_drift = max(peak_drift, float(drift))
    return xyz, peak_drift, float(angles.max(initial=0.0))


def settled_pose(env, torque, seed):
    """Only accept poses with at most 1 mm drift during an independent hold."""
    xyz, drift, _ = measure_start(env, torque, seed)
    if drift > 0.001:
        raise ResetError(f"TCP drift {drift * 1000:.3f} mm exceeded 1 mm during the 100 ms hold.")
    return xyz


def physics_signature(config, *, source_only=False):
    signature = {
        "max_motor_torque_nm": config["max_motor_torque_nm"],
        "pulley_radius_m": config["pulley_radius_m"],
        "control_timestep_s": config["control_timestep_s"],
    }
    if source_only or config.get("legacy_checkpoint"):
        # Older suites recorded the input file before applying transmission overrides.
        signature["xml_sha256"] = config.get("source_xml_sha256") or hashlib.sha256(
            project_path(config["robot_model_path"]).read_bytes()).hexdigest()
    else:
        # Changing a slider default must not invalidate byte-identical run snapshots.
        signature["effective_xml_sha256"] = config.get("snapshot_sha256") or hashlib.sha256(
            effective_xml(project_path(config["robot_model_path"]).read_bytes(), config)).hexdigest()
    if not config.get("legacy_checkpoint"):
        signature.update({key: config[key] for key in
                          ("max_control_torque_nm", "reset_torque_fraction", "settling_timeout_s",
                           "settling_window_s", "settling_tcp_m_s", "settling_angular_rad_s",
                           "settling_axial_m_s")})
    return signature


def _generate_case(job):
    """One deterministic stream per ID makes results independent of worker count."""
    config, case_id, seed = job
    rng = np.random.default_rng(seed)
    env = RobotWorldEnv(config)
    try:
        # Draw across five elevation bands and all four azimuth quadrants.
        # The four guides run in +X, +Y, -X, -Y order. Check the actual pose below.
        band, quadrant = case_id % 5, (case_id // 5) % 4
        low, high = 18 * band, 18 * (band + 1)
        limit = config["max_control_torque_nm"]
        for _ in range(100):
            phi = rng.uniform(0, np.pi / 2)
            pull = rng.uniform(max(0, (low - 20) / 100), min(1, (high + 12) / 70))
            command = pull * np.array([np.cos(phi), np.sin(phi), 0., 0.])
            # Equal preload within an antagonistic pair leaves room for both pulls.
            command += np.tile(rng.uniform(0, np.minimum(.1, 1 - command[:2])), 2)
            goal = limit * np.roll(command, quadrant)
            try:
                target = settled_pose(env, goal, seed)
            except ResetError:
                continue
            theta = np.degrees(np.arctan2(np.linalg.norm(target[:2]), target[2]))
            azimuth = np.arctan2(target[1], target[0]) % (2 * np.pi)
            if not (low <= theta < high and int(azimuth / (np.pi / 2)) == quadrant):
                continue
            start = rng.uniform(0, limit * config["reset_torque_fraction"], env.model.nu)
            try:
                initial = settled_pose(env, start, seed)
            except ResetError:
                continue
            if np.linalg.norm(initial - target) > 2 * config["goal_distance"]:
                return {"case_id": case_id, "seed": seed, "start_torque": start.tolist(),
                        "start_tcp_m": initial.tolist(), "target_pos": target.tolist(),
                        "target_generation_torque": goal.tolist()}
        raise RuntimeError(f"No settled pair after 100 attempts for case {case_id}, "
                           f"polar angle {low}–{high}°, quadrant {quadrant}. Check model and torque limits.")
    finally:
        env.close()


def generate_cases(config, count=500, seed=20261224, workers=1):
    """Generate an independent angularly stratified suite without a policy."""
    if count < 1 or workers < 1:
        raise ValueError("count and workers must be positive")
    jobs = [(config, i, seed + i) for i in range(count)]
    if workers == 1:
        cases = list(map(_generate_case, jobs))
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as pool:
            cases = list(pool.map(_generate_case, jobs))
    return {"version": 2, "kind": "benchmark", "seed": seed, "physics": physics_signature(config),
            "target_distribution": "Settled poses, five 18-degree polar bands x four azimuth quadrants, "
                                   "including upright poses beyond the geometric training sector.",
            "cases": cases}


def suite_path(config, path=None):
    if path is not None:
        return Path(path)
    if config.get("workspace_split_id") or config.get("workspace_sha256"):
        return Path(config["robot_model_path"]).with_name("test_cases.json")
    if config.get("arm_profile"):
        raise ValueError("The nominal 500 cases use different physics. Use diagnostics or dia for this arm.")
    return LEGACY_CASES if config.get("legacy_checkpoint") else DEFAULT_CASES


def load_cases(path=None, config=None):
    suite = json.loads(suite_path(config or {}, path).read_text())
    if suite["version"] not in (1, 2, 3) or not suite["cases"]:
        raise ValueError("Unsupported or empty continuum test suite.")
    if config is not None and suite["physics"] != physics_signature(
            config, source_only="xml_sha256" in suite["physics"]):
        raise ValueError("Test suite physics differs from the checkpoint. Generate a separate matching suite.")
    if config and config.get("workspace_split_id"):
        if (suite.get("workspace_id") != config.get("workspace_id")
                or suite.get("workspace_split_id") != config["workspace_split_id"]):
            raise ValueError("Benchmark and checkpoint reference different workspace or split artifacts.")
    elif config and config.get("workspace_sha256") and suite.get("kind", "benchmark") in ("benchmark", "transfer"):
        if suite.get("workspace_sha256") != config["workspace_sha256"]:
            raise ValueError("Benchmark and checkpoint use different voxel splits.")
    ids = [row["case_id"] for row in suite["cases"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case IDs in test suite.")
    return suite


def cli():
    parser = argparse.ArgumentParser(description="Generate a fixed continuum evaluation set.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; existing suites are preserved.")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new filename to preserve the benchmark.")
    suite = generate_cases(get_config(), args.count, args.seed, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(suite, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {len(suite['cases'])} cases to {args.output}")


if __name__ == "__main__":
    cli()
