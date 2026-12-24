"""Evaluate a saved policy on fixed cases without updating normalization."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cloudpickle
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from robots.conti.config import get_config
from robots.conti.env import RobotWorldEnv
from robots.conti.test_set import DEFAULT_CASES, load_cases
from shared.models import model_paths, output_path


def load_checkpoint_config(model_path):
    """Load this project's trusted checkpoint settings and adjacent XML snapshot."""
    with Path(model_path).with_name("config.pkl").open("rb") as stream:
        config = cloudpickle.load(stream)
    snapshot = Path(model_path).with_name("robot.xml")
    if "snapshot_sha256" in config:
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != config["snapshot_sha256"]:
            raise ValueError(f"Checkpoint XML checksum mismatch: {snapshot}")
    else:
        config["legacy_checkpoint"] = True
    config["robot_model_path"] = str(snapshot)
    return config


def wilson_interval(successes, count):
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    centre = (p + z * z / (2 * count)) / denominator
    margin = z * np.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [float(centre - margin), float(centre + margin)]


def test(general_config=None, timestamp=None, trained_model_path=None,
         cases_path=DEFAULT_CASES, limit=None):
    """Return summary metrics and save cases, episode CSV, summary and failures."""
    lookup = get_config() if general_config is None else general_config
    model_path, stats_path = model_paths(lookup, timestamp, trained_model_path)
    for path in (model_path, stats_path, model_path.with_name("config.pkl"), model_path.with_name("robot.xml")):
        if not path.is_file():
            raise FileNotFoundError(f"Required checkpoint artifact missing: {path}")
    config = load_checkpoint_config(model_path)
    suite = load_cases(cases_path, config)
    if limit is not None and not 1 <= limit <= len(suite["cases"]):
        raise ValueError("limit must be between 1 and the number of saved cases")
    cases = suite["cases"] if limit is None else suite["cases"][:limit]
    label = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    report_dir = output_path(config, "evaluations") / f"test-{label}"
    report_dir.mkdir(parents=True, exist_ok=False)
    env = DummyVecEnv([lambda: RobotWorldEnv(config)])
    rows = []
    try:
        env = VecNormalize.load(str(stats_path), env)
        env.training = False
        env.norm_reward = False
        model = {"PPO": PPO, "SAC": SAC}[config["algo"]].load(model_path, env=env, device="cpu")
        for case in cases:
            env.env_method("set_reset_options", case)
            env.seed(case["seed"])
            obs = env.reset()
            total_reward = distance_sum = squared_distance = effort = action_change = 0.0
            collision = False
            hold_steps = longest_hold = 0
            first_entry = None
            for step in range(1, config["max_steps"] + 1):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, infos = env.step(action)
                info = infos[0]
                step_obs = info["terminal_observation"] if done[0] else obs
                if not np.isfinite(reward).all() or not all(np.isfinite(v).all() for v in step_obs.values()):
                    raise FloatingPointError(f"Non-finite rollout in case {case['case_id']}")
                distance = float(info["distance"])
                total_reward += float(reward[0])
                distance_sum += distance
                squared_distance += distance * distance
                effort += float(np.sum(np.square(np.clip(action[0], 0, 1) * config["max_motor_torque_nm"])))
                action_change += float(info["energy"])
                collision |= bool(info["floor_crash"])
                hold_steps = hold_steps + 1 if info["reached_target"] else 0
                longest_hold = max(longest_hold, hold_steps)
                if info["reached_target"] and first_entry is None:
                    first_entry = step
                if done[0]:
                    break
            else:
                raise RuntimeError("Environment failed to finish within its configured time limit.")
            rows.append({"case_id": case["case_id"], "seed": case["seed"],
                         "success": bool(info["stayed_in_target"]) and not collision,
                         "floor_collision": collision, "return": total_reward, "steps": step,
                         "final_distance_m": distance, "mean_distance_m": distance_sum / step,
                         "rms_distance_m": float(np.sqrt(squared_distance / step)),
                         "first_entry_step": first_entry, "longest_hold_steps": longest_hold,
                         "mean_squared_motor_torque_nm2": effort / step,
                         "sum_squared_action_changes": action_change,
                         "timeout": bool(info.get("TimeLimit.truncated")) and step >= config["max_steps"],
                         "stalled": bool(info["truncated_distance"])})
            if len(rows) % 50 == 0 or len(rows) == len(cases):
                print(f"Evaluated {len(rows)}/{len(cases)} cases")
    finally:
        env.close()
    count = len(rows)
    successes = sum(row["success"] for row in rows)
    summary = {"cases": count, "successes": successes, "success_rate": successes / count,
               "success_rate_wilson_95": wilson_interval(successes, count),
               "collision_rate": sum(row["floor_collision"] for row in rows) / count,
               "model": str(model_path), "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
               "suite_sha256": hashlib.sha256(Path(cases_path).read_bytes()).hexdigest(),
               "suite_seed": suite["seed"], "report_dir": str(report_dir)}
    for metric in ("return", "steps", "final_distance_m", "mean_distance_m", "rms_distance_m",
                   "longest_hold_steps", "mean_squared_motor_torque_nm2", "sum_squared_action_changes"):
        summary[f"average_{metric}"] = float(np.mean([row[metric] for row in rows]))
    with (report_dir / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, value in (("summary.json", summary), ("cases.json", {**suite, "cases": cases}),
                        ("failures.json", {**suite, "cases": [case for case, row in zip(cases, rows) if not row["success"]]})):
        (report_dir / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(f"Success: {successes}/{count} ({successes / count:.1%}); reports: {report_dir}")
    return summary


def cli():
    parser = argparse.ArgumentParser(description="Evaluate a continuum checkpoint on 500 fixed cases.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Policy ZIP with adjacent normalization, config.pkl and robot.xml.")
    source.add_argument("--timestamp", help="Run under robots/conti/models/<ALGO>/.")
    parser.add_argument("--algo", choices=("PPO", "SAC"), default="PPO")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N cases for a smoke check.")
    parser.add_argument("--replay-case", type=int, help="Render a saved case ID instead of evaluating the suite.")
    args = parser.parse_args()
    config = get_config()
    config["algo"] = args.algo
    if args.replay_case is not None:
        from shared.render import render
        model_path, _ = model_paths(config, args.timestamp, args.model)
        config = load_checkpoint_config(model_path)
        suite = load_cases(args.cases, config)
        case = next((case for case in suite["cases"] if case["case_id"] == args.replay_case), None)
        if case is None:
            parser.error(f"No case with ID {args.replay_case} in {args.cases}")
        render(config=config, trained_model_path=model_path, start_config=case, render_mode="human")
        return
    test(config, args.timestamp, args.model, args.cases, args.limit)


if __name__ == "__main__":
    cli()
