"""Evaluate saved policies on fixed Conti cases without updating normalization."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

if __name__ == "__main__":
    from shared.viewer import prefer_x11
    prefer_x11()

import numpy as np

from robots.conti.settings import get_config
from robots.conti.env import TRAIN_MIN_DISTANCE_M, ResetError, target_in_training_sector
from robots.conti.runtime import episode, load_checkpoint_config, open_policy
from robots.conti.test_set import load_cases, suite_path
from shared.models import model_paths, result_directory


def wilson_interval(successes, count):
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    centre = (p + z * z / (2 * count)) / denominator
    margin = z * np.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [float(centre - margin), float(centre + margin)]


def select_cases(suite, case_id=None, limit=None):
    if case_id is not None and limit is not None:
        raise ValueError("Choose either a case ID or a limit.")
    cases = suite["cases"]
    if case_id is not None:
        for case in cases:
            if case["case_id"] == case_id:
                return [case]
        raise ValueError(f"No case with ID {case_id} in this suite.")
    if limit is not None and not 1 <= limit <= len(cases):
        raise ValueError("limit must be between 1 and the number of saved cases")
    return cases[:limit]


def evaluate_case(model, env, case, config, playback=None):
    """Report a reset failure against its original ID, never a replacement start."""
    row = {"case_id": case["case_id"], "seed": case["seed"], "name": case.get("name", ""),
           "negative_test": case.get("negative_test", False), "reset_failure": "",
           "success": False, "floor_collision": False, "steps": 0}
    if "start_tcp_m" in case:
        distance = float(np.linalg.norm(np.asarray(case["start_tcp_m"]) - case["target_pos"]))
        row["initial_distance_m"] = distance
        if "voxel" in case:
            row["sampling_group"] = "held_out_voxel"
            row["voxel"] = case["voxel"]
        elif "training_targets_m" in config:
            row["sampling_group"] = ("training_goal" if list(case["target_pos"]) in config["training_targets_m"]
                                     else "separate_goal")
        elif not target_in_training_sector(case["target_pos"]):
            row["sampling_group"] = "outside_sector"
        elif distance <= TRAIN_MIN_DISTANCE_M:
            row["sampling_group"] = "short_start_distance"
        else:
            row["sampling_group"] = "training_geometry"
    total = distance_sum = squared_distance = effort = action_change = 0.
    hold = longest = 0
    peak = -1.
    first_entry = None
    limit = config.get("max_control_torque_nm", config.get("max_motor_torque_nm"))
    saturated = 0
    peak_angles = None
    peak_compression = None
    target_radius = np.linalg.norm(case["target_pos"])
    try:
        for reward, info in episode(model, env, case, include_reset=True):
            step = info["steps_passed"]
            if playback is not None:
                playback.show(step)
            if step == 0:
                # Attribute any pre-existing excess bend to settling, before the first action.
                if config.get("arm_profile"):
                    row["reset_max_bend_deg"] = float(max(info["module_angles_deg"]))
                continue
            distance = float(info["distance"])
            total += reward
            distance_sum += distance
            squared_distance += distance * distance
            effort += float(np.sum(np.square(info["motor_torque_nm"])))
            # Count a step once, even if several motors hit the upper command limit.
            saturated += int(np.any(info["motor_torque_nm"] >= limit * (1 - 1e-7)))
            angles = info["module_angles_deg"]
            peak_angles = angles.copy() if peak_angles is None else np.maximum(peak_angles, angles)
            if "module_compression_m" in info:
                compression = info["module_compression_m"]
                peak_compression = (compression.copy() if peak_compression is None
                                    else np.maximum(peak_compression, compression))
            if step == 1 and "start_tcp_m" in case:
                row["first_step_drift_m"] = float(np.linalg.norm(info["tcp"] - case["start_tcp_m"]))
            action_change += float(info["energy"])
            delta = float(np.max(np.abs(info["delta_torque_nm"])))
            if delta > peak:
                peak, peak_step = delta, step
            row["floor_collision"] |= bool(info["floor_crash"])
            hold = hold + 1 if info["reached_target"] else 0
            longest = max(longest, hold)
            if hold and first_entry is None:
                first_entry = step
    except ResetError as error:
        row["reset_failure"] = str(error)
        return row

    row.update({
        "success": bool(info["is_success"]) and not row["floor_collision"],
        "return": total, "steps": step, "settling_time_s": info["settling_time_s"],
        "final_distance_m": distance, "mean_distance_m": distance_sum / step,
        "target_radius_m": float(target_radius),
        "final_radial_error_m": float(np.linalg.norm(info["tcp"]) - target_radius),
        "upper_saturation_fraction": saturated / step,
        "rms_distance_m": float(np.sqrt(squared_distance / step)),
        "first_entry_step": first_entry, "longest_hold_steps": longest,
        "mean_squared_motor_torque_nm2": effort / step, "sum_squared_action_changes": action_change,
        "peak_abs_delta_torque_nm": peak, "peak_step": peak_step,
        "timeout": bool(info["TimeLimit.truncated"]) and step >= config["max_steps"],
        "stalled": bool(info["truncated_distance"]),
    })
    if "reset_max_bend_deg" in row:
        threshold = config.get("bending_limit_deg", 45.)
        row["over_limit_at_reset"] = row["reset_max_bend_deg"] > threshold
        row["crossed_limit_from_within"] = not row["over_limit_at_reset"] and float(max(peak_angles)) > threshold
    for module, angle in enumerate(peak_angles, start=1):
        row[f"peak_module_{module}_deg"] = float(angle)
        if peak_compression is not None:
            row[f"peak_module_{module}_compression_mm"] = float(peak_compression[module - 1] * 1000)
    return row


def passed(row):
    if row["negative_test"]:
        return not (row["success"] or row["floor_collision"] or row["reset_failure"])
    return row["success"]


def bending_counts(rows):
    """Keep above-limit resets separate from episodes first crossing the limit during control."""
    measured = [r for r in rows if "over_limit_at_reset" in r]
    if not measured:
        return {}
    return {"measured_episodes": len(measured),
            "over_limit_at_reset": sum(r["over_limit_at_reset"] for r in measured),
            "crossed_limit_from_within": sum(r["crossed_limit_from_within"] for r in measured)}


def summarize(rows, suite, cases_path, model_path):
    positives = [r for r in rows if not r["negative_test"]]
    negative = [r for r in rows if r["negative_test"]]
    count = len(positives)
    successes = sum(r["success"] for r in positives)
    digest = hashlib.sha256(Path(cases_path).read_bytes()).hexdigest()
    summary = {
        "cases": count, "successes": successes, "success_rate": successes / count if count else None,
        "success_rate_wilson_95": wilson_interval(successes, count) if count else None,
        "collision_rate": sum(r["floor_collision"] for r in positives) / count if count else None,
        "reset_failures": sum(bool(r["reset_failure"]) for r in rows),
        "negative_tests": len(negative), "negative_passed": sum(passed(r) for r in negative),
        "model": str(model_path), "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "suite_sha256": digest, "suite_version": suite["version"], "suite_seed": suite["seed"],
        "benchmark_complete": (count == len(rows) == len(suite["cases"]) == 500
                               and suite.get("kind", "benchmark") == "benchmark"),
    }
    # Keep failed starts in the success denominator, but never invent trajectory data.
    for group in sorted({r["sampling_group"] for r in positives if "sampling_group" in r}):
        subset = [r for r in positives if r.get("sampling_group") == group]
        summary.setdefault("sampling_groups", {})[group] = {
            "cases": len(subset), "success_rate": sum(r["success"] for r in subset) / len(subset),
        }
    completed = [row for row in positives if not row["reset_failure"]]
    if counts := bending_counts(completed):
        summary["bending"] = counts
    for metric in ("return", "steps", "final_distance_m", "mean_distance_m", "rms_distance_m",
                   "longest_hold_steps", "mean_squared_motor_torque_nm2", "sum_squared_action_changes",
                   "peak_abs_delta_torque_nm", "settling_time_s"):
        summary[f"average_{metric}"] = float(np.mean([r[metric] for r in completed])) if completed else None
    return summary


def test(general_config=None, timestamp=None, trained_model_path=None,
         cases_path=None, limit=None, case_id=None, *, viewer_speed=None):
    """Save selected cases, episode CSV, summary and failures in a fresh report."""
    lookup = general_config
    if lookup is None:
        lookup = {} if trained_model_path is not None else get_config()
    model_path, _ = model_paths(lookup, timestamp, trained_model_path)
    config = load_checkpoint_config(model_path)
    cases_path = suite_path(config, cases_path)
    suite = load_cases(cases_path, config)
    cases = select_cases(suite, case_id, limit)
    rows = []
    with open_policy(model_path, config) as (model, env):
        for index, case in enumerate(cases, 1):
            if viewer_speed is None:
                rows.append(evaluate_case(model, env, case, config))
            else:
                from robots.conti.replay import ViewerClosed, ViewerPlayback
                label = f"{index}/{len(cases)}  ID {case['case_id']}  {case.get('name', '')}".strip()
                print(label, flush=True)
                playback = ViewerPlayback(env.venv.envs[0].unwrapped, viewer_speed, label)
                try:
                    rows.append(evaluate_case(model, env, case, config, playback))
                except ViewerClosed:
                    print(f"Viewer closed after {len(rows)}/{len(cases)} cases. No complete score.")
                    if not rows:
                        return None
                    cases = cases[:len(rows)]
                    break
            if len(rows) % 50 == 0 or len(rows) == len(cases):
                print(f"Evaluated {len(rows)}/{len(cases)} cases", flush=True)

    summary = summarize(rows, suite, cases_path, model_path)
    report = result_directory(model_path, "test")
    summary["report_dir"] = str(report)
    with (report / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    failures = [case for case, row in zip(cases, rows, strict=True) if not passed(row)]
    for name, value in (("summary.json", summary), ("cases.json", {**suite, "cases": cases}),
                        ("failures.json", {**suite, "cases": failures})):
        (report / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    if summary["cases"]:
        print(f"Success: {summary['successes']}/{summary['cases']} ({summary['success_rate']:.1%})")
    if summary["negative_tests"]:
        print(f"Negative checks passed: {summary['negative_passed']}/{summary['negative_tests']}")
    print(f"Reset failures: {summary['reset_failures']} · reports: {report}")
    return summary


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Policy ZIP with adjacent normalization, config.pkl and robot.xml.")
    source.add_argument("--timestamp", help="Run under logs/conti/.")
    parser.add_argument("--algo", choices=("PPO", "SAC"), default="PPO", help="Legacy lookup only.")
    parser.add_argument("--cases", type=Path, help="Override the matching default suite.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, help="Evaluate only the first N cases.")
    selection.add_argument("--case-id", type=int, help="Evaluate exactly one case ID and save its report.")
    selection.add_argument("--replay-case", type=int, help="Render exactly one saved case instead.")
    parser.add_argument("--mode", choices=("human", "video", "timeline"), default="human",
                        help="Replay in the viewer or save an MP4 or interactive HTML timeline.")
    parser.add_argument("--speed", type=float, default=1., help="Replay speed, e.g. 0.25 for quarter speed.")
    args = parser.parse_args()
    if (args.speed != 1. or args.mode != "human") and args.replay_case is None:
        parser.error("--speed and --mode require --replay-case")
    config = {} if args.model is not None else get_config()
    config["algo"] = args.algo
    try:
        if args.replay_case is not None:
            from robots.conti.replay import replay
            model_path, _ = model_paths(config, args.timestamp, args.model)
            saved = load_checkpoint_config(model_path)
            case = select_cases(load_cases(args.cases, saved), args.replay_case)[0]
            replay(model_path, case=case, mode=args.mode, speed=args.speed)
        else:
            test(config, args.timestamp, args.model, args.cases, args.limit, args.case_id)
    except (ValueError, FileNotFoundError, ResetError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    cli()
