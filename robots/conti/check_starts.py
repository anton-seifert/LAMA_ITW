"""Check static starts and saved endpoints under constant torque, without a policy."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from robots.conti.config_baseline import get_config
from robots.conti.env import ResetError, RobotWorldEnv
from robots.conti.test_set import load_cases, measure_start


def probes(suite=None):
    """Keep calibration inputs independent of validation and the held-out 500."""
    if suite is None:
        yield "unloaded", np.zeros(4), 0, None
        yield "symmetric", np.full(4, 4.905 * .01 / 4), 0, None
        yield "one_0.01", [.01, 0, 0, 0], 0, None
        yield "one_0.04", [.04, 0, 0, 0], 0, None
        for seed, count in ((128745, 1), (5509, 4)):
            for i, torque in enumerate(np.random.default_rng(seed).uniform(0, .075, (count, 4))):
                yield f"random_{seed}_{i}", torque, seed, None
        return

    for case in suite["cases"]:
        yield f"{case['case_id']}_start", case["start_torque"], case["seed"], case.get("start_tcp_m")
        if case.get("target_generation_torque") is not None:
            yield (f"{case['case_id']}_target", case["target_generation_torque"], case["seed"],
                   case["target_pos"])


def check(env, suite=None, stream=None):
    writer = csv.writer(stream if stream is not None else sys.stdout, lineterminator="\n")
    writer.writerow(["case", "status", "settling_s", "drift_mm", "x_mm", "y_mm", "z_mm",
                     "max_module_deg", "reference_error_mm"])
    failures = 0
    for name, torque, seed, reference in probes(suite):
        try:
            xyz, drift, angle = measure_start(env, torque, seed)
        except ResetError as error:
            writer.writerow([name, str(error)] + [""] * 7)
            failures += 1
            continue
        error = None if reference is None else float(np.linalg.norm(xyz - reference))
        status = "ok"
        if drift > .001:
            status = "drift exceeds 1 mm"
        elif error is not None and (not np.isfinite(error) or error > .001):
            status = "reference mismatch exceeds 1 mm"
        failures += int(status != "ok")
        writer.writerow([name, status, env.info["settling_time_s"], drift * 1000, *(xyz * 1000), angle,
                         "" if error is None else error * 1000])
    return failures


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, help="Override the versioned baseline's XML.")
    parser.add_argument("--cases", type=Path, help="Recheck matching saved poses instead of independent probes.")
    args = parser.parse_args()
    config = get_config()
    if args.xml is not None:
        config["robot_model_path"] = str(args.xml.resolve())
    try:
        suite = load_cases(args.cases, config) if args.cases else None
        with RobotWorldEnv(config) as env:
            failures = check(env, suite)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    if failures:
        sys.exit(f"{failures} static check(s) failed. See the status column.")


if __name__ == "__main__":
    cli()
