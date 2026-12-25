"""Named Conti diagnostics, independent of validation and the final benchmark."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from robots.conti.settings import get_config
from robots.conti.env import RobotWorldEnv
from robots.conti.test_set import physics_signature, settled_pose

SEED = 20261013


def generate_diagnostics(config):
    """Measure each distinct fixed-torque pose once. No policy or path is tested."""
    env = RobotWorldEnv(config)
    try:
        cases = _measure_cases(env, config)
    finally:
        env.close()
    return {"version": 2, "kind": "diagnostic", "seed": SEED,
            "physics": physics_signature(config), "cases": cases}


def _measure_cases(env, config):
    model = env.model
    if (model.nu != 4 or np.count_nonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_BALL) != 6
            or model.njnt not in (6, 12)):
        raise ValueError("Diagnostics calibrated only for the nominal and spring six-ball models.")
    limit = config["max_control_torque_nm"]
    radius = config["goal_distance"]

    @lru_cache(maxsize=None)
    def pose(torque):
        if max(torque) > limit:
            raise ValueError("Diagnostic torque exceeds configured control limit.")
        return settled_pose(env, torque, SEED)

    # Actuator order is +X, +Y, -X, -Y. Torques are in Nm at the pulley.
    def pull(t):
        return (t, 0., 0., 0.)

    straight = pull(0.)
    x, y, nx, ny = [tuple(np.roll(pull(.02), i).tolist()) for i in range(4)]
    diagonal = (.014, .014, 0., 0.)
    near = pull(.003)

    # Use measured TCP distances: the spring model compresses under tension.
    candidates = [pull(t) for t in (.025, .0255, .026, .027)]
    distances = {t: np.linalg.norm(pose(t) - pose(x)) for t in candidates}

    def boundary(sign):
        for torque, distance in distances.items():
            if .001 <= sign * (distance - radius) <= .005:
                return torque
        raise ValueError("No settled diagnostic pose 1–5 mm from the goal boundary.")

    # Match the full 3D ray by adjusting the opposed motor under preload.
    # Each pair was fitted separately to the two reference XMLs, then remeasured.
    if model.njnt == 12:
        polar_deg, rear, front = 15., .0908984433562, .016722051327
    else:
        polar_deg, rear, front = 75., .0474722681953, .0995793421974
    inner, outer = (.1, .1, rear, .1), pull(front)
    points = np.stack([pose(inner), pose(outer)])
    radii = np.linalg.norm(points, axis=1)
    direction = np.array([np.sin(np.deg2rad(polar_deg)), 0., np.cos(np.deg2rad(polar_deg))])
    if (radii[1] - radii[0] < .005 or
            np.any(np.linalg.norm(points / radii[:, None] - direction, axis=1) > 1e-5)):
        raise ValueError("Recalibrate diagnostic cases 17/18. The two radii must lie on the same ray.")

    pairs = [
        ("positive_x", straight, x),
        ("negative_x", straight, nx),
        ("positive_y", straight, y),
        ("negative_y", straight, ny),
        ("positive_diagonal", straight, diagonal),
        ("negative_diagonal", straight, (0., 0., .014, .014)),
        ("reverse_from_positive_x", x, nx),
        ("reverse_from_negative_x", nx, x),
        ("vertical_from_x", x, straight),
        ("vertical_from_y", y, straight),
        ("near_vertical_positive_x", y, near),
        ("near_vertical_negative_x", y, (0., 0., .003, 0.)),
        ("hold_center", x, x),
        ("hold_just_inside", x, boundary(-1)),
        ("low_preload", (.005,) * 4, x),
        ("high_preload", (.05,) * 4, x),
        ("inner_radius_positive_x", straight, inner),
        ("outer_radius_positive_x", straight, outer),
        ("correct_just_outside", x, boundary(1)),
        ("unreachable_above_base", straight, None),
    ]
    cases = []
    for case_id, (name, start, goal) in enumerate(pairs, 1):
        if max(start) > limit * config["reset_torque_fraction"]:
            raise ValueError(f"{name} exceeds configured reset range.")
        initial = pose(start)
        # Both supported chains have six 100 mm links; slides only shorten them.
        target = pose(goal) if goal is not None else np.array([0., 0., .6 + 3 * radius])
        cases.append({
            "case_id": case_id, "name": name, "seed": SEED,
            "start_torque": list(start), "start_tcp_m": initial.tolist(),
            "target_generation_torque": None if goal is None else list(goal),
            "target_pos": target.tolist(), "negative_test": goal is None,
            "initial_distance_m": float(np.linalg.norm(target - initial)),
        })
    return cases


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New diagnostic JSON path")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    payload = json.dumps(generate_diagnostics(get_config()), indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


if __name__ == "__main__":
    cli()
