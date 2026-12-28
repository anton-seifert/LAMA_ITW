"""Compare the fixed linear and degressive bend laws against K_rotation data.

Run from the repository root with the project environment active:
    python docs/experiments/conti-biegekurve.py

The detailed result is written to /tmp/conti_biegekurve_results.json.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from robots.conti.mechanics_probe import G, PULLEY_RADIUS_M, run_load


# Values transcribed from Continum-Robot-Info/Documentation/Calculating k_rot/
# cals_for_k_rot.xlsx, K_rotation sheet. The sheet reports the bend of one
# physical module; the two-module probe is compared using twice that angle.
MEASUREMENTS = (
    {"mass_kg": 0.028, "segment_angle_deg": 4.0},
    {"mass_kg": 0.100, "segment_angle_deg": 9.0},
    {"mass_kg": 0.200, "segment_angle_deg": 17.5},
    {"mass_kg": 0.300, "segment_angle_deg": 23.5},
    {"mass_kg": 0.400, "segment_angle_deg": 31.5},
    {"mass_kg": 0.500, "segment_angle_deg": 36.5},
    {"mass_kg": 0.560, "segment_angle_deg": 45.0},
)


def summarize(cases: list[dict]) -> dict:
    errors = [case["tip_angle_deg"] - case["target_total_angle_deg"] for case in cases]
    return {
        "n": len(errors),
        "rmse_deg": math.sqrt(sum(error * error for error in errors) / len(errors)),
        "mae_deg": sum(abs(error) for error in errors) / len(errors),
        "residuals_deg": errors,
    }


def run() -> dict:
    laws = {}
    for bending in ("linear", "soft"):
        cases = []
        for measurement in MEASUREMENTS:
            mass = measurement["mass_kg"]
            motor_torque = mass * G * PULLEY_RADIUS_M
            probe = run_load(
                2,
                motor_torque,
                bending=bending,
                damping=0.009,
                axial="progressive_no_stop",
                duration_s=3.0,
            )
            cases.append({
                **measurement,
                "target_total_angle_deg": 2.0 * measurement["segment_angle_deg"],
                "motor_torque_nm": motor_torque,
                **probe,
            })
        laws[bending] = {
            "all_seven": summarize(cases),
            "excluding_560g": summarize(cases[:-1]),
            "cases": cases,
        }

    return {
        "engine": "MuJoCo via robots.conti.mechanics_probe.run_load",
        "comparison": {
            "modules": 2,
            "duration_s_per_case": 3.0,
            "damping_nm_s_rad": 0.009,
            "axial_law": "progressive_no_stop",
            "motor_torque_mapping": "mass_kg * 9.81 m/s^2 * 0.010 m",
            "target_mapping": "twice the measured single-segment K_rotation angle",
            "bending_parameters_refit": False,
        },
        "measurements": list(MEASUREMENTS),
        "laws": laws,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/conti_biegekurve_results.json"),
        help="JSON output path (default: /tmp/conti_biegekurve_results.json)",
    )
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"JSON: {args.output}")
    for law, values in result["laws"].items():
        print(
            f"{law}: RMSE all 7 = {values['all_seven']['rmse_deg']:.3f} deg; "
            f"without 560 g = {values['excluding_560g']['rmse_deg']:.3f} deg"
        )


if __name__ == "__main__":
    main()
