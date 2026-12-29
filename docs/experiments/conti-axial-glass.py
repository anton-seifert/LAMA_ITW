"""Isolated MuJoCo check of the one-module glass axial load series."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco

from robots.conti.model_generator import RobotParameters, generate_xml


G = 9.81
L0_M = 0.1007
ELEMENTS = 3
DT_S = 1e-4
HOLD_S = 0.5
K3_N_M3 = 12_190_000.0
LOADS = (
    {"mass_kg": 0.316, "observed_length_mm": 95.0},
    {"mass_kg": 0.402, "observed_length_mm": 90.0},
    {"mass_kg": 0.540, "observed_length_mm": 88.6},
    {"mass_kg": 0.690, "observed_length_mm": 89.0},
    {"mass_kg": 0.760, "observed_length_mm": 88.0},
)
PROFILES = {
    "old": {"k_n_m": 490.5, "knee_m": 0.010, "k3_n_m3": K3_N_M3},
}


def build(profile: dict):
    p = RobotParameters(
        lengths_m=[L0_M],
        masses_kg=[0.028],
        elements_per_segment=[ELEMENTS],
        bending_stiffness_nm_per_rad=[0.2143],
        bending_damping_nm_s_per_rad=[0.01],
        axial_stiffness_n_per_m=[profile["k_n_m"]],
        axial_damping_n_s_per_m=[5.0],
        max_compression_m=[0.050],
        routing_radii_m=[0.025, 0.025],
        timestep_s=DT_S,
        axial_stop_margin_m=0.0006,
        gravity_m_s2=[0.0, 0.0, 0.0],
        floor_z_m=-1.0,
    )
    model = mujoco.MjModel.from_xml_string(generate_xml(p))
    slides = []
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
        if name.endswith("_compression"):
            # Keep both limits well outside the tested compression range.
            model.jnt_range[joint_id] = [-0.050 / ELEMENTS, 0.050 / ELEMENTS]
            slides.append((int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id]), joint_id))
    tip_body = model.body("seg1_elem3_end").id
    tcp = model.site("tcp").id
    return model, mujoco.MjData(model), slides, tip_body, tcp


def force_for_compression(compression_m: float, k_n_m: float,
                          knee_m: float, k3_n_m3: float) -> float:
    return (k_n_m * compression_m
            + k3_n_m3 * max(0.0, compression_m - knee_m) ** 3)


def compression_for_force(force_n: float, k_n_m: float,
                          knee_m: float, k3_n_m3: float) -> float:
    low, high = 0.0, 0.1
    for _ in range(64):
        middle = (low + high) / 2.0
        if force_for_compression(middle, k_n_m, knee_m, k3_n_m3) < force_n:
            low = middle
        else:
            high = middle
    return high


def fit_candidate() -> dict:
    """Coarse RMSE search on measured lengths; no data exist past 12.7 mm."""
    best = None
    for k_n_m in range(360, 501, 10):
        for knee_mm in range(6, 11):
            knee_m = knee_mm / 1000.0
            for k3_n_m3 in (10e6, 20e6, 30e6, 40e6):
                errors = []
                for row in LOADS:
                    force = row["mass_kg"] * G
                    compression = compression_for_force(force, k_n_m, knee_m, k3_n_m3)
                    predicted_length = L0_M * 1000.0 - compression * 1000.0
                    errors.append(predicted_length - row["observed_length_mm"])
                rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
                candidate = (rmse, k_n_m, knee_m, k3_n_m3)
                if best is None or candidate < best:
                    best = candidate
    rmse, k_n_m, knee_m, k3_n_m3 = best
    return {"k_n_m": k_n_m, "knee_m": knee_m, "k3_n_m3": k3_n_m3,
            "grid_fit_rmse_length_mm": rmse,
            "grid": {"k_n_m": [360, 500, 10], "knee_mm": [6, 10, 1],
                     "k3_n_m3": [10e6, 20e6, 30e6, 40e6]}}


def run_profile(name: str, profile: dict) -> dict:
    model, data, slides, tip_body, tcp = build(profile)
    knee_per_element = profile["knee_m"] / ELEMENTS
    steps = round(HOLD_S / DT_S)
    warnings = []
    peak_compression_mm = 0.0
    stop_near_margin_seen = False

    def hold(force_n: float) -> float:
        nonlocal peak_compression_mm, stop_near_margin_seen
        for _ in range(steps):
            data.xfrc_applied[:] = 0.0
            data.xfrc_applied[tip_body, 2] = -force_n
            data.qfrc_applied[:] = 0.0
            for qpos, dof, _ in slides:
                excess = max(0.0, -float(data.qpos[qpos]) - knee_per_element)
                data.qfrc_applied[dof] = ELEMENTS**3 * profile["k3_n_m3"] * excess**3
            mujoco.mj_step(model, data)
            peak_compression_mm = max(
                peak_compression_mm,
                -sum(float(data.qpos[qpos]) for qpos, _, _ in slides) * 1000.0,
            )
            for qpos, _, joint_id in slides:
                lo, hi = model.jnt_range[joint_id]
                margin = float(model.jnt_margin[joint_id])
                if (data.qpos[qpos] <= lo + margin + 1e-10
                        or data.qpos[qpos] >= hi - margin - 1e-10):
                    stop_near_margin_seen = True
            if data.warning.number.any() and not warnings:
                warnings.append({"time_s": float(data.time), "counts": data.warning.number.tolist()})
            if not (all(math.isfinite(float(x)) for x in data.qpos)
                    and all(math.isfinite(float(x)) for x in data.qvel)):
                raise RuntimeError(f"nonfinite state under {force_n:.3f} N ({name})")
        mujoco.mj_forward(model, data)
        return float(data.site_xpos[tcp, 2] * 1000.0)

    zero_length = hold(0.0)
    zero_speed = max(abs(float(data.qvel[dof])) for _, dof, _ in slides)
    loading = []
    for row in LOADS:
        force = row["mass_kg"] * G
        length = hold(force)
        loading.append({
            **row,
            "force_n": force,
            "simulated_length_mm": length,
            "length_error_mm": length - row["observed_length_mm"],
            "max_slide_speed_m_s_at_end": max(
                abs(float(data.qvel[dof])) for _, dof, _ in slides),
        })

    unloading = []
    for row in reversed(LOADS):
        force = row["mass_kg"] * G
        unloading.append({"mass_kg": row["mass_kg"], "force_n": force,
                          "simulated_length_mm": hold(force),
                          "max_slide_speed_m_s_at_end": max(
                              abs(float(data.qvel[dof])) for _, dof, _ in slides)})
    unloaded_final = hold(0.0)
    unloaded_final_speed = max(abs(float(data.qvel[dof])) for _, dof, _ in slides)

    errors = [row["length_error_mm"] for row in loading]
    max_plateau_compression_mm = max(
        L0_M * 1000.0 - row["simulated_length_mm"] for row in loading)
    # Evaluate the 70 mm length estimate as model extrapolation only; no load
    # value was reported for that length.
    x_est_m = (L0_M * 1000.0 - 70.0) / 1000.0
    extrapolated_force = (profile["k_n_m"] * x_est_m
                          + profile["k3_n_m3"] * max(0.0, x_est_m - profile["knee_m"])**3)
    return {
        "profile": {**profile, "elements": ELEMENTS, "dt_s": DT_S, "hold_s": HOLD_S,
                    "joint_range_per_element_m": [-0.050 / ELEMENTS, 0.050 / ELEMENTS]},
        "zero_load_length_mm": zero_length,
        "zero_load_max_slide_speed_m_s_at_end": zero_speed,
        "max_plateau_end_compression_mm": max_plateau_compression_mm,
        "peak_compression_mm_all_steps": peak_compression_mm,
        "stop_near_margin_seen": stop_near_margin_seen,
        "loading": loading,
        "unloading_reverse_order": unloading,
        "unloaded_final_length_mm": unloaded_final,
        "unloaded_final_max_slide_speed_m_s": unloaded_final_speed,
        "rmse_length_mm": math.sqrt(sum(x * x for x in errors) / len(errors)),
        "max_abs_length_error_mm": max(abs(x) for x in errors),
        "extrapolation_at_estimated_70mm": {
            "compression_from_L0_mm": x_est_m * 1000.0,
            "estimated_force_n": extrapolated_force,
            "estimated_force_mass_equivalent_kg": extrapolated_force / G,
            "measured": False,
        },
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("/tmp/conti_axial_glass_results.json"))
    args = parser.parse_args()
    profiles = {**PROFILES, "candidate": fit_candidate()}
    result = {
        "source_values": {"unloaded_length_mm": 100.7, "load_points": list(LOADS),
                          "estimated_length_mm_without_load_value": 70.0},
        "profiles": {name: run_profile(name, profile) for name, profile in profiles.items()},
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"JSON: {args.output}")
    for name, values in result["profiles"].items():
        print(f"{name}: length RMSE = {values['rmse_length_mm']:.3f} mm; "
              f"unloaded return = {values['unloaded_final_length_mm']:.3f} mm; "
              f"formula-only 70 mm extrapolation = "
              f"{values['extrapolation_at_estimated_70mm']['estimated_force_n']:.1f} N (unmeasured)")


if __name__ == "__main__":
    main()
