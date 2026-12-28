"""Reproducible, policy-free mechanics screen for the Conti beam.

This probe builds temporary MuJoCo models from model_generator. It does not
write or alter the training configuration or generated baseline XML.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from robots.conti.model_generator import RobotParameters, generate_xml

G = 9.81
ELEMENTS = 3
MODULE_LENGTH_M = 0.1
MODULE_MASS_KG = 0.028
ROUTING_RADIUS_M = 0.025
PULLEY_RADIUS_M = 0.010
DT_S = 1e-4
LINEAR_K_NM_RAD = 0.21432266803261119
SOFT_K0_NM_RAD = 0.47
SOFT_KINF_NM_RAD = 0.16615776058793874
K45_SECANT_NM_RAD = LINEAR_K_NM_RAD
SOFT_KNEE_RAD = math.radians(45)
AXIAL_K_N_M = 490.5
AXIAL_K3_N_M3 = 12_190_000.0
AXIAL_KNEE_M = 0.010


def softening_theta0(k0=SOFT_K0_NM_RAD, kinf=SOFT_KINF_NM_RAD,
                     target_secant=K45_SECANT_NM_RAD):
    """Set M(45 deg)/45 deg to target while keeping M'(0)=k0."""
    if not kinf < target_secant < k0:
        raise ValueError("softening stiffnesses must satisfy kinf < secant < k0")
    low, high = 1e-6, SOFT_KNEE_RAD
    theta = SOFT_KNEE_RAD
    for _ in range(80):
        theta = 0.5 * (low + high)
        secant = kinf + (k0 - kinf) * theta * math.tanh(SOFT_KNEE_RAD / theta) / SOFT_KNEE_RAD
        if secant < target_secant:
            low = theta
        else:
            high = theta
    return theta


SOFT_THETA0_RAD = softening_theta0()


def build_model(modules, dt=DT_S, bending="soft", damping=0.009,
                axial="linear_stop", max_compression_m=0.020):
    """Compile an isolated generator model and return its named coordinates."""
    if bending == "soft":
        base_k = SOFT_KINF_NM_RAD
        soft = (SOFT_K0_NM_RAD - SOFT_KINF_NM_RAD, SOFT_THETA0_RAD)
    elif bending == "linear":
        base_k = LINEAR_K_NM_RAD
        soft = None
    else:
        raise ValueError(f"unknown bending law: {bending}")

    parameters = RobotParameters(
        lengths_m=[MODULE_LENGTH_M] * modules,
        masses_kg=[MODULE_MASS_KG] * modules,
        elements_per_segment=[ELEMENTS] * modules,
        bending_stiffness_nm_per_rad=[base_k] * modules,
        bending_damping_nm_s_per_rad=[damping] * modules,
        axial_stiffness_n_per_m=[AXIAL_K_N_M] * modules,
        axial_damping_n_s_per_m=[5.0] * modules,
        max_compression_m=[max_compression_m] * modules,
        routing_radii_m=[ROUTING_RADIUS_M] * (modules + 1),
        pulley_radius_m=PULLEY_RADIUS_M,
        max_motor_torque_nm=4.6,
        timestep_s=dt,
        axial_stop_margin_m=0.0006,
        gravity_m_s2=[0.0, 0.0, -G],
        floor_z_m=-0.8,
    )
    model = mujoco.MjModel.from_xml_string(generate_xml(parameters, operating_limit_nm=0.2))
    model.opt.timestep = dt
    data = mujoco.MjData(model)
    slides, bends = [], []
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
        qpos = int(model.jnt_qposadr[joint_id])
        dof = int(model.jnt_dofadr[joint_id])
        if name.endswith("_compression"):
            module = int(name.split("_")[0][3:])
            slides.append((qpos, dof, joint_id, module, name))
            if axial == "progressive_no_stop":
                # Preserve the non-extension bound at q=0; remove only the
                # lower compression stop for this diagnostic comparison.
                model.jnt_range[joint_id, 0] = -0.5
            elif axial not in ("linear_stop", "progressive_stop"):
                raise ValueError(f"unknown axial law: {axial}")
        elif "_bend_" in name:
            module = int(name.split("_")[0][3:])
            bends.append((qpos, dof, joint_id, module, name))
    sites = [model.site(f"boundary_{i}_center").id for i in range(modules + 1)]
    return model, data, slides, bends, sites, soft


def add_custom_forces(data, slides, bends, soft, progressive_axial):
    """Add only nonlinear terms; the XML keeps its linear springs/damping."""
    data.qfrc_applied[:] = 0.0
    if progressive_axial:
        for qpos, dof, _, _, _ in slides:
            # q is absolute shortening from the nominal uncompressed length.
            over_knee = max(0.0, -float(data.qpos[qpos]) - AXIAL_KNEE_M / ELEMENTS)
            data.qfrc_applied[dof] += ELEMENTS**3 * AXIAL_K3_N_M3 * over_knee**3
    if soft:
        delta_k, theta0 = soft
        for qpos, dof, _, _, _ in bends:
            data.qfrc_applied[dof] -= delta_k * theta0 * math.tanh(
                ELEMENTS * float(data.qpos[qpos]) / theta0)


def angles_and_tcp(model, data, sites, modules):
    axes = [data.site_xmat[site].reshape(3, 3)[:, 2] for site in sites]
    module_angles = [math.degrees(math.acos(float(np.clip(
        np.dot(axes[i], axes[i + 1]), -1.0, 1.0)))) for i in range(modules)]
    tip_angle = math.degrees(math.acos(float(np.clip(
        np.dot(axes[0], axes[-1]), -1.0, 1.0))))
    return module_angles, tip_angle, data.site_xpos[sites[-1]].copy()


def run_load(modules, torque_nm, *, common_pull=False, bending="soft", damping=0.009,
             axial="linear_stop", duration_s=1.0, dt=DT_S, max_compression_m=0.020):
    model, data, slides, bends, sites, soft = build_model(
        modules, dt=dt, bending=bending, damping=damping, axial=axial,
        max_compression_m=max_compression_m)
    data.ctrl[:] = ([torque_nm] * 4 if common_pull else [torque_nm, 0.0, 0.0, 0.0])
    progressive = axial in ("progressive_stop", "progressive_no_stop")
    steps = round(duration_s / dt)
    max_shortening = np.zeros(modules)
    final_shortening = np.zeros(modules)
    active_steps = 0
    warnings = []
    for _ in range(steps):
        add_custom_forces(data, slides, bends, soft, progressive)
        mujoco.mj_step(model, data)
        if data.warning.number.any() and not warnings:
            warnings.append({"time_s": float(data.time), "counts": data.warning.number.tolist()})
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            warnings.append({"time_s": float(data.time), "kind": "nonfinite"})
            break
        shortening = np.zeros(modules)
        active = False
        for qpos, _, joint_id, module, _ in slides:
            shortening[module - 1] += -float(data.qpos[qpos])
            if model.jnt_limited[joint_id] and data.qpos[qpos] <= (
                    model.jnt_range[joint_id, 0] + model.jnt_margin[joint_id] + 1e-10):
                active = True
        max_shortening = np.maximum(max_shortening, shortening)
        final_shortening = shortening
        active_steps += int(active)
    mujoco.mj_forward(model, data)
    module_angles, tip_angle, tcp = angles_and_tcp(model, data, sites, modules)
    return {
        "modules": modules,
        "dt_s": dt,
        "duration_s": float(data.time),
        "bending_law": bending,
        "bending_k0_nm_rad": SOFT_K0_NM_RAD if bending == "soft" else LINEAR_K_NM_RAD,
        "bending_kinf_nm_rad": SOFT_KINF_NM_RAD if bending == "soft" else LINEAR_K_NM_RAD,
        "bending_damping_nm_s_rad": damping,
        "axial_law": axial,
        "torque_each_motor_nm": torque_nm,
        "common_pull": common_pull,
        "cable_force_each_n": torque_nm / PULLEY_RADIUS_M,
        "module_shortening_final_mm": (final_shortening * 1000).tolist(),
        "module_shortening_peak_mm": (max_shortening * 1000).tolist(),
        "stop_active_fraction": active_steps / max(1, steps),
        "module_angles_deg": module_angles,
        "tip_angle_deg": tip_angle,
        "tcp_xyz_mm": (tcp * 1000).tolist(),
        "reward_exceeded": [bool(angle > 45.0) for angle in module_angles],
        "estimated_70mm_length_crossed": [bool(value > 30.0) for value in (final_shortening * 1000)],
        "warnings": warnings,
    }


def run_free(modules, perturb_deg, duration_s, *, dt=DT_S, bending="soft",
             damping=0.009, axial="linear_stop", max_compression_m=0.020):
    model, data, slides, bends, sites, soft = build_model(
        modules, dt=dt, bending=bending, damping=damping, axial=axial,
        max_compression_m=max_compression_m)
    bend_y = [entry for entry in bends if entry[4].endswith("_bend_y")]
    # Apply one total bend uniformly across every module and its elements.
    for qpos, _, _, _, _ in bend_y:
        data.qpos[qpos] += math.radians(perturb_deg) / (modules * ELEMENTS)
    mujoco.mj_forward(model, data)
    stride = max(1, round(0.010 / dt))
    samples = [[float(data.time), *data.site_xpos[sites[-1]].copy().tolist()]]
    peak_module_bend = np.zeros(modules)
    peak_module_shortening = np.zeros(modules)
    warnings = []
    for step in range(round(duration_s / dt)):
        add_custom_forces(data, slides, bends, soft,
                          progressive_axial=axial in ("progressive_stop", "progressive_no_stop"))
        mujoco.mj_step(model, data)
        if data.warning.number.any() and not warnings:
            warnings.append({"time_s": float(data.time), "counts": data.warning.number.tolist()})
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            warnings.append({"time_s": float(data.time), "kind": "nonfinite"})
            break
        if (step + 1) % stride == 0:
            # mj_step advances qpos/qvel after computing derived positions.
            # Refresh kinematics so each recorded TCP matches its timestamp.
            mujoco.mj_forward(model, data)
            tcp = data.site_xpos[sites[-1]].copy()
            samples.append([float(data.time), *tcp.tolist()])
            axes = [data.site_xmat[site].reshape(3, 3)[:, 2] for site in sites]
            for module in range(modules):
                angle = math.degrees(math.acos(float(np.clip(
                    np.dot(axes[module], axes[module + 1]), -1.0, 1.0))))
                peak_module_bend[module] = max(peak_module_bend[module], angle)
            current_shortening = np.zeros(modules)
            for qpos, _, _, module, _ in slides:
                current_shortening[module - 1] += -float(data.qpos[qpos])
            peak_module_shortening[:] = np.maximum(peak_module_shortening, current_shortening)
    sample = np.asarray(samples)
    times, x, z = sample[:, 0], sample[:, 1], sample[:, 3]
    extrema = []
    for i in range(1, len(x) - 1):
        if (x[i] - x[i - 1]) * (x[i + 1] - x[i]) <= 0 and x[i] != x[i - 1]:
            extrema.append((float(times[i]), float(x[i] * 1000),
                            "max" if x[i] >= x[i - 1] else "min"))
    positive_peaks = [p for p in extrema if p[2] == "max"]
    periods = [positive_peaks[i + 1][0] - positive_peaks[i][0]
               for i in range(len(positive_peaks) - 1)]
    ratios = [abs(positive_peaks[i + 1][1] / positive_peaks[i][1])
              for i in range(len(positive_peaks) - 1) if abs(positive_peaks[i][1]) > 1e-6]
    tail = min(100, len(sample))
    return {
        "modules": modules,
        "distributed_total_perturb_deg": perturb_deg,
        "duration_s": float(times[-1]),
        "bending_law": bending,
        "bending_k0_nm_rad": SOFT_K0_NM_RAD if bending == "soft" else LINEAR_K_NM_RAD,
        "bending_kinf_nm_rad": SOFT_KINF_NM_RAD if bending == "soft" else LINEAR_K_NM_RAD,
        "bending_damping_nm_s_rad": damping,
        "axial_law": axial,
        "tcp_final_mm": (sample[-1, 1:4] * 1000).tolist(),
        "tcp_x_range_last_1s_mm": float(np.ptp(x[-tail:]) * 1000),
        "tcp_z_range_last_1s_mm": float(np.ptp(z[-tail:]) * 1000),
        "peak_module_bend_deg": [float(value) for value in peak_module_bend],
        "reward_exceeded_any": bool(np.any(peak_module_bend > 45.0)),
        "peak_module_shortening_mm": [float(value * 1000) for value in peak_module_shortening],
        "estimated_70mm_length_crossed_any": bool(np.any(peak_module_shortening > 0.030)),
        "same_side_periods_s": periods[:8],
        "same_side_peak_ratios": ratios[:8],
        "warnings": warnings,
    }


def force_curve_probe():
    values = []
    for shortening in (0.005, 0.010, 0.015, 0.020):
        linear = AXIAL_K_N_M * shortening
        extra = AXIAL_K3_N_M3 * max(0.0, shortening - AXIAL_KNEE_M) ** 3
        values.append({"absolute_shortening_mm": shortening * 1000,
                       "linear_force_n": linear, "extra_progressive_force_n": extra,
                       "total_force_n": linear + extra})
    return values


VIDEO_CLIPS = {
    "23.51.50": {
        "tip_x_px": [30, 15, 16, 32, 58, 84, 100, 103, 93, 76, 59, 49, 48, 54,
                     64, 74, 81, 83, 79, 72, 65, 61, 61, 63, 67, 72, 74, 75,
                     74, 71, 69, 67],
        "base_x_px": 75,
        "rest_center_x_px": 70,
        "projected_length_px": 130,
        "left_peak_index": 1,
        "tip_partly_clipped": False,
    },
    "23.53.49": {
        "tip_x_px": [92, 62, 44, 41, 53, 74, 95, 111, 119, 117, 107, 92, 80, 73,
                     72, 78, 86, 94, 98, 98, 94, 88, 83, 81, 81, 84, 88, 90,
                     90, 87, 85, 84],
        "base_x_px": 81,
        "rest_center_x_px": 86,
        "projected_length_px": 140,
        "left_peak_index": 3,
        "tip_partly_clipped": True,
    },
}


def video_reference(clip_id):
    clip = VIDEO_CLIPS[clip_id]
    return {
        "frame_width_px": 144,
        "frame_height_px": 256,
        "base_x_px": clip["base_x_px"],
        "rest_center_x_px": clip["rest_center_x_px"],
        "projected_length_px": clip["projected_length_px"],
        "uncertainty_px": 2,
        "tip_partly_clipped": clip["tip_partly_clipped"],
        "alignment_zero_t_s": 2.4 + 0.1 * clip["left_peak_index"],
    }


def video_samples(clip_id):
    clip = VIDEO_CLIPS[clip_id]
    reference = video_reference(clip_id)
    zero_t = reference["alignment_zero_t_s"]
    zero_x = clip["tip_x_px"][clip["left_peak_index"]]
    denom = abs(zero_x - reference["rest_center_x_px"])
    samples = []
    for index, tip_x in enumerate(clip["tip_x_px"]):
        t_s = round(2.4 + 0.1 * index, 1)
        samples.append({
            "t_s": t_s,
            "aligned_t_s": round(t_s - zero_t, 1),
            "tip_x_px": tip_x,
            "tip_z_px": None,
            "base_x_px": reference["base_x_px"],
            "base_z_px": None,
            "scale_mm_per_px": None,
            "rest_center_x_px": reference["rest_center_x_px"],
            "projected_length_px": reference["projected_length_px"],
            "delta_tip_x_from_aligned_peak_px": tip_x - zero_x,
            "normalized_tip_offset_rest_center": (
                tip_x - reference["rest_center_x_px"]) / denom,
            "pixel_uncertainty_px": reference["uncertainty_px"],
        })
    return samples


def initial_angle_for_tip_x(model, data, bends, sites, modules, target_x_mm):
    """Find a uniform signed module bend that puts the TCP at target x."""
    bend_y = [entry for entry in bends if entry[4].endswith("_bend_y")]
    if not bend_y:
        raise ValueError("model has no y-axis bending joints")

    def set_angle_and_x(total_angle_deg):
        q_each = math.radians(total_angle_deg) / (modules * ELEMENTS)
        for qpos, _, _, _, _ in bend_y:
            data.qpos[qpos] = q_each
        mujoco.mj_forward(model, data)
        return float(data.site_xpos[sites[-1], 0] * 1000)

    low, high = -90.0, 0.0
    x_low, x_high = set_angle_and_x(low), set_angle_and_x(high)
    if not x_low <= target_x_mm <= x_high:
        raise ValueError(f"target x {target_x_mm} mm is outside [{x_low}, {x_high}] mm")
    for _ in range(60):
        middle = 0.5 * (low + high)
        x_middle = set_angle_and_x(middle)
        if x_middle < target_x_mm:
            low = middle
        else:
            high = middle
    angle = 0.5 * (low + high)
    set_angle_and_x(angle)
    data.qvel[:] = 0.0
    return angle


def trace_sample(model, data, slides, sites, modules, t_s, initial_tip_x_mm):
    axes = [data.site_xmat[site].reshape(3, 3)[:, 2] for site in sites]
    boundary = [data.site_xpos[site].copy() for site in sites]
    module_bend = [math.degrees(math.acos(float(np.clip(
        np.dot(axes[i], axes[i + 1]), -1.0, 1.0)))) for i in range(modules)]
    orientations = [math.degrees(math.atan2(float(axis[0]), float(axis[2]))) for axis in axes]
    module_signed = [orientations[i + 1] - orientations[i] for i in range(modules)]
    shortening = np.zeros(modules)
    for qpos, _, _, module, _ in slides:
        shortening[module - 1] += -float(data.qpos[qpos])
    base = boundary[0]
    tip = boundary[-1]
    return {
        "t_s": float(t_s),
        "aligned_t_s": float(t_s),
        "base_x_mm": float(base[0] * 1000),
        "base_z_mm": float(base[2] * 1000),
        "tip_x_mm": float(tip[0] * 1000),
        "tip_z_mm": float(tip[2] * 1000),
        "rest_center_x_mm": 0.0,
        "delta_tip_x_from_aligned_peak_mm": float(tip[0] * 1000 - initial_tip_x_mm),
        "normalized_tip_offset_rest_center": float(tip[0] * 1000 / abs(initial_tip_x_mm)),
        "boundary_xz_mm": [[float(point[0] * 1000), float(point[2] * 1000)] for point in boundary],
        "module_bend_deg": [float(angle) for angle in module_bend],
        "module_bend_signed_deg_xz": [float(angle) for angle in module_signed],
        "module_shortening_mm": [float(value * 1000) for value in shortening],
        "module_length_mm": [float(MODULE_LENGTH_M * 1000 - value * 1000) for value in shortening],
        "reward_exceeded": [bool(angle > 45.0) for angle in module_bend],
        "estimated_min_length_exceeded": [bool(value * 1000 > 30.0) for value in shortening],
    }


def same_side_peak_decay(samples):
    """Return same-side peak amplitude ratios from a normalized trace."""
    visible = [sample for sample in samples if sample["aligned_t_s"] >= -1e-9]
    values = [float(sample["normalized_tip_offset_rest_center"]) for sample in visible]
    peaks = {"min": [abs(values[0])] if values[0] < 0.0 else [], "max": []}
    for index in range(1, len(values) - 1):
        value, previous, following = values[index], values[index - 1], values[index + 1]
        if value < 0.0 and value <= previous and value < following:
            peaks["min"].append(abs(value))
        elif value > 0.0 and value >= previous and value > following:
            peaks["max"].append(abs(value))
    ratios = {
        side: [float(next_value / current) for current, next_value in zip(amplitudes, amplitudes[1:])
               if current > 1e-9]
        for side, amplitudes in peaks.items()
    }
    return {"amplitudes": peaks, "decay_ratios": ratios}


def add_peak_decay_metrics(case):
    video = same_side_peak_decay(case["video_samples"])
    simulation = same_side_peak_decay(case["samples"])
    paired_errors = []
    for side in ("min", "max"):
        paired_errors.extend(sim - obs for sim, obs in zip(
            simulation["decay_ratios"][side], video["decay_ratios"][side]))
    case["metrics"].update({
        "video_same_side_peak_amplitudes_normalized": video["amplitudes"],
        "sim_same_side_peak_amplitudes_normalized": simulation["amplitudes"],
        "video_same_side_peak_decay_ratios": video["decay_ratios"],
        "sim_same_side_peak_decay_ratios": simulation["decay_ratios"],
        "same_side_peak_decay_ratio_rmse": (
            float(np.sqrt(np.mean(np.square(paired_errors)))) if paired_errors else None),
        "compared_same_side_peak_decay_ratios": len(paired_errors),
    })
    return case


def run_damping_case(clip_id, bending, damping):
    modules = 4
    dt = DT_S
    model, data, slides, bends, sites, soft = build_model(
        modules, dt=dt, bending=bending, damping=damping,
        axial="progressive_no_stop", max_compression_m=0.030)
    # 45 degrees is only an observation/reward threshold. Keep every bending
    # joint unlimited so the screening trajectory receives no artificial force.
    if any(model.jnt_limited[joint_id] for _, _, joint_id, _, _ in bends):
        raise AssertionError("the 45-degree reward threshold must not become a joint stop")
    if any(model.jnt_range[joint_id, 0] > -0.49 for _, _, joint_id, _, _ in slides):
        raise AssertionError("progressive no-stop case still has a lower compression bound")
    reference = video_reference(clip_id)
    clip_samples = video_samples(clip_id)
    aligned_video = [sample for sample in clip_samples if sample["aligned_t_s"] >= 0.0]
    left_peak = VIDEO_CLIPS[clip_id]["tip_x_px"][VIDEO_CLIPS[clip_id]["left_peak_index"]]
    target_norm = (left_peak - reference["rest_center_x_px"]) / reference["projected_length_px"]
    target_x_mm = target_norm * modules * MODULE_LENGTH_M * 1000
    initial_angle = initial_angle_for_tip_x(model, data, bends, sites, modules, target_x_mm)
    initial_tip_x_mm = float(data.site_xpos[sites[-1], 0] * 1000)
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)
    duration_s = max(sample["aligned_t_s"] for sample in clip_samples)
    stride = round(0.1 / dt)
    steps = round(duration_s / dt)
    samples = [trace_sample(model, data, slides, sites, modules, 0.0, initial_tip_x_mm)]
    warnings = []
    for step in range(steps):
        add_custom_forces(data, slides, bends, soft, progressive_axial=True)
        mujoco.mj_step(model, data)
        if data.warning.number.any() and not warnings:
            warnings.append({"time_s": float(data.time), "counts": data.warning.number.tolist()})
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            warnings.append({"time_s": float(data.time), "kind": "nonfinite"})
            break
        if (step + 1) % stride == 0:
            mujoco.mj_forward(model, data)
            samples.append(trace_sample(model, data, slides, sites, modules,
                                        float(data.time), initial_tip_x_mm))
    if not math.isclose(samples[-1]["t_s"], duration_s, abs_tol=dt):
        raise AssertionError(f"trace ended at {samples[-1]['t_s']}, expected {duration_s}")
    sim_t = np.asarray([sample["t_s"] for sample in samples])
    sim_norm = np.asarray([sample["normalized_tip_offset_rest_center"] for sample in samples])
    errors = []
    for video in aligned_video:
        x = video["tip_x_px"]
        norm = (x - reference["rest_center_x_px"]) / abs(left_peak - reference["rest_center_x_px"])
        predicted = float(np.interp(video["aligned_t_s"], sim_t, sim_norm))
        errors.append(predicted - norm)
    rms = float(np.sqrt(np.mean(np.square(errors))))
    case = {
        "case_id": f"{clip_id.replace('.', '')}-{bending}-d{round(damping * 1000):03d}",
        "label": f"{clip_id} · {bending} · d={damping:.3f}",
        "video_id": clip_id,
        "damping_nm_s_rad": damping,
        "bending_law": "linear" if bending == "linear" else "degressive_tanh",
        "bending_parameters": {
            "k0_nm_rad": LINEAR_K_NM_RAD if bending == "linear" else SOFT_K0_NM_RAD,
            "kinf_nm_rad": LINEAR_K_NM_RAD if bending == "linear" else SOFT_KINF_NM_RAD,
            "theta0_rad": None if bending == "linear" else SOFT_THETA0_RAD,
        },
        "axial_law": "progressive_no_early_stop",
        "initial_total_bend_deg": float(initial_angle),
        "initial_tip_x_mm": initial_tip_x_mm,
        "rest_center_x_mm": 0.0,
        "target_initial_normalized_offset": target_norm,
        "video_reference": reference,
        "samples": samples,
        "video_samples": clip_samples,
        "metrics": {"normalized_delta_rms_after_aligned_peak": rms,
                    "compared_video_samples": len(errors),
                    "max_module_bend_deg": max(max(s["module_bend_deg"]) for s in samples),
                    "reward_exceeded_any": any(any(s["reward_exceeded"]) for s in samples),
                    "estimated_70mm_length_crossed_any": any(
                        any(s["estimated_min_length_exceeded"]) for s in samples)},
        "warnings": warnings,
    }
    return add_peak_decay_metrics(case)


def summarize_damping_cases(cases, damping_values):
    aggregate = []
    for law in ("linear", "degressive_tanh"):
        for damping in damping_values:
            matching = [case for case in cases if case["bending_law"] == law and
                        math.isclose(case["damping_nm_s_rad"], damping)]
            if not matching:
                continue
            peak_errors = [case["metrics"]["same_side_peak_decay_ratio_rmse"]
                           for case in matching if case["metrics"][
                               "same_side_peak_decay_ratio_rmse"] is not None]
            aggregate.append({
                "bending_law": law,
                "damping_nm_s_rad": damping,
                "mean_normalized_delta_rms": float(np.mean([
                    case["metrics"]["normalized_delta_rms_after_aligned_peak"]
                    for case in matching])),
                "clip_rms": {case["video_id"]: case["metrics"][
                    "normalized_delta_rms_after_aligned_peak"] for case in matching},
                "mean_same_side_peak_decay_ratio_rmse": (
                    float(np.mean(peak_errors)) if peak_errors else None),
                "clip_peak_decay_ratio_rmse": {case["video_id"]: case["metrics"][
                    "same_side_peak_decay_ratio_rmse"] for case in matching},
            })
    return aggregate


def run_damping_calibration():
    damping_values = (0.006, 0.009, 0.012)
    laws = ("linear", "soft")
    cases = [run_damping_case(clip_id, law, damping)
             for clip_id in VIDEO_CLIPS for law in laws for damping in damping_values]
    aggregate = summarize_damping_cases(cases, damping_values)
    repo_root = Path(__file__).resolve().parents[2]
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root,
                                   text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root,
                                         text=True).strip())
    plausibility = {
        "two_module_560g": [
            run_load(2, 0.054936, bending=law, damping=0.009,
                     axial="progressive_no_stop", duration_s=3.0,
                     max_compression_m=0.030)
            for law in laws
        ],
        "five_module_free": [
            run_free(5, angle, 20.0, bending="soft", damping=0.009,
                     axial="progressive_no_stop", max_compression_m=0.030)
            for angle in (15.0, 25.0)
        ],
    }
    result = {
        "schema_version": "conti.damping_trace.v1",
        "metadata": {
            "mujoco_version": mujoco.__version__, "integrator": "implicitfast",
            "dt_s": DT_S, "modules": 4, "elements_per_module": ELEMENTS,
            "module_length_m": MODULE_LENGTH_M, "module_mass_kg": MODULE_MASS_KG,
            "source_revision": head, "worktree_dirty": dirty,
            "sample_interval_s": 0.1,
            "axial_model": "progressive, lower compression stop disabled; 70 mm is an estimate, not a hard limit",
            "bend_threshold_deg": 45.0,
            "bend_threshold_behavior": "record reward_exceeded flags only; no artificial force or joint stop",
            "initial_alignment": "simulation t=0 and video aligned_t_s=0 are the first left-side tip minimum",
        },
        "damping_grid_nm_s_rad": list(damping_values),
        "video_references": {clip_id: video_reference(clip_id) for clip_id in VIDEO_CLIPS},
        "cases": cases,
        "aggregate_scores": aggregate,
        "plausibility": plausibility,
    }
    expected_samples = {
        clip_id: round(max(sample["aligned_t_s"] for sample in video_samples(clip_id)) / 0.1) + 1
        for clip_id in VIDEO_CLIPS
    }
    if len(cases) != 12 or any(len(case["samples"]) != expected_samples[case["video_id"]]
                               for case in cases):
        raise AssertionError(f"unexpected damping trace case/sample count: {expected_samples}")
    if any(case["samples"][0]["aligned_t_s"] != 0.0 for case in cases):
        raise AssertionError("simulation trace is not aligned at its initial left excursion")
    if any(not all(math.isfinite(value) for point in case["samples"]
                   for value in (point["t_s"], point["tip_x_mm"], point["tip_z_mm"]))
           for case in cases):
        raise AssertionError("non-finite sample in damping trace")
    return result


def extend_damping_calibration(path):
    """Reuse schema-v1 traces, adding higher d cases only when they are missing."""
    result = json.loads(path.read_text())
    if result.get("schema_version") != "conti.damping_trace.v1":
        raise ValueError(f"unsupported trace schema in {path}")
    existing_grid = tuple(result.get("damping_grid_nm_s_rad", ()))
    initial_grid = (0.006, 0.009, 0.012)
    complete_grid = (*initial_grid, 0.015, 0.018, 0.024)
    if existing_grid not in (initial_grid, complete_grid):
        raise ValueError(f"unexpected existing damping grid: {existing_grid}")
    expected_cases = 12 if existing_grid == initial_grid else 18
    if len(result.get("cases", [])) != expected_cases:
        raise ValueError(f"expected exactly {expected_cases} cases for grid {existing_grid}")
    additions = ([] if existing_grid == complete_grid else
                 [run_damping_case(clip_id, "soft", damping)
                  for clip_id in VIDEO_CLIPS for damping in (0.015, 0.018, 0.024)])
    cases = [add_peak_decay_metrics(case) for case in result["cases"]]
    cases.extend(additions)
    damping_values = complete_grid
    result["damping_grid_nm_s_rad"] = list(complete_grid)
    result["cases"] = cases
    result["aggregate_scores"] = summarize_damping_cases(cases, damping_values)
    result["metadata"]["damping_extension"] = (
        "Original twelve cases reused; degressive d=0.015, 0.018, 0.024 added for both clips."
        " Peak-decay ratios include only negative minima and positive maxima; counts vary by trace.")
    expected_samples = {
        clip_id: round(max(sample["aligned_t_s"] for sample in video_samples(clip_id)) / 0.1) + 1
        for clip_id in VIDEO_CLIPS
    }
    if len(cases) != 18 or any(len(case["samples"]) != expected_samples[case["video_id"]]
                               for case in cases):
        raise AssertionError(f"unexpected extended trace case/sample count: {expected_samples}")
    return result


def run_screen():
    result = {
        "engine": {"mujoco_version": mujoco.__version__, "integrator": "implicitfast",
                   "gravity_m_s2": G},
        "geometry": {"module_count": [2, 4, 5], "module_length_m": MODULE_LENGTH_M,
                     "module_mass_kg": MODULE_MASS_KG, "elements_per_module": ELEMENTS,
                     "routing_radius_m": ROUTING_RADIUS_M, "pulley_radius_m": PULLEY_RADIUS_M},
        "soft_bending_law": {"formula": "M=k_inf*theta+(k0-k_inf)*theta0*tanh(theta/theta0)",
                              "k0_nm_rad": SOFT_K0_NM_RAD, "k_inf_nm_rad": SOFT_KINF_NM_RAD,
                              "theta0_rad": SOFT_THETA0_RAD,
                              "secant_at_45_deg_nm_rad": K45_SECANT_NM_RAD},
        "axial_progressive_law": {"formula": "F=490.5*x+12.19e6*max(x-0.010,0)^3",
                                   "x_definition": "absolute shortening -q from nominal length",
                                   "force_curve": force_curve_probe()},
        "static_560g_single_tendon": [
            run_load(2, 0.054936, bending="linear", damping=0.009, duration_s=3.0),
            run_load(2, 0.054936, bending="soft", damping=0.009, duration_s=3.0),
        ],
        "free_response": [
            run_free(4, angle, 8.0) for angle in (1.0, 15.0, 25.0)
        ] + [
            run_free(5, angle, 20.0) for angle in (1.0, 15.0, 25.0)
        ],
        "four_motor_common_pull": [
            run_load(4, torque, common_pull=True, bending="soft", damping=0.009,
                     axial=axial, duration_s=1.0)
            for torque in (0.054936, 0.1)
            for axial in ("linear_stop", "progressive_stop", "progressive_no_stop")
        ],
        "timestep_sensitivity": [
            run_load(4, 0.054936, common_pull=True, bending="soft", damping=0.009,
                     axial=axial, duration_s=1.0, dt=dt)
            for axial in ("linear_stop", "progressive_no_stop")
            for dt in (1e-4, 5e-6)
        ],
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the JSON result to this path; default is stdout.")
    parser.add_argument("--damping-traces", type=Path,
                        help="Run the video-aligned 4-module damping sweep and write schema-v1 JSON.")
    parser.add_argument("--extend-damping-traces", type=Path,
                        help="Reuse an existing schema-v1 trace JSON and add higher degressive damping cases.")
    args = parser.parse_args(argv)
    selected = sum(value is not None for value in
                   (args.output, args.damping_traces, args.extend_damping_traces))
    if selected > 1:
        parser.error("choose only one output mode")
    if args.damping_traces:
        report = json.dumps(run_damping_calibration(), indent=2, allow_nan=False) + "\n"
        args.damping_traces.parent.mkdir(parents=True, exist_ok=True)
        args.damping_traces.write_text(report)
    elif args.extend_damping_traces:
        report = json.dumps(extend_damping_calibration(args.extend_damping_traces),
                            indent=2, allow_nan=False) + "\n"
        args.extend_damping_traces.write_text(report)
    elif args.output:
        args.output.write_text(json.dumps(run_screen(), indent=2, allow_nan=False) + "\n")
    else:
        print(json.dumps(run_screen(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
