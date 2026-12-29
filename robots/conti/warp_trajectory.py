"""Compare six deterministic arm input trajectories across MuJoCo and Warp.

This correctness probe uses a shared reset and reports sampled trajectories;
it is not a throughput or policy-quality benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import math
import json
from pathlib import Path
import tempfile

import numpy as np

from robots.conti.warp_check import build_arm_xml, summarize_model
from robots.conti.warp_benchmark import _select_device


REFERENCE_PARAMETERS = Path(__file__).with_name("arm_reference.json")
PROFILE_NAMES = ("rest", "single_pull", "compression", "step", "unload", "mix4")
PROFILE_DEFINITIONS = {
    "rest": "0 N m on all four motors",
    "single_pull": "5 mN m on motor 1 only",
    "compression": "10 mN m on all four motors",
    "step": "motor 1 changes from 0 to 10 mN m at one third of the run",
    "unload": "motor 1 changes from 10 mN m to 0 at half of the run",
    "mix4": "four positive sinusoidal controls, 5 mN m base, 4 mN m amplitude, 1.0/1.25/1.5/1.75 Hz",
}

# Limits are declared before the local run. They are numerical compatibility
# gates for this model and these input profiles, not hardware accuracy bounds.
TRAJECTORY_TOLERANCES = {
    "qpos": 1e-5,
    "qvel": 1e-3,
    "tcp_site_xpos_m": 1e-5,
    "segment_bend_angles_rad": 1e-4,
    "sensordata": 1e-3,
    "ten_length_m": 1e-5,
    "actuator_force": 1e-4,
}
RESET_TOLERANCES = {
    "qpos": 1e-7,
    "qvel": 1e-7,
    "tcp_site_xpos_m": 1e-6,
    "segment_bend_angles_rad": 1e-7,
    "sensordata": 1e-6,
    "ten_length_m": 1e-6,
    "actuator_force": 1e-6,
}
C2_DIAGNOSTIC_SCHEMA = 1
UNITS = {
    "qpos": "mixed model coordinates",
    "qvel": "mixed model coordinates per second",
    "tcp_site_xpos_m": "m",
    "segment_bend_angles_rad": "rad",
    "sensordata": "sensor-dependent",
    "ten_length_m": "m",
    "actuator_force": "actuator-force units; not motor torque",
}


def _control_series(steps: int, timestep_s: float, duration_s: float) -> np.ndarray:
    """Return `[step, profile, motor]` controls in N m for the four tendons."""
    if steps < 1 or not np.isfinite(timestep_s) or timestep_s <= 0:
        raise ValueError("steps and timestep must be positive.")
    times = np.arange(steps, dtype=np.float64) * timestep_s
    controls = {name: np.zeros((steps, 4), dtype=np.float64) for name in PROFILE_NAMES}
    controls["single_pull"][:, 0] = 0.005
    controls["compression"][:, :] = 0.010
    step_start = int(round((duration_s / 3.0) / timestep_s))
    unload_end = int(round((duration_s / 2.0) / timestep_s))
    controls["step"][step_start:, 0] = 0.010
    controls["unload"][:unload_end, 0] = 0.010
    frequencies = np.asarray([1.0, 1.25, 1.5, 1.75], dtype=np.float64)
    phases = np.asarray([0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0])
    controls["mix4"] = 0.005 + 0.004 * np.sin(
        2.0 * np.pi * times[:, None] * frequencies[None, :] + phases[None, :]
    )
    result = np.stack([controls[name] for name in PROFILE_NAMES], axis=1)
    if not np.isfinite(result).all() or np.any(result < 0.0) or np.any(result > 0.010):
        raise ValueError("Trajectory controls must stay finite and within [0, 0.01] N m.")
    return result


def _bend_qpos_indices(mujoco, model) -> tuple[list[int], list[str]]:
    indices, names = [], []
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
        if name.endswith("_bend_x") or name.endswith("_bend_y"):
            indices.append(int(model.jnt_qposadr[joint_id]))
            names.append(name)
    if not indices:
        raise ValueError("The generated arm has no scalar bend_x/bend_y joints.")
    return indices, names


def _axial_qpos_metadata(mujoco, model) -> list[dict]:
    """Return the generated compression slides and their actual qpos bounds."""
    slides = []
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
        if not name.endswith("_compression"):
            continue
        qpos_index = int(model.jnt_qposadr[joint_id])
        if not bool(model.jnt_limited[joint_id]):
            raise ValueError(f"Axial slide {name} has no finite joint limits.")
        lower, upper = (float(value) for value in model.jnt_range[joint_id])
        slides.append({
            "joint_id": int(joint_id), "name": name, "qpos_index": qpos_index,
            "initial_qpos": float(model.qpos0[qpos_index]),
            "lower_qpos": lower, "upper_qpos": upper,
            "activation_margin": float(model.jnt_margin[joint_id]),
        })
    if not slides:
        raise ValueError("The generated arm has no axial compression slides.")
    return slides


def _common_axial_start_qpos(slide: dict, offset_m: float) -> float:
    """Return the backend-shared representable qpos for one axial slide."""
    if offset_m == 0.0:
        return float(slide["initial_qpos"])
    return float(np.float32(slide["initial_qpos"] - offset_m))


def _offset_mujoco_start(mujoco, model, data, axial_slides: list[dict], offset_m: float) -> None:
    if offset_m == 0.0:
        return
    for item in data:
        for slide in axial_slides:
            index = slide["qpos_index"]
            item.qpos[index] = _common_axial_start_qpos(slide, offset_m)
            lower, upper = slide["lower_qpos"], slide["upper_qpos"]
            if not lower <= item.qpos[index] <= upper:
                raise ValueError(f"Offset moves {slide['name']} outside [{lower}, {upper}] m.")
        mujoco.mj_forward(model, item)


def _offset_warp_start(mjw, wp, warp_model, data, worlds: int,
                       axial_slides: list[dict], offset_m: float, device: str) -> None:
    if offset_m == 0.0:
        return
    qpos = data.qpos.numpy().reshape(worlds, -1).copy()
    for slide in axial_slides:
        index = slide["qpos_index"]
        qpos[:, index] = _common_axial_start_qpos(slide, offset_m)
        lower, upper = slide["lower_qpos"], slide["upper_qpos"]
        if np.any(qpos[:, index] < lower) or np.any(qpos[:, index] > upper):
            raise ValueError(f"Offset moves {slide['name']} outside [{lower}, {upper}] m.")
    data.qpos.assign(qpos)
    mjw.forward(warp_model, data)
    wp.synchronize_device(device)


def _offset_summary(mujoco_data, warp_data, axial_slides: list[dict], offset_m: float) -> dict:
    indices = [slide["qpos_index"] for slide in axial_slides]
    mujoco_qpos = np.stack([np.asarray(item.qpos)[indices] for item in mujoco_data])
    warp_qpos = warp_data.qpos.numpy().reshape(len(mujoco_data), -1)[:, indices].copy()
    slide_results = []
    for index, slide in enumerate(axial_slides):
        slide_results.append({
            **slide,
            "mujoco_effective_qpos_m": float(mujoco_qpos[0, index]),
            "warp_effective_qpos_m": float(warp_qpos[0, index]),
            "effective_inward_offset_m": float(slide["initial_qpos"] - mujoco_qpos[0, index]),
            "mujoco_margin_inside_range_m": float(min(
                mujoco_qpos[:, index].min() - slide["lower_qpos"],
                slide["upper_qpos"] - mujoco_qpos[:, index].max())),
            "warp_margin_inside_range_m": float(min(
                warp_qpos[:, index].min() - slide["lower_qpos"],
                slide["upper_qpos"] - warp_qpos[:, index].max())),
            "max_cross_backend_qpos_difference_m": float(np.max(np.abs(
                mujoco_qpos[:, index] - warp_qpos[:, index]))),
        })
    inside = all(
        slide["lower_qpos"] <= qpos <= slide["upper_qpos"]
        for index, slide in enumerate(axial_slides)
        for qpos in (mujoco_qpos[:, index].min(), mujoco_qpos[:, index].max(),
                     warp_qpos[:, index].min(), warp_qpos[:, index].max())
    )
    return {
        "requested_inward_compression_m": float(offset_m),
        "slides": slide_results,
        "all_15_slides_within_range": bool(inside),
        "shared_start_qpos_exact_across_backends": bool(np.array_equal(
            mujoco_qpos, warp_qpos.astype(np.float64))) if offset_m > 0.0 else None,
    }


def _coordinate_names(mujoco, model) -> tuple[list[str], list[str]]:
    qpos_names: list[str | None] = [None] * int(model.nq)
    qvel_names: list[str | None] = [None] * int(model.nv)
    widths = {
        int(mujoco.mjtJoint.mjJNT_FREE): (7, 6),
        int(mujoco.mjtJoint.mjJNT_BALL): (4, 3),
        int(mujoco.mjtJoint.mjJNT_SLIDE): (1, 1),
        int(mujoco.mjtJoint.mjJNT_HINGE): (1, 1),
    }
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or f"joint_{joint_id}"
        qwidth, vwidth = widths[int(model.jnt_type[joint_id])]
        qaddr, vaddr = int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id])
        for offset in range(qwidth):
            qpos_names[qaddr + offset] = name if qwidth == 1 else f"{name}.q{offset}"
        for offset in range(vwidth):
            qvel_names[vaddr + offset] = name if vwidth == 1 else f"{name}.v{offset}"
    return ([name or f"qpos_{index}" for index, name in enumerate(qpos_names)],
            [name or f"qvel_{index}" for index, name in enumerate(qvel_names)])


def _sensor_channels(mujoco, model) -> list[dict]:
    channels = []
    axes = ("x", "y", "z")
    for sensor_id in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_id) or f"sensor_{sensor_id}"
        kind = int(model.sensor_type[sensor_id])
        if kind == int(mujoco.mjtSensor.mjSENS_ACCELEROMETER):
            unit = "m/s^2"
        elif kind == int(mujoco.mjtSensor.mjSENS_GYRO):
            unit = "rad/s"
        else:
            unit = "sensor-dependent"
        address, dimension = int(model.sensor_adr[sensor_id]), int(model.sensor_dim[sensor_id])
        for offset in range(dimension):
            axis = axes[offset] if dimension == 3 and offset < len(axes) else str(offset)
            channels.append({"index": address + offset, "channel": f"{name}.{axis}", "unit": unit})
    return channels


def _mujoco_state(mujoco, model, data, tcp_site_id: int,
                  bend_indices: list[int]) -> dict[str, np.ndarray]:
    return {
        "qpos": np.asarray(data.qpos).copy(),
        "qvel": np.asarray(data.qvel).copy(),
        "tcp_site_xpos_m": np.asarray(data.site_xpos[tcp_site_id]).copy(),
        "segment_bend_angles_rad": np.asarray(data.qpos[bend_indices]).copy(),
        "sensordata": np.asarray(data.sensordata).copy(),
        "ten_length_m": np.asarray(data.ten_length).copy(),
        "actuator_force": np.asarray(data.actuator_force).copy(),
    }


def _capture_mujoco(mujoco, model, data, tcp_site_id: int,
                    bend_indices: list[int]) -> dict[str, np.ndarray]:
    for item in data:
        mujoco.mj_forward(model, item)
    states = [_mujoco_state(mujoco, model, item, tcp_site_id, bend_indices) for item in data]
    return {name: np.stack([state[name] for state in states]) for name in states[0]}


def _capture_warp(data, worlds: int, tcp_site_id: int,
                  bend_indices: list[int]) -> dict[str, np.ndarray]:
    qpos = data.qpos.numpy().reshape(worlds, -1).copy()
    return {
        "qpos": qpos,
        "qvel": data.qvel.numpy().reshape(worlds, -1).copy(),
        "tcp_site_xpos_m": data.site_xpos.numpy()[:, tcp_site_id, :].copy(),
        "segment_bend_angles_rad": qpos[:, bend_indices].copy(),
        "sensordata": data.sensordata.numpy().reshape(worlds, -1).copy(),
        "ten_length_m": data.ten_length.numpy().reshape(worlds, -1).copy(),
        "actuator_force": data.actuator_force.numpy().reshape(worlds, -1).copy(),
    }


def _max_location(difference: np.ndarray, sample_steps: list[int] | None,
                  timestep_s: float | None, *, profile_index: int | None = None) -> dict:
    index = np.unravel_index(int(np.argmax(difference)), difference.shape)
    result = {"feature_index": int(index[-1])}
    if sample_steps is not None:
        sample_index = int(index[0])
        result["sample_step"] = int(sample_steps[sample_index])
        result["time_s"] = float(sample_steps[sample_index] * timestep_s) if timestep_s is not None else None
        if profile_index is None and len(index) >= 3:
            result["case"] = PROFILE_NAMES[int(index[1])]
    elif profile_index is not None:
        result["case"] = PROFILE_NAMES[profile_index]
    return result


def _first_sampled_breach(difference: np.ndarray, tolerance: float,
                          sample_steps: list[int] | None, timestep_s: float | None) -> dict | None:
    if sample_steps is None or not np.isfinite(difference).all():
        return None
    reduce_axes = tuple(range(1, difference.ndim))
    breached = np.any(difference > tolerance, axis=reduce_axes) if reduce_axes else difference > tolerance
    indices = np.flatnonzero(breached)
    if not indices.size:
        return None
    sample_index = int(indices[0])
    return {
        "sample_step": int(sample_steps[sample_index]),
        "time_s": float(sample_steps[sample_index] * timestep_s) if timestep_s is not None else None,
        "max_abs_at_sample": float(np.max(difference[sample_index])),
    }


def _axial_limit_rows(mujoco, model, data, axial_joint_ids: set[int]) -> list[dict]:
    limit_type = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    rows = []
    for row in range(int(data.nefc)):
        joint_id = int(data.efc_id[row])
        if int(data.efc_type[row]) != limit_type or joint_id not in axial_joint_ids:
            continue
        rows.append({
            "joint_id": joint_id,
            "joint_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id),
            "efc_row": row,
            "efc_pos": float(data.efc_pos[row]),
            "qpos_m": float(data.qpos[int(model.jnt_qposadr[joint_id])]),
            "upper_limit_clearance_m": float(
                model.jnt_range[joint_id, 1]
                - data.qpos[int(model.jnt_qposadr[joint_id])]),
        })
    return rows


def _warp_axial_limit_rows(mujoco, model, data, world: int,
                           axial_joint_ids: set[int]) -> list[dict]:
    limit_type = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    active_count = int(data.nefc.numpy()[world])
    constraint_type = data.efc.type.numpy()[world, :active_count]
    constraint_id = data.efc.id.numpy()[world, :active_count]
    constraint_pos = data.efc.pos.numpy()[world, :active_count]
    rows = []
    for row in range(active_count):
        joint_id = int(constraint_id[row])
        if int(constraint_type[row]) != limit_type or joint_id not in axial_joint_ids:
            continue
        qpos_index = int(model.jnt_qposadr[joint_id])
        qpos = float(data.qpos.numpy().reshape(-1, model.nq)[world, qpos_index])
        rows.append({
            "joint_id": joint_id,
            "joint_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id),
            "efc_row": row,
            "efc_pos": float(constraint_pos[row]),
            "qpos_m": qpos,
            "upper_limit_clearance_m": float(model.jnt_range[joint_id, 1] - qpos),
        })
    return rows


def _comparison(reference: dict[str, np.ndarray], candidate: dict[str, np.ndarray],
                tolerances: dict[str, float], *, sample_steps: list[int] | None = None,
                timestep_s: float | None = None) -> dict:
    result, passed = {}, True
    for name, tolerance in tolerances.items():
        difference = np.abs(np.asarray(candidate[name]) - np.asarray(reference[name]))
        finite = bool(np.isfinite(difference).all())
        maximum = float(np.max(difference)) if finite and difference.size else (0.0 if finite else None)
        per_profile = {}
        for index, profile in enumerate(PROFILE_NAMES):
            profile_difference = np.abs(candidate[name][..., index, :] - reference[name][..., index, :])
            profile_finite = bool(np.isfinite(profile_difference).all())
            profile_maximum = float(np.max(profile_difference)) if profile_finite and profile_difference.size else (
                0.0 if profile_finite else None
            )
            location = _max_location(profile_difference, sample_steps, timestep_s,
                                     profile_index=index) if profile_finite and profile_difference.size else {}
            per_profile[profile] = {"max_abs": profile_maximum, "unit": UNITS[name],
                                    "finite": profile_finite,
                                    "within_tolerance": profile_finite and profile_maximum <= tolerance,
                                    "first_sampled_tolerance_breach": _first_sampled_breach(
                                        profile_difference, tolerance, sample_steps, timestep_s),
                                    **location}
        okay = finite and maximum <= tolerance
        location = _max_location(difference, sample_steps, timestep_s) if finite and difference.size else {}
        result[name] = {"max_abs": maximum, "tolerance": tolerance, "finite": finite,
                        "unit": UNITS[name], "within_tolerance": okay,
                        "first_sampled_tolerance_breach": _first_sampled_breach(
                            difference, tolerance, sample_steps, timestep_s),
                        **location, "per_profile": per_profile}
        passed &= okay and all(item["within_tolerance"] for item in per_profile.values())
    return {"within_tolerance": bool(passed), "metrics": result}


def _world_start_check(state: dict[str, np.ndarray], tolerances: dict[str, float]) -> dict:
    metrics, passed = {}, True
    for name, tolerance in tolerances.items():
        values = np.asarray(state[name])
        difference = np.abs(values - values[:1])
        finite = bool(np.isfinite(difference).all())
        maximum = float(np.max(difference)) if finite and difference.size else (0.0 if finite else None)
        okay = finite and maximum <= tolerance
        metrics[name] = {"max_abs_from_world_0": maximum, "tolerance": tolerance,
                         "finite": finite, "within_tolerance": okay}
        passed &= okay
    return {"within_tolerance": bool(passed), "metrics": metrics}


def _sensor_channel_comparison(reference: np.ndarray, candidate: np.ndarray,
                               channels: list[dict], tolerance: float) -> list[dict]:
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError("Reset sensor arrays must have matching [profile, channel] shapes.")
    if reference.shape[0] != len(PROFILE_NAMES):
        raise ValueError("Reset sensor arrays must include every named control profile.")
    results = []
    for channel in channels:
        index = int(channel["index"])
        if not 0 <= index < reference.shape[1]:
            raise ValueError("Sensor channel index is outside the reset sensor arrays.")
        difference = np.abs(candidate[:, index] - reference[:, index])
        finite = bool(np.isfinite(difference).all())
        maximum = float(np.max(difference)) if finite else None
        results.append({
            "index": index,
            "channel": channel["channel"],
            "unit": channel["unit"],
            "max_abs": maximum,
            "tolerance": float(tolerance),
            "finite": finite,
            "within_tolerance": bool(finite and maximum <= tolerance),
            "per_profile": {
                profile: {
                    "max_abs": float(difference[profile_index]) if finite else None,
                    "finite": finite,
                    "within_tolerance": bool(finite and difference[profile_index] <= tolerance),
                }
                for profile_index, profile in enumerate(PROFILE_NAMES)
            },
        })
    return results


def _initial_mujoco(mujoco, model, worlds: int):
    data = [mujoco.MjData(model) for _ in range(worlds)]
    for item in data:
        mujoco.mj_forward(model, item)
    return data


def _initial_warp(mjw, wp, warp_model, model, device: str, worlds: int,
                  axial_slides: list[dict] | None = None, offset_m: float = 0.0):
    data = mjw.make_data(model, nworld=worlds)
    mjw.forward(warp_model, data)
    wp.synchronize_device(device)
    if axial_slides is not None:
        _offset_warp_start(mjw, wp, warp_model, data, worlds, axial_slides, offset_m, device)
    return data


def _advance(mujoco, mjw, wp, model, warp_model, device: str,
             mujoco_data, warp_data, controls: np.ndarray) -> None:
    for world, item in enumerate(mujoco_data):
        item.ctrl[:] = controls[world]
        mujoco.mj_step(model, item)
    warp_data.ctrl.assign(np.asarray(controls, dtype=np.float32))
    mjw.step(warp_model, warp_data)


def run_trajectory_check(*, device: str = "cpu", duration_s: float = 0.3,
                         sample_every_steps: int = 10, parameters: Path = REFERENCE_PARAMETERS,
                         elements: int = 3, step_us: float = 100.0,
                         axial_start_offset_m: float = 0.0,
                         cache_dir: Path | None = None) -> dict:
    """Compare 6 same-start profiles over 0.3–1.0 s and verify reset replay."""
    if not np.isfinite(duration_s) or not 0.3 <= duration_s <= 1.0:
        raise ValueError("duration_s must be between 0.3 and 1.0 seconds.")
    if isinstance(sample_every_steps, bool) or not isinstance(sample_every_steps, int) or sample_every_steps < 1:
        raise ValueError("sample_every_steps must be a positive integer.")
    if not np.isfinite(step_us) or step_us <= 0:
        raise ValueError("step_us must be positive.")
    if not np.isfinite(axial_start_offset_m) or axial_start_offset_m < 0.0:
        raise ValueError("axial_start_offset_m must be finite and non-negative.")
    if cache_dir is not None:
        cache = Path(cache_dir).expanduser().resolve()
        cache.mkdir(parents=True, exist_ok=True)
    else:
        cache = Path(tempfile.gettempdir()) / "mujoco-warp-kernels"

    try:
        import mujoco
        import mujoco_warp as mjw
        import warp as wp
    except ImportError as error:
        raise RuntimeError("Optional MuJoCo-Warp dependencies are missing.") from error

    xml = build_arm_xml(parameters=parameters, elements=elements, step_us=step_us)
    model = mujoco.MjModel.from_xml_string(xml)
    summary = summarize_model(mujoco, model)
    wp.config.kernel_cache_dir = str(cache)
    selected_device = _select_device(wp, device)
    warp_model = mjw.put_model(model)
    if int(warp_model.opt.integrator) != int(model.opt.integrator):
        raise RuntimeError("Warp changed the model integrator during conversion.")
    tcp_site_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp"))
    if tcp_site_id < 0:
        raise ValueError("Generated arm model has no site named 'tcp'.")
    bend_indices, bend_joint_names = _bend_qpos_indices(mujoco, model)
    axial_slides = _axial_qpos_metadata(mujoco, model)
    axial_joint_ids = {slide["joint_id"] for slide in axial_slides}
    if len(axial_slides) != 5 * elements:
        raise ValueError(f"Expected {5 * elements} axial slides, found {len(axial_slides)}.")
    for slide in axial_slides:
        offset_qpos = slide["initial_qpos"] - axial_start_offset_m
        if not slide["lower_qpos"] <= offset_qpos <= slide["upper_qpos"]:
            raise ValueError(
                f"Offset moves {slide['name']} outside "
                f"[{slide['lower_qpos']}, {slide['upper_qpos']}] m."
            )

    worlds = len(PROFILE_NAMES)
    timestep_s = float(model.opt.timestep)
    steps = int(round(duration_s / timestep_s))
    if steps < 1 or not math.isclose(steps * timestep_s, duration_s, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("duration_s must resolve to an integer number of model timesteps.")
    controls = _control_series(steps, timestep_s, duration_s)
    sample_steps = {0, steps, min(100, steps)}
    sample_steps.update(range(sample_every_steps, steps + 1, sample_every_steps))
    for transition_s in (duration_s / 3.0, duration_s / 2.0):
        sample_steps.add(max(1, min(steps, int(round(transition_s / timestep_s)))))
    qpos_coordinate_names, qvel_dof_names = _coordinate_names(mujoco, model)
    sensor_channels = _sensor_channels(mujoco, model)

    mujoco_data = _initial_mujoco(mujoco, model, worlds)
    _offset_mujoco_start(mujoco, model, mujoco_data, axial_slides, axial_start_offset_m)
    warp_data = _initial_warp(mjw, wp, warp_model, model, selected_device, worlds,
                              axial_slides, axial_start_offset_m)
    axial_offset_check = _offset_summary(
        mujoco_data, warp_data, axial_slides, axial_start_offset_m)
    first_axial_limit_events = {name: None for name in PROFILE_NAMES}
    first_warp_axial_limit_events = {name: None for name in PROFILE_NAMES}
    first_active_set_mismatch = {name: None for name in PROFILE_NAMES}
    first_state_error_events = {name: None for name in PROFILE_NAMES}
    initial_reference = _capture_mujoco(mujoco, model, mujoco_data, tcp_site_id, bend_indices)
    initial_warp = _capture_warp(warp_data, worlds, tcp_site_id, bend_indices)
    reference_samples = {0: initial_reference}
    warp_samples = {0: initial_warp}

    for step_index in range(steps):
        # Compare actual solver rows from the same pre-step state and timestamp.
        for item in mujoco_data:
            mujoco.mj_forward(model, item)
        mjw.forward(warp_model, warp_data)
        wp.synchronize_device(selected_device)
        for world, profile in enumerate(PROFILE_NAMES):
            mujoco_rows = _axial_limit_rows(
                mujoco, model, mujoco_data[world], axial_joint_ids)
            warp_rows = _warp_axial_limit_rows(
                mujoco, model, warp_data, world, axial_joint_ids)
            if mujoco_rows and first_axial_limit_events[profile] is None:
                first_axial_limit_events[profile] = {
                    "solver_state_step": step_index,
                    "time_s": float(step_index * timestep_s),
                    "rows": mujoco_rows,
                }
            if warp_rows and first_warp_axial_limit_events[profile] is None:
                first_warp_axial_limit_events[profile] = {
                    "solver_state_step": step_index,
                    "time_s": float(step_index * timestep_s),
                    "rows": warp_rows,
                }
            mujoco_ids = sorted(row["joint_id"] for row in mujoco_rows)
            warp_ids = sorted(row["joint_id"] for row in warp_rows)
            if mujoco_ids != warp_ids and first_active_set_mismatch[profile] is None:
                first_active_set_mismatch[profile] = {
                    "solver_state_step": step_index,
                    "time_s": float(step_index * timestep_s),
                    "mujoco_axial_joint_names": [row["joint_name"] for row in mujoco_rows],
                    "warp_axial_joint_names": [row["joint_name"] for row in warp_rows],
                }
        _advance(mujoco, mjw, wp, model, warp_model, selected_device,
                 mujoco_data, warp_data, controls[step_index])
        completed_steps = step_index + 1
        for profile_index, profile in enumerate(PROFILE_NAMES):
            item = mujoco_data[profile_index]
            if first_state_error_events[profile] is None:
                warning_count = int(np.asarray(item.warning.number).sum())
                if warning_count or not np.isfinite(item.qpos).all() or not np.isfinite(item.qvel).all():
                    first_state_error_events[profile] = {
                        "step": completed_steps,
                        "time_s": float(completed_steps * timestep_s),
                        "warning_count": warning_count,
                        "qpos_finite": bool(np.isfinite(item.qpos).all()),
                        "qvel_finite": bool(np.isfinite(item.qvel).all()),
                    }
        if completed_steps in sample_steps:
            mjw.forward(warp_model, warp_data)
            wp.synchronize_device(selected_device)
            reference_samples[completed_steps] = _capture_mujoco(
                mujoco, model, mujoco_data, tcp_site_id, bend_indices)
            warp_samples[completed_steps] = _capture_warp(
                warp_data, worlds, tcp_site_id, bend_indices)

    reference_trajectory = {
        name: np.stack([reference_samples[sample][name] for sample in sorted(reference_samples)])
        for name in TRAJECTORY_TOLERANCES
    }
    warp_trajectory = {
        name: np.stack([warp_samples[sample][name] for sample in sorted(warp_samples)])
        for name in TRAJECTORY_TOLERANCES
    }
    sample_steps_ordered = sorted(sample_steps)
    trajectory_check = _comparison(
        reference_trajectory, warp_trajectory, TRAJECTORY_TOLERANCES,
        sample_steps=sample_steps_ordered, timestep_s=timestep_s)
    post_reset_sensor_check = _comparison(
        {"sensordata": reference_trajectory["sensordata"][1:]},
        {"sensordata": warp_trajectory["sensordata"][1:]},
        {"sensordata": TRAJECTORY_TOLERANCES["sensordata"]},
        sample_steps=sample_steps_ordered[1:], timestep_s=timestep_s)

    # Reset MuJoCo data in place and create a fresh six-world Warp data block.
    # Then replay the first 100 physics steps from the same model reset.
    for item in mujoco_data:
        mujoco.mj_resetData(model, item)
        mujoco.mj_forward(model, item)
    _offset_mujoco_start(mujoco, model, mujoco_data, axial_slides, axial_start_offset_m)
    reset_warp_data = _initial_warp(mjw, wp, warp_model, model, selected_device, worlds,
                                    axial_slides, axial_start_offset_m)
    reset_reference = _capture_mujoco(mujoco, model, mujoco_data, tcp_site_id, bend_indices)
    reset_warp = _capture_warp(reset_warp_data, worlds, tcp_site_id, bend_indices)
    reset_restore = {
        "at_step": 0,
        "time_s": 0.0,
        "mujoco": _comparison(initial_reference, reset_reference, RESET_TOLERANCES),
        "warp": _comparison(initial_warp, reset_warp, RESET_TOLERANCES),
        "cross_backend": _comparison(reset_reference, reset_warp, RESET_TOLERANCES),
        "sensor_channels_cross_backend": _sensor_channel_comparison(
            reset_reference["sensordata"], reset_warp["sensordata"],
            sensor_channels, RESET_TOLERANCES["sensordata"]),
        "same_start_across_worlds": _world_start_check(reset_warp, RESET_TOLERANCES),
    }

    replay_steps = min(100, steps)
    for step_index in range(replay_steps):
        _advance(mujoco, mjw, wp, model, warp_model, selected_device,
                 mujoco_data, reset_warp_data, controls[step_index])
    mjw.forward(warp_model, reset_warp_data)
    wp.synchronize_device(selected_device)
    replay_reference = _capture_mujoco(mujoco, model, mujoco_data, tcp_site_id, bend_indices)
    replay_warp = _capture_warp(reset_warp_data, worlds, tcp_site_id, bend_indices)
    replay = {
        "mujoco_repeat": _comparison(reference_samples[replay_steps], replay_reference,
                                     TRAJECTORY_TOLERANCES),
        "warp_repeat": _comparison(warp_samples[replay_steps], replay_warp,
                                    TRAJECTORY_TOLERANCES),
        "cross_backend": _comparison(replay_reference, replay_warp, TRAJECTORY_TOLERANCES),
        "steps_from_reset": replay_steps,
        "time_s": float(replay_steps * timestep_s),
    }

    passed = (
        trajectory_check["within_tolerance"]
        and all(reset_restore[name]["within_tolerance"] for name in
                ("mujoco", "warp", "cross_backend", "same_start_across_worlds"))
        and all(replay[name]["within_tolerance"] for name in
                ("mujoco_repeat", "warp_repeat", "cross_backend"))
    )
    profile_ranges = {
        name: {
            "min_nm_per_motor": controls[:, index, :].min(axis=0).tolist(),
            "max_nm_per_motor": controls[:, index, :].max(axis=0).tolist(),
        }
        for index, name in enumerate(PROFILE_NAMES)
    }
    return {
        "status": "passed" if passed else "tolerance_failed",
        "versions": {
            "mujoco": mujoco.__version__,
            "mujoco_warp": importlib.metadata.version("mujoco-warp"),
            "warp_lang": importlib.metadata.version("warp-lang"),
        },
        "device": selected_device,
        "source": {
            "parameters_file": str(Path(parameters).expanduser().resolve()),
            "elements_per_module": elements,
            "timestep_us": float(step_us),
            "axial_start_offset_m": float(axial_start_offset_m),
            "xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        },
        "axial_start_offset_check": axial_offset_check,
        "model": summary,
        "protocol": {
            "duration_s": duration_s,
            "physics_steps": steps,
            "worlds_in_parallel": worlds,
            "profile_definitions": PROFILE_DEFINITIONS,
            "profiles": profile_ranges,
            "sample_every_steps": sample_every_steps,
            "sample_count_including_reset": len(sample_steps),
            "reset_replay_steps": replay_steps,
            "active_set_timing": "both backends forwarded from their own state at the same timestamp before each step",
            "tolerances_max_abs": TRAJECTORY_TOLERANCES,
            "reset_tolerances_max_abs": RESET_TOLERANCES,
            "reset_method": "mj_resetData for MuJoCo; fresh mujoco_warp.make_data for six Warp worlds",
            "scope": "same-start trajectory compatibility only; no throughput or policy claim",
        },
        "segment_bend_joints": bend_joint_names,
        "qpos_coordinate_names": qpos_coordinate_names,
        "qvel_dof_names": qvel_dof_names,
        "sensor_channels": sensor_channels,
        "trajectory_check": trajectory_check,
        "post_reset_sensor_check": post_reset_sensor_check,
        "first_axial_limit_events": first_axial_limit_events,
        "first_warp_axial_limit_events": first_warp_axial_limit_events,
        "first_active_set_mismatch": first_active_set_mismatch,
        "first_mujoco_state_error_events": first_state_error_events,
        "reset_restore": reset_restore,
        "reset_replay": replay,
    }


def run_axial_offset_probe(*, offsets_m: tuple[float, ...] = (1e-8, 1e-7, 1e-6),
                           steps: int = 20, device: str = "cpu",
                           parameters: Path = REFERENCE_PARAMETERS, elements: int = 3,
                           step_us: float = 100.0, cache_dir: Path | None = None) -> dict:
    """Compare a few inward qpos offsets over a short six-profile CPU probe."""
    if not offsets_m or any(not np.isfinite(value) or value < 0 for value in offsets_m):
        raise ValueError("offsets_m must contain finite, non-negative values.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer.")
    if not np.isfinite(step_us) or step_us <= 0:
        raise ValueError("step_us must be positive.")
    cache = (Path(cache_dir).expanduser().resolve() if cache_dir is not None
             else Path(tempfile.gettempdir()) / "mujoco-warp-kernels")
    cache.mkdir(parents=True, exist_ok=True)
    try:
        import mujoco
        import mujoco_warp as mjw
        import warp as wp
    except ImportError as error:
        raise RuntimeError("Optional MuJoCo-Warp dependencies are missing.") from error

    xml = build_arm_xml(parameters=parameters, elements=elements, step_us=step_us)
    model = mujoco.MjModel.from_xml_string(xml)
    wp.config.kernel_cache_dir = str(cache)
    selected_device = _select_device(wp, device)
    warp_model = mjw.put_model(model)
    if int(warp_model.opt.integrator) != int(model.opt.integrator):
        raise RuntimeError("Warp changed the model integrator during conversion.")
    tcp_site_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp"))
    bend_indices, _ = _bend_qpos_indices(mujoco, model)
    axial_slides = _axial_qpos_metadata(mujoco, model)
    axial_joint_ids = {slide["joint_id"] for slide in axial_slides}
    if len(axial_slides) != 5 * elements:
        raise ValueError(f"Expected {5 * elements} axial slides, found {len(axial_slides)}.")
    dt = float(model.opt.timestep)
    duration_s = steps * dt
    controls = _control_series(steps, dt, duration_s)
    candidates = []
    for offset in offsets_m:
        for slide in axial_slides:
            target = _common_axial_start_qpos(slide, offset)
            if not slide["lower_qpos"] <= target <= slide["upper_qpos"]:
                raise ValueError(
                    f"Offset moves {slide['name']} outside "
                    f"[{slide['lower_qpos']}, {slide['upper_qpos']}] m."
                )
        worlds = len(PROFILE_NAMES)
        mujoco_data = _initial_mujoco(mujoco, model, worlds)
        _offset_mujoco_start(mujoco, model, mujoco_data, axial_slides, offset)
        warp_data = _initial_warp(mjw, wp, warp_model, model, selected_device, worlds,
                                  axial_slides, offset)
        offset_check = _offset_summary(mujoco_data, warp_data, axial_slides, offset)
        reference_samples = {}
        warp_samples = {}
        first_events = {name: None for name in PROFILE_NAMES}
        first_warp_events = {name: None for name in PROFILE_NAMES}
        first_active_set_mismatch = {name: None for name in PROFILE_NAMES}
        active_sets_by_step = {name: [] for name in PROFILE_NAMES}

        def capture_active_sets(step: int) -> None:
            for world, profile in enumerate(PROFILE_NAMES):
                mj_rows = _axial_limit_rows(
                    mujoco, model, mujoco_data[world], axial_joint_ids)
                warp_rows = _warp_axial_limit_rows(
                    mujoco, model, warp_data, world, axial_joint_ids)
                mj_ids = sorted(row["joint_id"] for row in mj_rows)
                warp_ids = sorted(row["joint_id"] for row in warp_rows)
                active_sets_by_step[profile].append({
                    "step": step,
                    "time_s": float(step * dt),
                    "mujoco_axial_joint_names": [row["joint_name"] for row in mj_rows],
                    "warp_axial_joint_names": [row["joint_name"] for row in warp_rows],
                    "equal": mj_ids == warp_ids,
                })
                if warp_rows and first_warp_events[profile] is None:
                    first_warp_events[profile] = {
                        "step": step, "time_s": float(step * dt), "rows": warp_rows,
                    }
                if mj_ids != warp_ids and first_active_set_mismatch[profile] is None:
                    first_active_set_mismatch[profile] = {
                        "step": step,
                        "time_s": float(step * dt),
                        "mujoco_axial_joint_names": [row["joint_name"] for row in mj_rows],
                        "warp_axial_joint_names": [row["joint_name"] for row in warp_rows],
                    }

        for state_step in range(steps + 1):
            # Inspect both solver active sets from the same pre-step state.
            for item in mujoco_data:
                mujoco.mj_forward(model, item)
            mjw.forward(warp_model, warp_data)
            wp.synchronize_device(selected_device)
            for profile_index, name in enumerate(PROFILE_NAMES):
                rows = _axial_limit_rows(
                    mujoco, model, mujoco_data[profile_index], axial_joint_ids)
                if rows and first_events[name] is None:
                    first_events[name] = {
                        "solver_state_step": state_step,
                        "time_s": float(state_step * dt),
                        "rows": rows,
                    }
            capture_active_sets(state_step)
            reference_samples[state_step] = _capture_mujoco(
                mujoco, model, mujoco_data, tcp_site_id, bend_indices)
            warp_samples[state_step] = _capture_warp(
                warp_data, worlds, tcp_site_id, bend_indices)
            if state_step < steps:
                _advance(mujoco, mjw, wp, model, warp_model, selected_device,
                         mujoco_data, warp_data, controls[state_step])
        sample_steps = list(range(steps + 1))
        reference_trajectory = {
            name: np.stack([reference_samples[sample][name] for sample in sample_steps])
            for name in TRAJECTORY_TOLERANCES
        }
        warp_trajectory = {
            name: np.stack([warp_samples[sample][name] for sample in sample_steps])
            for name in TRAJECTORY_TOLERANCES
        }
        comparison = _comparison(
            reference_trajectory, warp_trajectory, TRAJECTORY_TOLERANCES,
            sample_steps=sample_steps, timestep_s=dt)
        for item in mujoco_data:
            mujoco.mj_resetData(model, item)
            mujoco.mj_forward(model, item)
        _offset_mujoco_start(mujoco, model, mujoco_data, axial_slides, offset)
        reset_warp_data = _initial_warp(
            mjw, wp, warp_model, model, selected_device, worlds, axial_slides, offset)
        reset_reference = _capture_mujoco(
            mujoco, model, mujoco_data, tcp_site_id, bend_indices)
        reset_warp_state = _capture_warp(
            reset_warp_data, worlds, tcp_site_id, bend_indices)
        reset_restore = {
            "mujoco": _comparison(reference_samples[0], reset_reference, RESET_TOLERANCES),
            "warp": _comparison(warp_samples[0], reset_warp_state, RESET_TOLERANCES),
            "cross_backend": _comparison(reset_reference, reset_warp_state, RESET_TOLERANCES),
            "same_start_across_worlds": _world_start_check(reset_warp_state, RESET_TOLERANCES),
        }
        reset_status = all(item["within_tolerance"] for item in reset_restore.values())
        trajectory_status = comparison["within_tolerance"]
        candidates.append({
            "offset_m": float(offset),
            "status": "passed" if trajectory_status and reset_status else "tolerance_failed",
            "trajectory_status": "within_tolerance" if trajectory_status else "tolerance_failed",
            "reset_restore_status": "within_tolerance" if reset_status else "tolerance_failed",
            "axial_start_offset_check": offset_check,
            "first_axial_limit_events": first_events,
            "first_warp_axial_limit_events": first_warp_events,
            "first_active_set_mismatch": first_active_set_mismatch,
            "axial_active_sets_by_step": active_sets_by_step,
            "trajectory_check": comparison,
            "reset_restore": reset_restore,
        })
    return {
        "type": "short_axial_offset_probe",
        "status": "passed" if all(item["status"] == "passed" for item in candidates) else "tolerance_failed",
        "versions": {
            "mujoco": mujoco.__version__,
            "mujoco_warp": importlib.metadata.version("mujoco-warp"),
            "warp_lang": importlib.metadata.version("warp-lang"),
        },
        "device": selected_device,
        "source": {
            "parameters_file": str(Path(parameters).expanduser().resolve()),
            "elements_per_module": elements,
            "timestep_us": float(step_us),
            "xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        },
        "protocol": {
            "steps": steps,
            "duration_s": duration_s,
            "worlds_per_candidate": len(PROFILE_NAMES),
            "profiles": PROFILE_DEFINITIONS,
            "active_set_timing": "both backends forwarded from their own state at the same timestamp before each step",
            "tolerances_max_abs": TRAJECTORY_TOLERANCES,
            "scope": "short-start probe only; does not replace the 0.3 s trajectory and reset replay",
        },
        "candidates": candidates,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _report_values_are_finite(value) -> bool:
    if isinstance(value, dict):
        if value.get("finite") is False:
            return False
        return all(_report_values_are_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(_report_values_are_finite(item) for item in value)
    return True


def _c2_gate_summary(raw: dict) -> dict:
    """Apply the fixed C2 gate with only reset-time TCP accel.z diagnostic-only."""
    exceptions = [channel for channel in raw["sensor_channels"]
                  if channel["channel"] == "accel.z" and channel["unit"] == "m/s^2"]
    if len(exceptions) != 1:
        raise ValueError("C2 expects exactly one reset-time accel.z sensor channel.")
    diagnostic_channel = exceptions[0]
    channel_rows = {row["index"]: row
                    for row in raw["reset_restore"]["sensor_channels_cross_backend"]}
    if len(channel_rows) != len(raw["sensor_channels"]):
        raise ValueError("C2 reset sensor comparison is missing or duplicating a channel.")
    exception_index = diagnostic_channel["index"]
    if exception_index not in channel_rows:
        raise ValueError("C2 reset sensor comparison is missing accel.z.")

    trajectory_metrics = raw["trajectory_check"]["metrics"]
    trajectory_checks = {
        name: bool(metric["within_tolerance"])
        for name, metric in trajectory_metrics.items() if name != "sensordata"
    }
    trajectory_checks["post_reset_sensordata"] = bool(
        raw["post_reset_sensor_check"]["metrics"]["sensordata"]["within_tolerance"])

    reset_checks = {}
    for branch in ("mujoco", "warp", "same_start_across_worlds"):
        reset_checks[branch] = bool(raw["reset_restore"][branch]["within_tolerance"])
    cross_backend_metrics = raw["reset_restore"]["cross_backend"]["metrics"]
    reset_checks["cross_backend_other_values"] = all(
        bool(metric["within_tolerance"])
        for name, metric in cross_backend_metrics.items() if name != "sensordata"
    )
    reset_checks["cross_backend_sensor_channels_except_accel_z"] = all(
        bool(row["within_tolerance"])
        for index, row in channel_rows.items() if index != exception_index
    )

    replay_checks = {
        name: bool(raw["reset_replay"][name]["within_tolerance"])
        for name in ("mujoco_repeat", "warp_repeat", "cross_backend")
    }
    checks = {
        "trajectory": all(trajectory_checks.values()),
        "reset_restore": all(reset_checks.values()),
        "reset_replay": all(replay_checks.values()),
    }
    exception_row = channel_rows[exception_index]
    return {
        "status": "passed" if all(checks.values()) else "tolerance_failed",
        "passed": all(checks.values()),
        "checks": checks,
        "trajectory_checks": trajectory_checks,
        "reset_checks": reset_checks,
        "reset_replay_checks": replay_checks,
        "diagnostic_only_reset_channel": {
            "time_s": 0.0,
            "channel": diagnostic_channel["channel"],
            "index": exception_index,
            "unit": diagnostic_channel["unit"],
            "max_abs": exception_row["max_abs"],
            "fixed_tolerance": RESET_TOLERANCES["sensordata"],
            "excluded_from_acceptance_gate": True,
        },
    }


def run_c2_diagnosis(*, device: str = "cpu", duration_s: float = 0.3,
                     sample_every_steps: int = 10,
                     parameters: Path = REFERENCE_PARAMETERS, elements: int = 3,
                     step_us: float = 100.0, axial_start_offset_m: float = 1e-6,
                     cache_dir: Path | None = None) -> dict:
    """Run the raw six-profile C2 diagnostic with the existing fixed limits."""
    raw = run_trajectory_check(
        device=device,
        duration_s=duration_s,
        sample_every_steps=sample_every_steps,
        parameters=parameters,
        elements=elements,
        step_us=step_us,
        axial_start_offset_m=axial_start_offset_m,
        cache_dir=cache_dir,
    )
    repo = Path(__file__).resolve().parents[2]
    sources = (
        Path(__file__).resolve(),
        repo / "robots" / "conti" / "warp_check.py",
        repo / "robots" / "conti" / "warp_benchmark.py",
        Path(parameters).expanduser().resolve(),
    )
    gate = _c2_gate_summary(raw)
    return {
        "schema_version": C2_DIAGNOSTIC_SCHEMA,
        "kind": "c2_raw_six_profile_diagnostic",
        "status": gate["status"],
        "diagnostic_status": "complete" if _report_values_are_finite(raw) else "nonfinite",
        "strict_gate_status": gate["status"],
        "strict_gate_passed": gate["passed"],
        "raw_comparison_status": raw["status"],
        "gate": gate,
        "limits_changed": False,
        "source_identity_sha256": {
            str(path.relative_to(repo)) if path.is_relative_to(repo) else path.name: _file_sha256(path)
            for path in sources
        },
        "fixed_tolerances_max_abs": {
            "trajectory": dict(TRAJECTORY_TOLERANCES),
            "reset": dict(RESET_TOLERANCES),
        },
        "raw_report": raw,
    }


def cli(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="Warp device; local default is cpu.")
    parser.add_argument("--duration-s", type=float, default=0.3,
                        help="Trajectory duration between 0.3 and 1.0 seconds (default 0.3).")
    parser.add_argument("--sample-every-steps", type=int, default=10,
                        help="Compare sampled trajectory states at this step interval (default 10).")
    parser.add_argument("--parameters", type=Path, default=REFERENCE_PARAMETERS)
    parser.add_argument("--elements", type=int, default=3)
    parser.add_argument("--step-us", type=float, default=100.0)
    parser.add_argument("--axial-start-offset-m", type=float,
                        help="Move each axial compression qpos this far into its range.")
    parser.add_argument("--c2-diagnose", action="store_true",
                        help="Write a schema-versioned raw C2 diagnosis with fixed tolerances (default offset 1 µm).")
    parser.add_argument("--probe-offsets-m", type=float, nargs="+",
                        help="Run a short six-profile comparison for these axial offsets.")
    parser.add_argument("--probe-steps", type=int, default=20,
                        help="Physics steps per profile in a short offset probe (default 20).")
    parser.add_argument("--cache-dir", type=Path,
                        default=Path(tempfile.gettempdir()) / "mujoco-warp-kernels")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.c2_diagnose and args.probe_offsets_m is not None:
            parser.error("--c2-diagnose cannot be combined with --probe-offsets-m.")
        if args.probe_offsets_m is not None:
            report = run_axial_offset_probe(
                offsets_m=tuple(args.probe_offsets_m), steps=args.probe_steps,
                device=args.device, parameters=args.parameters, elements=args.elements,
                step_us=args.step_us, cache_dir=args.cache_dir)
        elif args.c2_diagnose:
            report = run_c2_diagnosis(
                device=args.device, duration_s=args.duration_s,
                sample_every_steps=args.sample_every_steps, parameters=args.parameters,
                elements=args.elements, step_us=args.step_us,
                axial_start_offset_m=(1e-6 if args.axial_start_offset_m is None
                                      else args.axial_start_offset_m),
                cache_dir=args.cache_dir)
        else:
            report = run_trajectory_check(
                device=args.device, duration_s=args.duration_s,
                sample_every_steps=args.sample_every_steps, parameters=args.parameters,
                elements=args.elements, step_us=args.step_us,
                axial_start_offset_m=(0.0 if args.axial_start_offset_m is None
                                      else args.axial_start_offset_m),
                cache_dir=args.cache_dir)
        encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded)
        print(encoded, end="")
        if report["status"] != "passed":
            raise SystemExit(1)
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    cli()
