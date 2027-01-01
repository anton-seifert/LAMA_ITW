"""Run cold, simulation-only Conti sweeps and fit one combined workspace."""

import argparse
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import platform
from pathlib import Path
import time

import mujoco
import numpy as np

from robots.conti import workspace_hull
from robots.conti.sweep_area import FOUR_AREA_STEPS, finalists, select_verified, short_trials
from robots.conti.sweep_blocks import SweepBlocks, build_kernel
from robots.conti.sweep_calibration import calibrate, load_hull, radial_scales
from robots.conti.sweep_height import search_local_axial, search_native
from robots.conti.sweep_model import MODEL_NAMES, SweepModel
from robots.conti.sweep_search import Search, occupied
from robots.conti.sweep_trace import adaptive_trace, base_plans


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _base(job):
    variant, kernel, name, commands, hull = job
    sim = SweepModel(variant)
    return name, adaptive_trace(sim, SweepBlocks(sim, kernel), commands, hull)


def _branch(job, cap_depth=None):
    variant, kernel, name, trace, caps, planes, objective, reference = job
    sim = SweepModel(variant)
    search = Search(sim, SweepBlocks(sim, kernel), trace, caps, planes)
    if objective == "area":
        candidate = search.area(reference)
    elif sim.profile is None:
        candidate = search_native(search, cap_depth)
    else:
        candidate = search_local_axial(name, search)
    return name, candidate


def _area_short(job):
    variant, kernel, name, trace, caps, planes, reference, budget = job
    sim = SweepModel(variant)
    search = Search(sim, SweepBlocks(sim, kernel), trace, caps, planes)
    return name, short_trials(search, reference, budget)


def _area_full(job):
    variant, kernel, name, trace, caps, planes, pulses = job
    sim = SweepModel(variant)
    search = Search(sim, SweepBlocks(sim, kernel), trace, caps, planes)
    return name, [search.replay(pulse, 7) for pulse in pulses]


def _four_area(batch, jobs, base):
    quotient, remainder = divmod(FOUR_AREA_STEPS, len(jobs))
    lanes = dict(batch(_area_short, [(*job, base, quotient + (index < remainder))
                                    for index, job in enumerate(jobs)]))
    choices = finalists(lanes, base)
    by_name = {job[2]: job for job in jobs}
    full = dict(batch(_area_full, [(*by_name[name], [row.pulse for row in rows])
                                  for name, rows in choices.items()]))
    coverage = base.union(*(occupied(candidate.tcp_m) for lane in full.values()
                            for candidate in lane if candidate.valid))
    missing = [name for name, lane in full.items() if not any(row.valid for row in lane)]
    eligible = [(name, row) for name in (missing or list(lanes)) for row in lanes[name]
                if row not in choices[name]]
    if eligible:
        if missing:
            name, reserve = min(eligible, key=lambda item: (item[1].peak_deg, -item[1].minimum_mm))
        else:
            name, reserve = max(eligible, key=lambda item: len(item[1].cells - coverage))
        _, extra = batch(_area_full, [(*by_name[name], [reserve.pulse])])[0]
        full[name].extend(extra)
    return select_verified(base, full)


def _verify(job):
    variant, kernel, name, trace, caps, planes, candidates, commands = job
    _, replayed_base = _base((variant, kernel, name, commands, planes))
    np.testing.assert_array_equal(replayed_base.tcp_m, trace.tcp_m)
    np.testing.assert_array_equal(replayed_base.angles_deg, trace.angles_deg)
    sim = SweepModel(variant)
    search = Search(sim, SweepBlocks(sim, kernel), replayed_base, caps, planes)
    for candidate in candidates:
        pulse = candidate.pulse
        limits = radial_scales(np.asarray([pulse.preload_nm, pulse.drive_nm]), planes)
        if np.any(limits < 1 - 1e-10):
            raise RuntimeError(f"{name}: continuation leaves the calibrated load hull")
        replay = search.replay(pulse, 7, independent=True)
        if not replay.valid:
            raise RuntimeError(f"{name}: continuation failed independent replay")
        np.testing.assert_array_equal(replay.tcp_m, candidate.tcp_m)
        np.testing.assert_array_equal(replay.angles_deg, candidate.angles_deg)
    return name


def _record(path, xyz, angles, **arrays):
    np.savez_compressed(path, tcp_relative_m=xyz, module_angles_deg=angles, **arrays)
    return dict(file=path.name, sha256=_digest(path), samples=len(xyz),
                min_z_mm=float(xyz[:, 2].min()) * 1e3,
                peak_angle_sum_deg=float(angles.sum(axis=1).max()))


def _compare(reference, fitted, raster, contour):
    def metrics(current, expected):
        a, b = set(map(tuple, current)), set(map(tuple, expected))
        return dict(iou=len(a & b) / len(a | b), added=len(a - b), missing=len(b - a))

    with np.load(reference) as archived:
        workspace = metrics(fitted["workspace_cells"], archived["workspace_cells"])
        workspace["volume_relative_error"] = (
            (len(fitted["workspace_cells"]) - len(archived["workspace_cells"]))
            / len(archived["workspace_cells"])
        )
        direct = metrics(sorted(raster), archived["raster_cells"])

    differences = {}
    if contour is not None:
        old = json.loads(contour.read_text())["variants"]["Neu kombiniert"]
        for key in ("inner_mm", "outer_mm"):
            new_values = np.asarray(fitted["polar"][key], dtype=float)
            old_values = np.asarray(old[key], dtype=float)
            overlap = np.isfinite(new_values) & np.isfinite(old_values)
            differences[key] = dict(
                max_abs_mm=float(np.abs(new_values[overlap] - old_values[overlap]).max())
                if overlap.any() else None,
                angular_support_difference=int(np.count_nonzero(
                    np.isfinite(new_values) ^ np.isfinite(old_values))),
            )
    passes = dict(
        volume=abs(workspace["volume_relative_error"]) <= .01,
        workspace_iou=workspace["iou"] >= .98,
        contours=all(row["max_abs_mm"] is not None and row["max_abs_mm"] <= 5
                     and row["angular_support_difference"] == 0
                     for row in differences.values()) if differences else None,
    )
    return dict(workspace=workspace, direct_raster=direct, contours=differences, passes=passes)


def run(variant, output, workers, reference=None, reference_contours=None):
    started = time.perf_counter()
    output.mkdir(parents=True)
    wall = {}

    def time_phase(name, function, *args):
        start = time.perf_counter()
        print(f"START {variant} {name}", flush=True)
        result = function(*args)
        wall[name] = time.perf_counter() - start
        print(f"END {variant} {name} {wall[name]:.3f} s", flush=True)
        return result

    sim = SweepModel(variant)
    kernel = time_phase("compile", build_kernel, output)
    calibration = time_phase("calibration", calibrate, variant, kernel, workers)
    (output / "calibration.json").write_text(json.dumps(calibration, indent=2, allow_nan=False))
    caps = np.asarray([row["cap_nm"] for row in calibration["patterns"]])
    cap_depth = np.asarray([
        min(case["minimum_mm"] for case in row["cases"] if case["passed"] and
            case["amplitude_nm"] * max(row["weights"]) == max(row["cap_nm"]))
        for row in calibration["patterns"]
    ])
    hull = load_hull(caps)
    plans = [(name, command) for name, command, _ in base_plans(sim)]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        def batch(function, jobs):
            return list(pool.map(function, jobs))

        traces = time_phase("base", batch, _base,
                            [(variant, kernel, name, commands, hull) for name, commands in plans])
        base_raster = frozenset().union(*(occupied(trace.tcp_m) for _, trace in traces))
        jobs = [(variant, kernel, name, trace, caps, hull) for name, trace in traces]
        heights = dict(time_phase("height", batch, partial(_branch, cap_depth=cap_depth),
                                  [(*job, "height", base_raster) for job in jobs]))
        if sim.profile is None:
            areas = dict(time_phase("area", batch, _branch,
                                    [(*job, "area", base_raster) for job in jobs]))
        else:
            areas = time_phase("area", _four_area, batch, jobs, base_raster)
        verified = time_phase("verify", batch, _verify, [
            (variant, kernel, name, trace, caps, hull, (heights[name], areas[name]), commands)
            for (name, trace), (_, commands) in zip(traces, plans, strict=True)
        ])

    arrays = [trace.tcp_m for _, trace in traces]
    height_arrays = [candidate.tcp_m for candidate in heights.values()]
    area_arrays = [candidate.tcp_m for candidate in areas.values()]
    height_raster = base_raster.union(*(occupied(xyz) for xyz in height_arrays))
    area_raster = base_raster.union(*(occupied(xyz) for xyz in area_arrays))
    points = arrays + height_arrays + area_arrays
    raster = frozenset().union(*(occupied(xyz) for xyz in points))
    assert raster == height_raster | area_raster
    radius = round(sim.length_m, 10)
    fitted = time_phase("fit", workspace_hull.derive, points, .01, radius,
                        round(sim.length_m, 12) * 1000)
    np.savez_compressed(output / "workspace.npz", raster_cells=np.asarray(sorted(raster)),
                        height_raster_cells=np.asarray(sorted(height_raster)),
                        area_raster_cells=np.asarray(sorted(area_raster)),
                        **{key: np.asarray(cells) for key, cells in fitted.items()
                           if key.endswith("_cells")})
    contours = {key: [float(value) if np.isfinite(value) else None for value in values]
                for key, values in fitted["polar"].items() if key in ("inner_mm", "outer_mm", "counts")}
    (output / "contours.json").write_text(json.dumps(contours, indent=2, allow_nan=False))
    rows = {}
    for name, trace in traces:
        rows[name] = {"base": _record(output / f"{name}-base.npz", trace.tcp_m,
                                      trace.angles_deg, commands_nm=trace.commands_nm)}
        for objective, candidate in (("height", heights[name]), ("area", areas[name])):
            row = _record(output / f"{name}-{objective}.npz", candidate.tcp_m, candidate.angles_deg)
            rows[name][objective] = dict(row, pulse=asdict(candidate.pulse))
    report = dict(variant=variant, model_sha256=sim.model_sha256(),
                  kernel_sha256=_digest(kernel), calibration_sha256=_digest(output / "calibration.json"),
                  software=dict(mujoco=mujoco.__version__, numpy=np.__version__, python=platform.python_version()),
                  constraints=dict(minimum_height_mm=2, angle_sum_limit_deg=180),
                  model=dict(modules=len(sim.boundaries) - 1, length_m=sim.length_m,
                             physics_s=sim.dt, control_s=sim.control_steps * sim.dt,
                             control_bounds_nm=sim.control_bounds.tolist(),
                             force_bounds_nm=sim.force_bounds.tolist()),
                  wall_s=wall, workers=workers,
                  rz_cells=len(raster), workspace_voxels=len(fitted["workspace_cells"]),
                  minimum_mm=min(float(xyz[:, 2].min()) for xyz in points) * 1e3,
                  verified=verified, traces=rows)
    if reference is not None:
        report["reference_comparison"] = _compare(reference, fitted, raster, reference_contours)
    report["total_wall_s"] = time.perf_counter() - started
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODEL_NAMES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-contours", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.reference_contours and not args.reference:
        parser.error("--reference-contours requires --reference")
    run(args.model, args.output, args.workers, args.reference, args.reference_contours)


if __name__ == "__main__":
    cli()
