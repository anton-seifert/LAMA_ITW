"""V3.1: direkte XZ-Messung, Faltung, Ringabbildung und polare Hülle."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_variable] = "1"

import mujoco
import numpy as np

from robots.conti import sweep_v3

VERSION = "3.1"
DEFAULT_SOURCE = Path("logs/conti/workspaces/4947a9680f606c169c20")
DEFAULT_V3 = Path("logs/conti/experiments/sweep-v3-20261227-1620")
PRELOADS = (0.0, .0025, .005, .0075, .01, .015, .02, .03, .04, .05, .075,
            .10, .125, .15, .20, .30, .40, .50, .65, .80, 1.0)
CONTROL_DT_S = .01
AZIMUTH_STEP_DEG = 1.0
MAX_ENVELOPE_PAD_MM = 30.0
MIN_FREE_BYTES = 1_000_000_000
POLL_S = 60


def pair_commands(passive, active_common, difference):
    """Return M1,M3 with signed normalized difference and independent common pull.

    `min(M1,M3) = active_common * (1 - abs(difference))`. The passive pair
    M2=M4 is independent, so the active pair can have its own common tension.
    """
    passive = float(passive)
    active_common = float(active_common)
    difference = float(difference)
    if not (0 <= passive <= 1 and 0 <= active_common <= 1 and -1 <= difference <= 1):
        raise ValueError("Motor fractions must be in [0,1] and difference in [-1,1].")
    low = active_common * (1 - abs(difference))
    high = low + abs(difference)
    return (high, low) if difference >= 0 else (low, high)


def target(passive, active_common, difference, limit):
    m1, m3 = pair_commands(passive, active_common, difference)
    return np.array([m1, passive, m3, passive], dtype=float) * limit


def _append_ramp(chunks, previous, current, ticks):
    current = np.asarray(current, dtype=float)
    if ticks <= 0:
        chunks.append(current[None, :])
    else:
        chunks.append(np.linspace(previous, current, ticks + 1, dtype=float)[1:])
    return current


def triangle_commands(limit, *, speed="slow", coupling="shared", levels=PRELOADS):
    """Continuous triangular signed-difference sweeps for every M2=M4 preload."""
    if speed not in {"slow", "fast"} or coupling not in {"shared", "independent"}:
        raise ValueError("Expected slow/fast speed and shared/independent coupling.")
    levels = tuple(map(float, levels))
    if not levels or any(not 0 <= p <= 1 for p in levels):
        raise ValueError("Preloads must be within [0,1].")
    half_ticks = 150 if speed == "slow" else 25
    change_ticks = 25 if speed == "slow" else 10
    d_forward = np.linspace(-1.0, 1.0, half_ticks + 1)
    d_backward = np.linspace(1.0, -1.0, half_ticks + 1)[1:]
    differences = np.r_[d_forward, d_backward]
    previous = np.zeros(4)
    chunks = [previous[None, :]]
    for i, passive in enumerate(levels):
        if coupling == "shared":
            active_common = passive
        else:
            active_common = levels[(i + 1) % len(levels)]
        start = target(passive, active_common, -1.0, limit)
        if i == 0:
            previous = _append_ramp(chunks, previous, start, change_ticks)
        else:
            previous = _append_ramp(chunks, previous, start, change_ticks)
        for difference in differences[1:]:
            previous = _append_ramp(chunks, previous,
                                    target(passive, active_common, difference, limit), 1)
    return np.vstack(chunks).astype(np.float32)


def random_commands(limit, *, seed=20261227, targets=96):
    """Deterministic random feasible motor combinations with log-spaced ramp times."""
    rng = np.random.default_rng(seed)
    levels = np.asarray(PRELOADS)
    previous = np.zeros(4)
    chunks = [previous[None, :]]
    ramps = []
    common_pairs = []
    for _ in range(targets):
        passive = float(rng.choice(levels))
        active_common = float(rng.choice(levels))
        difference = float(rng.uniform(-1.0, 1.0))
        current = target(passive, active_common, difference, limit)
        ramp_s = float(np.exp(rng.uniform(np.log(.08), np.log(1.8))))
        ticks = max(1, int(round(ramp_s / CONTROL_DT_S)))
        previous = _append_ramp(chunks, previous, current, ticks)
        ramps.append(ticks * CONTROL_DT_S)
        common_pairs.append([passive, active_common, difference])
    return np.vstack(chunks).astype(np.float32), ramps, common_pairs


def plan(limit, *, smoke=False, seed=20261227):
    levels = (0.0, .02, .1, .5, 1.0) if smoke else PRELOADS
    paths = []
    for speed in ("slow", "fast"):
        for coupling in ("shared", "independent"):
            paths.append((f"{speed}_{coupling}", "slow" if speed == "slow" else "fast",
                          triangle_commands(limit, speed=speed, coupling=coupling, levels=levels),
                          dict(speed=speed, coupling=coupling, preloads=list(levels))))
    random, ramps, pairs = random_commands(limit, seed=seed, targets=24 if smoke else 96)
    paths.append(("random_2d", "random", random,
                  dict(seed=seed, ramp_s=ramps, parameter_triples=pairs)))
    return paths


def _mem_available_bytes():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return math.inf
    return math.inf


def _wait_for_memory(minimum, poll_s):
    paused = False
    while _mem_available_bytes() < minimum:
        if not paused:
            print(f"[V3.1] RAM-Wächter wartet · {_mem_available_bytes()/1e9:.2f} GB frei", flush=True)
            paused = True
        time.sleep(poll_s)
    return paused


def _atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def _atomic_npz(path, **arrays):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure_trace(model, path, commands, *, min_free_bytes=MIN_FREE_BYTES, poll_s=POLL_S):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    physics_dt = float(model.opt.timestep)
    stride = round(CONTROL_DT_S / physics_dt)
    if stride < 1 or not np.isclose(stride * physics_dt, CONTROL_DT_S):
        raise ValueError("Control period must be an integer physics stride.")
    tcp = np.empty((len(commands) * stride + 1, 3), dtype=np.float32)
    tip = data.site("tcp").xpos
    start = time.monotonic()
    paused_s, pause_count, index = 0.0, 0, 0
    for control_i, command in enumerate(commands):
        data.ctrl[:] = command
        if control_i % 100 == 0:
            before = time.monotonic()
            if _wait_for_memory(min_free_bytes, poll_s):
                paused_s += time.monotonic() - before
                pause_count += 1
        for _ in range(stride):
            tcp[index] = tip
            index += 1
            mujoco.mj_step(model, data)
        if control_i % 100 == 0 and (data.warning.number.any() or not np.isfinite(data.qpos).all()):
            raise FloatingPointError(f"MuJoCo warning or invalid state at control step {control_i}.")
    mujoco.mj_forward(model, data)
    tcp[-1] = tip
    if data.warning.number.any() or not np.isfinite(tcp).all():
        raise FloatingPointError("MuJoCo warning or non-finite TCP trace.")
    return dict(tcp=tcp, physics_dt=np.float64(physics_dt), control_dt=np.float64(CONTROL_DT_S),
                ctrl=np.asarray(commands, dtype=np.float32),
                elapsed_s=float(time.monotonic() - start), paused_s=float(paused_s),
                ram_pauses=int(pause_count))


def run(folder, source, v3_folder, *, smoke=False, resume=False, seed=20261227,
        min_free_bytes=MIN_FREE_BYTES, poll_s=POLL_S):
    folder, source, v3_folder = Path(folder), Path(source).resolve(), Path(v3_folder).resolve()
    source_xml = source / "robot.xml"
    v3_analysis_path = v3_folder / "analysis.json"
    if not source_xml.is_file() or not v3_analysis_path.is_file():
        raise FileNotFoundError("Expected the V2 robot.xml and completed V3 analysis.json.")
    manifest_path = folder / "sweep.json"
    if folder.exists() and not resume:
        raise FileExistsError(f"Use a new V3.1 folder or pass --resume: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if not resume or manifest.get("version") != VERSION or manifest.get("model_sha256") != _sha(source_xml):
            raise ValueError("Existing V3.1 output needs --resume and the same model.")
    else:
        shutil.copyfile(source_xml, folder / "robot.xml")
        model = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))
        jobs = plan(float(model.actuator_ctrlrange[0, 1]), smoke=smoke, seed=seed)
        v3_data = json.loads(v3_analysis_path.read_text())
        manifest = dict(version=VERSION, status="running", started_at=datetime.now(timezone.utc).isoformat(),
                        source=str(source), v3_source=str(v3_folder), model_sha256=_sha(source_xml),
                        v3_analysis_sha256=_sha(v3_analysis_path), physics_dt_s=float(model.opt.timestep),
                        control_dt_s=CONTROL_DT_S, edge_m=.01, radius_m=float(v3_data["radius_m"]),
                        passive_pair="M2=M4", active_pair="M1/M3", seed=seed, smoke=smoke,
                        preloads=list(jobs[0][3]["preloads"]),
                        max_envelope_pad_mm=MAX_ENVELOPE_PAD_MM,
                        jobs=[dict(name=n, category=c, control_steps=len(u), parameters=par)
                              for n, c, u, par in jobs], traces=[], pauses=0,
                        memory_floor_bytes=min_free_bytes)
        _atomic_json(manifest_path, manifest)
    if manifest.get("smoke") != smoke:
        raise ValueError("Resume must match the initial smoke/full run.")
    model = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))
    jobs = {name: (category, commands, parameters) for name, category, commands, parameters in
            plan(float(model.actuator_ctrlrange[0, 1]), smoke=smoke, seed=seed)}
    completed = {record["name"] for record in manifest.get("traces", [])}
    try:
        os.nice(15)
    except (AttributeError, OSError):
        pass
    for name, (category, commands, parameters) in jobs.items():
        destination = folder / f"{name}.npz"
        if name in completed and destination.is_file():
            continue
        print(f"[V3.1] Start {name} · {len(commands):,} Kontrollschritte", flush=True)
        measured = measure_trace(model, destination, commands,
                                 min_free_bytes=min_free_bytes, poll_s=poll_s)
        _atomic_npz(destination, tcp=measured["tcp"], physics_dt=measured["physics_dt"],
                    control_dt=measured["control_dt"], ctrl=measured["ctrl"])
        record = dict(name=name, category=category, file=destination.name,
                      control_steps=len(commands), tcp_samples=len(measured["tcp"]),
                      simulated_s=len(commands) * CONTROL_DT_S,
                      elapsed_s=measured["elapsed_s"], paused_s=measured["paused_s"],
                      ram_pauses=measured["ram_pauses"], parameters=parameters)
        manifest["traces"] = [r for r in manifest.get("traces", []) if r["name"] != name] + [record]
        manifest["pauses"] += measured["ram_pauses"]
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(manifest_path, manifest)
        print(f"[V3.1] Fertig {name} · {record['elapsed_s']:.1f} s", flush=True)
    manifest["status"] = "measured"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(manifest_path, manifest)
    return manifest


def _xz_cells(points, edge, *, fold=False, side=None, upper_only=False):
    points = np.asarray(points)
    valid = np.isfinite(points).all(axis=1)
    if upper_only:
        valid &= points[:, 2] >= 0
    if side == "positive":
        valid &= points[:, 0] >= 0
    elif side == "negative":
        valid &= points[:, 0] < 0
    x, z = points[valid, 0], points[valid, 2]
    if fold:
        x = np.abs(x)
    cells = np.column_stack((np.floor(x / edge).astype(int), np.floor(z / edge).astype(int)))
    return set(map(tuple, np.unique(cells, axis=0).tolist()))


def _ring_profile(points, edge, radius, *, side=None):
    points = np.asarray(points)
    mask = (points[:, 2] >= 0) & (np.sum(points * points, axis=1) <= radius * radius)
    if side == "positive":
        mask &= points[:, 0] >= 0
    elif side == "negative":
        mask &= points[:, 0] < 0
    radial = np.hypot(points[mask, 0], points[mask, 1])
    vertical = points[mask, 2]
    pairs = np.column_stack((np.floor(radial / edge).astype(int),
                             np.floor(vertical / edge).astype(int)))
    return set(map(tuple, np.unique(pairs, axis=0).tolist()))


def _polar_bounds(points_iter, radius, *, edge=None):
    lower = np.full(90, np.inf, dtype=float)
    upper = np.full(90, -np.inf, dtype=float)
    count = np.zeros(90, dtype=np.int64)
    for points in points_iter:
        points = np.asarray(points)
        mask = (points[:, 2] >= 0) & (np.sum(points * points, axis=1) <= radius * radius)
        points = points[mask]
        if not len(points):
            continue
        radial = np.hypot(points[:, 0], points[:, 1])
        polar = np.floor(np.degrees(np.arctan2(radial, np.maximum(points[:, 2], 0)))
                         ).astype(int)
        polar = np.clip(polar, 0, 89)
        distance = np.hypot(radial, points[:, 2])
        np.minimum.at(lower, polar, distance)
        np.maximum.at(upper, polar, distance)
        np.add.at(count, polar, 1)
    return lower, upper, count


def _rotate_profile(profile, edge, radius):
    n = int(np.ceil(radius / edge))
    xy_centers = (np.arange(-n, n) + .5) * edge
    xx, yy = np.meshgrid(xy_centers, xy_centers, indexing="ij")
    rxy = np.hypot(xx, yy)
    radial_bins = np.floor(rxy / edge).astype(int)
    cells = set()
    profile_mask = np.zeros((n, n), dtype=bool)
    for rb, zb in profile:
        if 0 <= rb < n and 0 <= zb < n:
            profile_mask[rb, zb] = True
    for zb in range(n):
        z = (zb + .5) * edge
        inside = rxy * rxy + z * z <= radius * radius
        mask = inside & profile_mask[np.clip(radial_bins, 0, n - 1), zb]
        indices = np.argwhere(mask) - n
        cells.update((int(ix), int(iy), zb) for ix, iy in indices)
    return cells


def _polar_envelope(lower, upper, counts, edge, radius, max_pad_mm=MAX_ENVELOPE_PAD_MM):
    """Return measured polar contours and center-rule cells with bounded padding."""
    n = int(np.ceil(radius / edge))
    xy_centers = (np.arange(-n, n) + .5) * edge
    xx, yy = np.meshgrid(xy_centers, xy_centers, indexing="ij")
    rxy = np.hypot(xx, yy)
    zcenters = (np.arange(n) + .5) * edge
    cells = []
    base = set()
    for zb, z in enumerate(zcenters):
        dist = np.hypot(rxy, z)
        angle = np.clip(np.floor(np.degrees(np.arctan2(rxy, z))).astype(int), 0, 89)
        valid_bin = counts[angle] > 0
        required_pad = np.maximum(lower[angle] - dist, dist - upper[angle])
        required_pad = np.maximum(required_pad, 0.0) * 1000
        allowed = valid_bin & (dist <= radius) & (required_pad <= max_pad_mm + 1e-8)
        for ix, iy in np.argwhere(allowed):
            pad = float(required_pad[ix, iy])
            key = (int(ix - n), int(iy - n), int(zb))
            cells.append([*key, round(pad, 4)])
            if pad <= 1e-6:
                base.add(key)
    contour = []
    for angle in range(90):
        if counts[angle]:
            theta = np.radians(angle + .5)
            contour.append(dict(angle_deg=angle + .5, count=int(counts[angle]),
                                inner_mm=float(lower[angle] * 1000),
                                outer_mm=float(upper[angle] * 1000),
                                inner_x_mm=float(lower[angle] * np.sin(theta) * 1000),
                                inner_z_mm=float(lower[angle] * np.cos(theta) * 1000),
                                outer_x_mm=float(upper[angle] * np.sin(theta) * 1000),
                                outer_z_mm=float(upper[angle] * np.cos(theta) * 1000)))
    return base, cells, contour


def _polar_xz_envelope(lower, upper, counts, edge, radius,
                       max_pad_mm=MAX_ENVELOPE_PAD_MM, *, folded=False):
    """Project occupied polar bins into XZ center cells, retaining their pad."""
    n = int(np.ceil(radius / edge))
    x_bins = np.arange(0, n) if folded else np.arange(-n, n)
    x_centers = (x_bins + .5) * edge
    z_bins = np.arange(n)
    z_centers = (z_bins + .5) * edge
    xx, zz = np.meshgrid(x_centers, z_centers, indexing="ij")
    radial = np.abs(xx)
    distance = np.hypot(radial, zz)
    angle = np.clip(np.floor(np.degrees(np.arctan2(radial, zz))).astype(int), 0, 89)
    required_pad = np.maximum(lower[angle] - distance, distance - upper[angle])
    required_pad = np.maximum(required_pad, 0.0) * 1000
    allowed = (counts[angle] > 0) & (distance <= radius) & (required_pad <= max_pad_mm + 1e-8)
    cells = []
    base = set()
    for ix, iz in np.argwhere(allowed):
        pad = float(required_pad[ix, iz])
        key = (int(x_bins[ix]), int(z_bins[iz]))
        cells.append([*key, round(pad, 4)])
        if pad <= 1e-6:
            base.add(key)
    return base, cells


def _gap_diagnostic(profile):
    """Flag one-cell radial holes bracketed by directly occupied cells."""
    by_z = {}
    for radial, z in profile:
        by_z.setdefault(z, set()).add(radial)
    gaps = set()
    for z, radial in by_z.items():
        for r in radial:
            if r + 2 in radial and r + 1 not in radial:
                gaps.add((r + 1, z))
    return gaps


def _region_metrics(cells):
    gap = {(r, z) for r in range(2, 8) for z in range(42, 50)}
    observed_gap = cells & gap
    outside = {cell for cell in cells if (cell[0] + .5) * 10 >= 350 and cell[1] >= 0}
    return dict(upper_gap_total=len(gap), upper_gap_observed=len(observed_gap),
                upper_gap_missing=len(gap - observed_gap), outer_r350_cells=len(outside))


def analyze(folder):
    analysis_started = time.monotonic()
    folder = Path(folder)
    manifest = json.loads((folder / "sweep.json").read_text())
    if manifest.get("status") != "measured":
        raise ValueError("V3.1 measurement is incomplete; use --resume first.")
    edge, radius = float(manifest["edge_m"]), float(manifest["radius_m"])
    trace_by_category = {category: [] for category in ("slow", "fast", "random")}
    metrics, profiles = {}, {}
    all_points = []
    for record in manifest["traces"]:
        with np.load(folder / record["file"]) as archive:
            points = archive["tcp"].astype(np.float64, copy=False)
        all_points.append((record["category"], points))
        trace_by_category[record["category"]].append(points)
    v3_folder = Path(manifest["v3_source"])
    v3_analysis = json.loads((v3_folder / "analysis.json").read_text())
    v3_direct = {tuple(map(int, cell)) for cell in v3_analysis["profiles"]["v3_direct"]}

    categories = {key: values for key, values in trace_by_category.items()}
    categories["all"] = [points for _, points in all_points]
    cell_sets, ring_profiles, positive_rings, negative_rings = {}, {}, {}, {}
    for category, traces in categories.items():
        signed = set()
        folded = set()
        positive = set()
        negative = set()
        ring = set()
        ring_positive = set()
        ring_negative = set()
        max_y, p95_y, maximum_z, maximum_radial = [], [], -np.inf, 0.0
        polar_points = []
        for points in traces:
            signed.update(_xz_cells(points, edge))
            folded.update(_xz_cells(points, edge, fold=True))
            positive.update(_xz_cells(points, edge, fold=True, side="positive"))
            negative.update(_xz_cells(points, edge, fold=True, side="negative"))
            ring.update(_ring_profile(points, edge, radius))
            ring_positive.update(_ring_profile(points, edge, radius, side="positive"))
            ring_negative.update(_ring_profile(points, edge, radius, side="negative"))
            max_y.extend(np.abs(points[:, 1]).tolist())
            maximum_z = max(maximum_z, float(points[:, 2].max()))
            maximum_radial = max(maximum_radial, float(np.hypot(points[:, 0], points[:, 1]).max()))
            polar_points.append(points)
        cell_sets[category] = dict(signed=signed, folded=folded, positive=positive, negative=negative)
        ring_profiles[category] = ring
        positive_rings[category] = ring_positive
        negative_rings[category] = ring_negative
        mirror_add = negative - positive
        y_values = np.asarray(max_y)
        metrics[category] = dict(
            signed_cells=len(signed), folded_cells=len(folded), positive_cells=len(positive),
            negative_folded_cells=len(negative), mirror_additional_cells=len(mirror_add),
            mirror_gain_percent=100 * len(mirror_add) / len(positive) if positive else 0.0,
            side_symmetric_difference=len(positive ^ negative),
            lateral_y_p95_mm=float(np.percentile(y_values, 95)) if len(y_values) else 0.0,
            lateral_y_max_mm=float(y_values.max()) if len(y_values) else 0.0,
            max_z_mm=maximum_z * 1000 if np.isfinite(maximum_z) else 0.0,
            max_horizontal_radius_mm=maximum_radial * 1000,
            ring_profile_cells=len(ring),
            ring_positive_cells=len(ring_positive),
            ring_additional_from_negative=len(ring - ring_positive),
            **_region_metrics(folded))
        profiles[f"signed_{category}"] = [list(c) for c in sorted(signed)]
        profiles[f"folded_{category}"] = [list(c) for c in sorted(folded)]
        profiles[f"mirror_added_{category}"] = [list(c) for c in sorted(mirror_add)]
        profiles[f"ring_{category}"] = [list(c) for c in sorted(_rotate_profile(ring, edge, radius))]
        profiles[f"ring_positive_{category}"] = [list(c) for c in sorted(_rotate_profile(ring_positive, edge, radius))]

    v3_signed, v3_folded = set(), set()
    all_ring = ring_profiles["all"]
    positive_ring = positive_rings["all"]
    v31_rotated = _rotate_profile(all_ring, edge, radius)
    v31_positive_rotated = _rotate_profile(positive_ring, edge, radius)
    v31_mirror_rotated = v31_rotated - v31_positive_rotated
    def v3_point_stream():
        for name in v3_analysis["measured_traces"]:
            points, _ = sweep_v3._load_tcp(v3_folder, name)
            v3_signed.update(_xz_cells(points, edge))
            v3_folded.update(_xz_cells(points, edge, fold=True))
            yield points

    v3_lower, v3_upper, v3_counts = _polar_bounds(v3_point_stream(), radius)
    v31_lower, v31_upper, v31_counts = _polar_bounds([p for _, p in all_points], radius)
    v3_envelope, v3_envelope_pad, v3_contour = _polar_envelope(
        v3_lower, v3_upper, v3_counts, edge, radius)
    v31_envelope, v31_envelope_pad, v31_contour = _polar_envelope(
        v31_lower, v31_upper, v31_counts, edge, radius)
    v3_extra = v3_envelope - v3_direct
    v31_extra = v31_envelope - v31_rotated
    v3_xz_envelope, v3_xz_envelope_pad = _polar_xz_envelope(
        v3_lower, v3_upper, v3_counts, edge, radius)
    v31_xz_envelope, v31_xz_envelope_pad = _polar_xz_envelope(
        v31_lower, v31_upper, v31_counts, edge, radius, folded=True)
    v3_xz_extra = v3_xz_envelope - v3_signed
    v31_xz_extra = v31_xz_envelope - cell_sets["all"]["folded"]
    gap_diag = _gap_diagnostic(cell_sets["all"]["folded"])
    v31_compare = dict(
        v3_xz_signed_cells=len(v3_signed), v3_xz_folded_cells=len(v3_folded),
        v31_xz_signed_cells=len(cell_sets["all"]["signed"]),
        v31_xz_folded_cells=len(cell_sets["all"]["folded"]),
        v3_xz_envelope_cells=len(v3_xz_envelope),
        v3_xz_envelope_additional=len(v3_xz_extra),
        v31_xz_envelope_cells=len(v31_xz_envelope),
        v31_xz_envelope_additional=len(v31_xz_extra),
        measured_ring_cells=len(v31_rotated), v3_direct_cells=len(v3_direct),
        intersection_with_v3=len(v31_rotated & v3_direct),
        v3_coverage_percent=100 * len(v31_rotated & v3_direct) / len(v3_direct) if v3_direct else 0.0,
        v31_unobserved_vs_v3=len(v31_rotated - v3_direct),
        v3_cells_not_covered=len(v3_direct - v31_rotated),
        mirrored_ring_additional=len(v31_mirror_rotated))
    envelope_metrics = dict(
        v3_direct=dict(measured_angle_bins=int(np.count_nonzero(v3_counts)),
                       empty_angle_bins=int(np.count_nonzero(v3_counts == 0)),
                       zero_pad_cells=len(v3_envelope), additional_over_direct=len(v3_extra),
                       max_pad_candidates=len(v3_envelope_pad), contour=v3_contour),
        v31_folded=dict(measured_angle_bins=int(np.count_nonzero(v31_counts)),
                        empty_angle_bins=int(np.count_nonzero(v31_counts == 0)),
                        zero_pad_cells=len(v31_envelope), additional_over_ring=len(v31_extra),
                        max_pad_candidates=len(v31_envelope_pad), contour=v31_contour))
    profiles.update(v3_xz_signed=[list(c) for c in sorted(v3_signed)],
                    v3_xz_folded=[list(c) for c in sorted(v3_folded)],
                    v3_direct=[list(c) for c in sorted(v3_direct)],
                    v31_ring=[list(c) for c in sorted(v31_rotated)],
                    v31_ring_positive=[list(c) for c in sorted(v31_positive_rotated)],
                    v31_mirror_added=[list(c) for c in sorted(v31_mirror_rotated)],
                    v3_envelope=[[*c, 0.0] for c in sorted(v3_envelope)],
                    v31_envelope=[[*c, 0.0] for c in sorted(v31_envelope)],
                    v3_envelope_extra=[list(c) for c in sorted(v3_extra)],
                    v31_envelope_extra=[list(c) for c in sorted(v31_extra)],
                    v3_envelope_pad=v3_envelope_pad, v31_envelope_pad=v31_envelope_pad,
                    v3_xz_envelope_pad=v3_xz_envelope_pad,
                    v31_xz_envelope_pad=v31_xz_envelope_pad,
                    v3_xz_envelope_extra=[list(c) for c in sorted(v3_xz_extra)],
                    v31_xz_envelope_extra=[list(c) for c in sorted(v31_xz_extra)],
                    gap_diagnostic=[list(c) for c in sorted(gap_diag)])
    traces_seconds = {r["name"]: r["elapsed_s"] for r in manifest["traces"]}
    result = dict(version=VERSION, source=str(manifest["source"]), v3_source=str(v3_folder),
                  edge_m=edge, radius_m=radius, passive_pair="M2=M4", active_pair="M1/M3",
                  seed=manifest["seed"], measurements=metrics, v3_comparison=v31_compare,
                  envelope=envelope_metrics, traces=traces_seconds,
                  total_measurement_runtime_s=sum(traces_seconds.values()),
                  analysis_elapsed_s=0.0, profiles=profiles)
    result["analysis_elapsed_s"] = time.monotonic() - analysis_started
    _atomic_json(folder / "analysis.json", result)
    template = Path(__file__).with_name("sweep_v3_1_map.html").read_text()
    payload = json.dumps(result, separators=(",", ":")).replace("<", "\\u003c")
    (folder / "comparison.html").write_text(template.replace("SWEEP_V3_1_DATA", payload))
    return result


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--v3-source", type=Path, default=DEFAULT_V3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--min-free-gib", type=float, default=MIN_FREE_BYTES / 1e9)
    parser.add_argument("--poll-s", type=int, default=POLL_S)
    args = parser.parse_args()
    folder = args.out or Path("logs/conti/experiments") / (
        "sweep-v3.1-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    if args.analyze_only:
        analyze(folder)
    else:
        run(folder, args.source, args.v3_source, smoke=args.smoke, resume=args.resume,
            seed=args.seed, min_free_bytes=int(args.min_free_gib * 1e9), poll_s=args.poll_s)
        if not args.smoke:
            analyze(folder)
    print(f"[V3.1] Ergebnis · {folder / ('sweep.json' if args.smoke else 'comparison.html')}", flush=True)


if __name__ == "__main__":
    cli()
