"""Dichter, reproduzierbarer Arbeitsraum-Sweep mit Resume und Vergleichskarte."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import shutil
import time
from itertools import product

# MuJoCo is single threaded here. Keep numerical libraries from adding workers.
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_variable] = "1"

import mujoco
import numpy as np

VERSION = 3
DEFAULT_SOURCE = Path("logs/conti/workspaces/4947a9680f606c169c20")
DEFAULT_EDGE_M = 0.01
AZIMUTH_STEP_DEG = 2.5
HOLD_THRESHOLD_S = 0.1
PAUSE_AVAILABLE_BYTES = 1_000_000_000
PAUSE_POLL_S = 60


def dense_angles():
    """The first-quadrant reference planes, including both endpoints."""
    return tuple(float(x) for x in np.arange(0, 45.0001, AZIMUTH_STEP_DEG))


def _append_ramp(chunks, previous, target, ticks):
    target = np.asarray(target, dtype=float)
    chunks.append(np.linspace(previous, target, ticks + 1, dtype=float)[1:])
    return target


def plane_commands(angle_deg, limit, *, reduced=False):
    """Balance preload, differential magnitude and three ramp durations.

    The full trace spans preload 0.1..0.9, differential fractions -1..1,
    0.35/0.90/1.80 s ramps, and explicit dwell plateaus. The reduced
    version is reserved for smoke checks, never used for reported coverage.
    """
    angle = np.radians(angle_deg)
    direction = np.array([np.cos(angle), np.sin(angle), -np.cos(angle), -np.sin(angle)])
    preloads = (0.1, 0.5, 0.9) if reduced else tuple(np.arange(0.1, 1.0, 0.1))
    fractions = (0.0, 0.5, 1.0, -1.0, -0.5, 0.0)
    ramp_ticks = (35, 90, 35, 180, 35, 90)
    previous = np.zeros(4)
    chunks = [np.zeros((45, 4), dtype=float)]
    for preload in preloads:
        amplitude = min(preload, 1.0 - preload)
        for fraction, ticks in zip(fractions, ramp_ticks, strict=True):
            target = np.clip(preload + fraction * amplitude * direction, 0.0, 1.0)
            previous = _append_ramp(chunks, previous, target, ticks)
            # A 0.35 s plateau at both differential extrema.
            if abs(fraction) == 1.0:
                chunks.append(np.repeat(previous[None, :], 35, axis=0))
    previous = _append_ramp(chunks, previous, np.zeros(4), 80)
    commands = np.vstack(chunks) * limit
    if not np.isfinite(commands).all() or commands.min() < -1e-12 or commands.max() > limit + 1e-9:
        raise ValueError("Generated motor commands exceed their actuator limits.")
    return commands


def dynamic_commands(limit, *, scale_m4=1.0, rotate_deg=0):
    """Mix4 command with the selected M4 load change after step 1970."""
    rng = np.random.default_rng(413 + 4)
    values = np.vstack((list(product((0.0, 1.0), repeat=4)), rng.uniform(size=(48, 4))))
    rng.shuffle(values)
    previous = np.zeros(4)
    chunks = []
    for ticks, target in [(45, np.zeros(4)), *[(55, value) for value in values], (80, np.zeros(4))]:
        target = np.asarray(target, dtype=float)
        chunks.append(np.linspace(previous, target, ticks + 1, dtype=float)[1:])
        previous = target
    commands = np.vstack(chunks) * limit
    commands[1970:, 3] *= scale_m4
    shift = int(round(rotate_deg / 90)) % 4
    if shift:
        commands = np.roll(commands, shift, axis=1)
    return commands


def _mem_available_bytes():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return math.inf
    return math.inf


def wait_for_memory(minimum_bytes=PAUSE_AVAILABLE_BYTES, *, poll_s=PAUSE_POLL_S, on_pause=None):
    """Pause between physics blocks while system memory is under pressure."""
    paused = False
    while _mem_available_bytes() < minimum_bytes:
        if not paused:
            paused = True
            if on_pause:
                on_pause(_mem_available_bytes())
        time.sleep(poll_s)
    return paused


def trace_jobs(limit, *, smoke=False):
    """Return the immutable set of actual measurements for this experiment."""
    names = []
    angles = (0.0, 22.5) if smoke else dense_angles()
    for angle in angles:
        names.append((f"plane_{angle:g}", plane_commands(angle, limit, reduced=smoke), "dense"))
    if not smoke:
        # Independent controls outside the first-quadrant reference sector.
        for angle in (90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
            names.append((f"control_{angle:g}", plane_commands(angle, limit), "independent"))
        # M4 changes match the earlier mix4 diagnostic; rotated controls test symmetry.
        names.append(("mix4", dynamic_commands(limit), "dynamic"))
        for scale in (0.95, 0.90, 0.80, 0.60):
            names.append((f"mix4_m4_{int(scale * 100):02d}",
                          dynamic_commands(limit, scale_m4=scale), "dynamic"))
        for angle in (90, 180, 270):
            names.append((f"mix4_rot{angle}", dynamic_commands(limit, rotate_deg=angle), "dynamic"))
    return names


def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def _atomic_npz(path, **arrays):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def measure_trace(model, name, commands, folder, *, control_dt, min_free_bytes, poll_s):
    """Run one trace while periodically checking memory and save it atomically."""
    data = mujoco.MjData(model)
    physics_dt = float(model.opt.timestep)
    stride = round(control_dt / physics_dt)
    if stride < 1 or not np.isclose(stride * physics_dt, control_dt):
        raise ValueError("The sweep control period must be an integer physics stride.")
    tcp = np.empty((len(commands) * stride + 1, 3), dtype=np.float32)
    mujoco.mj_forward(model, data)
    tip = data.site("tcp").xpos
    index = 0
    start = time.monotonic()
    paused_s = 0.0
    pause_count = 0
    for control_index, target in enumerate(commands):
        data.ctrl[:] = target
        if control_index % 100 == 0:
            before = time.monotonic()
            was_paused = wait_for_memory(min_free_bytes, poll_s=poll_s,
                                         on_pause=lambda available: print(
                                             f"[Sweep V3] RAM-Wächter wartet · {available/1e9:.2f} GB verfügbar.",
                                             flush=True))
            if was_paused:
                paused_s += time.monotonic() - before
                pause_count += 1
        for _ in range(stride):
            tcp[index] = tip
            index += 1
            mujoco.mj_step(model, data)
        if control_index % 100 == 0 and (data.warning.number.any() or not np.isfinite(data.qpos).all()):
            raise FloatingPointError(f"{name} · control step {control_index}: MuJoCo warning or invalid state")
    mujoco.mj_forward(model, data)
    tcp[-1] = tip
    if data.warning.number.any() or not np.isfinite(tcp).all():
        raise FloatingPointError(f"{name}: MuJoCo warning or invalid TCP trace")
    elapsed = time.monotonic() - start
    destination = folder / f"{name}.npz"
    _atomic_npz(destination, tcp=tcp, ctrl=np.asarray(commands, dtype=np.float32),
                physics_dt=np.float64(physics_dt), control_dt=np.float64(control_dt),
                stride=np.int32(stride), category=np.array(name.split("_")[0]))
    return dict(name=name, file=destination.name, control_steps=len(commands),
                tcp_samples=len(tcp), simulated_s=float(len(commands) * control_dt),
                elapsed_s=float(elapsed), paused_s=float(paused_s), ram_pauses=pause_count)


def _source_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(folder, source, *, smoke=False, resume=False, min_free_bytes=PAUSE_AVAILABLE_BYTES,
        poll_s=PAUSE_POLL_S):
    """Measure the V3 trace set sequentially, with one low-priority CPU worker."""
    source = Path(source).resolve()
    source_xml = source / "robot.xml"
    if not source_xml.is_file():
        raise FileNotFoundError(f"Source model missing: {source_xml}")
    folder = Path(folder)
    manifest_path = folder / "sweep.json"
    if folder.exists() and not resume:
        raise FileExistsError(f"Use a new V3 output folder or --resume: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    xml_hash = _source_hash(source_xml)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if not resume or manifest.get("version") != VERSION or manifest.get("source_xml_sha256") != xml_hash:
            raise ValueError("Existing V3 folder has a different model or needs --resume.")
    else:
        shutil.copyfile(source_xml, folder / "robot.xml")
        model = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))
        limit = float(model.actuator_ctrlrange[0, 1])
        jobs = trace_jobs(limit, smoke=smoke)
        initial = mujoco.MjData(model)
        mujoco.mj_forward(model, initial)
        manifest = dict(version=VERSION, status="running", started_at=datetime.now(timezone.utc).isoformat(),
                        source=str(source), source_xml_sha256=xml_hash, limit_nm=limit,
                        physics_dt_s=float(model.opt.timestep), control_dt_s=0.01,
                        edge_m=DEFAULT_EDGE_M, azimuth_step_deg=AZIMUTH_STEP_DEG,
                        hold_threshold_s=HOLD_THRESHOLD_S, smoke=smoke,
                        initial_tcp_m=initial.site("tcp").xpos.tolist(),
                        initial_sample_corrected=True,
                        radius_m=float(json.loads((source / "sweep.json").read_text())["radius_m"]),
                        traces_expected=[dict(name=n, category=c, control_steps=len(u)) for n, u, c in jobs],
                        traces=[], pauses=0, memory_floor_bytes=min_free_bytes)
        _atomic_json(manifest_path, manifest)
    if manifest.get("smoke") != smoke:
        raise ValueError("Resume mode must match the original smoke/full run.")
    model = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))
    jobs = {name: (commands, category) for name, commands, category in
            trace_jobs(float(model.actuator_ctrlrange[0, 1]), smoke=smoke)}
    completed = {record["name"] for record in manifest.get("traces", [])}
    if os.name == "posix":
        try:
            os.nice(15)
        except OSError:
            pass
    for name, (commands, category) in jobs.items():
        if name in completed and (folder / f"{name}.npz").is_file():
            continue
        print(f"[Sweep V3] Start {name} · {len(commands):,} Kontrollschritte", flush=True)
        record = measure_trace(model, name, commands, folder,
                               control_dt=manifest["control_dt_s"], min_free_bytes=min_free_bytes,
                               poll_s=poll_s)
        record["category"] = category
        manifest["pauses"] += record["ram_pauses"]
        manifest["traces"] = [r for r in manifest.get("traces", []) if r.get("name") != name] + [record]
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(manifest_path, manifest)
        print(f"[Sweep V3] Fertig {name} · {record['elapsed_s']:.1f} s", flush=True)
    manifest["status"] = "measured"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(manifest_path, manifest)
    return manifest


def _load_tcp(folder, name):
    with np.load(folder / f"{name}.npz") as data:
        return data["tcp"].astype(np.float64, copy=False), float(data["physics_dt"])


def _repair_initial_samples(folder, manifest):
    """Repair the legacy V3 startup sample captured before the first mj_forward."""
    model = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    expected = data.site("tcp").xpos.copy()
    for record in manifest.get("traces", []):
        path = folder / record["file"]
        if not path.is_file():
            continue
        with np.load(path) as archive:
            arrays = {key: archive[key] for key in archive.files}
        tcp = arrays["tcp"].copy()
        if len(tcp) and not np.allclose(tcp[0], expected, atol=1e-6, rtol=0):
            tcp[0] = expected
            arrays["tcp"] = tcp
            _atomic_npz(path, **arrays)
    manifest["initial_tcp_m"] = expected.tolist()
    manifest["initial_sample_corrected"] = True
    module = Path(__file__).resolve()
    template = module.with_name("sweep_v3_map.html")
    manifest["implementation_sha256"] = _source_hash(module)
    manifest["map_template_sha256"] = _source_hash(template)
    try:
        root = module.parents[2]
        manifest["git_revision"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, check=True,
            capture_output=True, text=True).stdout.strip()
        manifest["git_worktree_dirty"] = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, check=True,
            capture_output=True, text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        manifest["git_revision"] = None
        manifest["git_worktree_dirty"] = None
    _atomic_json(folder / "sweep.json", manifest)


def _valid_points(points, radius):
    return points[(points[:, 2] >= 0.0) & (np.sum(points * points, axis=1) <= radius * radius)]


def cells_from_points(points, edge, radius):
    """True observed upper-half 10 mm cell keys, clipping the outer endpoint."""
    points = _valid_points(np.asarray(points), radius)
    if not len(points):
        return np.empty((0, 3), dtype=np.int16)
    half = int(np.ceil(radius / edge))
    scaled = points / edge
    nearest = np.rint(scaled)
    # Saved float32 TCP values and rotations can lie a few ulps from a grid face.
    scaled = np.where(np.abs(scaled - nearest) <= 1e-5, nearest, scaled)
    indices = np.floor(scaled).astype(np.int32)
    indices = np.clip(indices, [-half, -half, 0], [half - 1, half - 1, half - 1])
    return np.unique(indices, axis=0).astype(np.int16)


def _fold_for_symmetry(points, phi_deg):
    """Map a measured 0..45 degree cut into a D8-symmetric target sector."""
    phi = float(phi_deg) % 360.0
    if phi < 1e-9:
        sector = 0
    else:
        sector = min(7, int(math.ceil(phi / 45.0 - 1e-10)) - 1)
    local = phi - 45.0 * sector
    if sector % 2 == 0:
        source_angle = local
        rotation = 45.0 * sector
        x, y = points[:, 0], points[:, 1]
    else:
        source_angle = 45.0 - local
        rotation = 45.0 * (sector - 1)
        x, y = points[:, 1], points[:, 0]  # reflection across the 45 degree plane
    # source_angle is returned for selecting/interpolating one of the four cuts.
    radians = np.radians(rotation)
    c, s = np.cos(radians), np.sin(radians)
    return source_angle, np.column_stack((x * c - y * s, x * s + y * c, points[:, 2]))


def _rotate_points(points, degrees):
    radians = np.radians(degrees)
    c, s = np.cos(radians), np.sin(radians)
    return np.column_stack((points[:, 0] * c - points[:, 1] * s,
                            points[:, 0] * s + points[:, 1] * c, points[:, 2]))


def _interpolated_trace(folder, angle, anchors=(0.0, 15.0, 30.0, 45.0)):
    right_index = int(np.searchsorted(anchors, angle, side="right"))
    if right_index == 0:
        return _load_tcp(folder, f"plane_{anchors[0]:g}")[0]
    if right_index == len(anchors):
        return _load_tcp(folder, f"plane_{anchors[-1]:g}")[0]
    left, right = anchors[right_index - 1], anchors[right_index]
    a = _load_tcp(folder, f"plane_{left:g}")[0]
    if np.isclose(angle, left):
        return a
    b = _load_tcp(folder, f"plane_{right:g}")[0]
    if len(a) != len(b):
        raise ValueError("Four-cut interpolation needs equal trace lengths.")
    fraction = (angle - left) / (right - left)
    return a + (b - a) * fraction


def _add_trace_cells(target, points, edge, radius):
    target.update(map(tuple, cells_from_points(points, edge, radius).tolist()))


def _symmetry_proxy(folder, edge, radius, *, four_cut):
    cells = set()
    for i in range(144):
        phi = i * AZIMUTH_STEP_DEG
        if four_cut:
            source_angle, _ = _fold_for_symmetry(np.zeros((1, 3)), phi)
            points = _interpolated_trace(folder, source_angle)
            _, transformed = _fold_for_symmetry(points, phi)
        else:
            points = _load_tcp(folder, "plane_0")[0]
            transformed = _rotate_points(points, phi)
        _add_trace_cells(cells, transformed, edge, radius)
    return cells


def _hull_accumulate(bounds, points, edge, radius):
    points = _valid_points(points, radius)
    if not len(points):
        return
    radial = np.hypot(points[:, 0], points[:, 1])
    azimuth = (np.degrees(np.arctan2(points[:, 1], points[:, 0])) + 360.0) % 360.0
    azimuth_bin = np.floor(azimuth / AZIMUTH_STEP_DEG).astype(int) % 144
    z_bin = np.floor(points[:, 2] / edge).astype(int)
    valid = (z_bin >= 0) & (z_bin < math.ceil(radius / edge))
    keys = azimuth_bin[valid] * math.ceil(radius / edge) + z_bin[valid]
    radial = radial[valid]
    minimum, maximum = bounds
    np.minimum.at(minimum, keys, radial)
    np.maximum.at(maximum, keys, radial)


def _fill_hull(bounds, edge, radius):
    minimum, maximum = bounds
    nz = math.ceil(radius / edge)
    cells = set()
    for azimuth_bin in range(144):
        phi = np.radians((azimuth_bin + 0.5) * AZIMUTH_STEP_DEG)
        for z_bin in range(nz):
            key = azimuth_bin * nz + z_bin
            if not np.isfinite(minimum[key]):
                continue
            first = max(0, int(np.floor(minimum[key] / edge)))
            last = min(nz - 1, int(np.floor(maximum[key] / edge)))
            z = (z_bin + 0.5) * edge
            for radial_bin in range(first, last + 1):
                radius_xy = (radial_bin + 0.5) * edge
                x = radius_xy * np.cos(phi)
                y = radius_xy * np.sin(phi)
                if x * x + y * y + z * z <= radius * radius:
                    cells.add(tuple(np.floor([x / edge, y / edge, z / edge]).astype(int)))
    return cells


def _hull_proxy(folder, edge, radius, *, four_cut):
    nz = math.ceil(radius / edge)
    bounds = (np.full(144 * nz, np.inf), np.full(144 * nz, -np.inf))
    for i in range(144):
        phi = i * AZIMUTH_STEP_DEG
        if four_cut:
            source_angle, _ = _fold_for_symmetry(np.zeros((1, 3)), phi)
            points = _interpolated_trace(folder, source_angle)
            _, transformed = _fold_for_symmetry(points, phi)
        else:
            points = _load_tcp(folder, "plane_0")[0]
            transformed = _rotate_points(points, phi)
        _hull_accumulate(bounds, transformed, edge, radius)
    return _fill_hull(bounds, edge, radius)


def _dwell_metrics(folder, names, edge, radius):
    longest = {}
    for name in names:
        points, dt = _load_tcp(folder, name)
        valid_mask = (points[:, 2] >= 0.0) & (np.sum(points * points, axis=1) <= radius * radius)
        points = points[valid_mask]
        if not len(points):
            continue
        scaled = points / edge
        nearest = np.rint(scaled)
        scaled = np.where(np.abs(scaled - nearest) <= 1e-5, nearest, scaled)
        cells = np.floor(scaled).astype(np.int32)
        half = int(np.ceil(radius / edge))
        cells = np.clip(cells, [-half, -half, 0], [half - 1, half - 1, half - 1])
        changes = np.r_[True, np.any(cells[1:] != cells[:-1], axis=1), True]
        edges = np.flatnonzero(changes)
        for start, stop in zip(edges[:-1], edges[1:], strict=True):
            key = tuple(int(v) for v in cells[start])
            longest[key] = max(longest.get(key, 0.0), (stop - start) * dt)
    held = {key for key, seconds in longest.items() if seconds >= HOLD_THRESHOLD_S}
    return longest, held


def _base_cells(source, edge, radius):
    path = source / "voxels.json"
    if not path.is_file():
        return set()
    data = json.loads(path.read_text())
    if not np.isclose(data.get("edge_m", edge), edge):
        return set()
    return {tuple(int(v) for v in cell) for split in data["splits"].values() for cell in split}


def _boundary_counts(cells, edge, radius):
    if not cells:
        return dict(outer_shell=0, base_edge=0, zenith_edge=0)
    array = np.asarray(list(cells), dtype=float)
    center = (array + 0.5) * edge
    shell = np.linalg.norm(center, axis=1) >= radius - np.sqrt(3) * edge
    return dict(outer_shell=int(shell.sum()), base_edge=int((array[:, 2] == 0).sum()),
                zenith_edge=int((array[:, 2] >= math.ceil(radius / edge) - 1).sum()))


def _json_cells(cells):
    return sorted([list(map(int, key)) for key in cells], key=lambda v: (v[2], v[1], v[0]))


def analyze(folder):
    """Stream traces into exact and estimated maps, dwell evidence and summaries."""
    folder = Path(folder)
    manifest = json.loads((folder / "sweep.json").read_text())
    if manifest.get("status") != "measured":
        raise ValueError("Sweep is incomplete; resume the measurement first.")
    _repair_initial_samples(folder, manifest)
    started = time.monotonic()
    edge = float(manifest.get("edge_m", DEFAULT_EDGE_M))
    radius = float(manifest["radius_m"])
    dense_names = [f"plane_{a:g}" for a in dense_angles()]
    independent_names = [f"control_{a:g}" for a in (90.0, 135.0, 180.0, 225.0, 270.0, 315.0)]
    dynamic_names = [r["name"] for r in manifest["traces"] if r["category"] == "dynamic"]
    measured_names = [name for name in dense_names + independent_names + dynamic_names
                      if (folder / f"{name}.npz").is_file()]
    direct_cells = set()
    azimuth_bins = set()
    per_trace_cells = {}
    for name in measured_names:
        points, _ = _load_tcp(folder, name)
        per_trace_cells[name] = set(map(tuple, cells_from_points(points, edge, radius).tolist()))
        direct_cells.update(per_trace_cells[name])
        valid = _valid_points(points, radius)
        rxy = np.hypot(valid[:, 0], valid[:, 1])
        if len(valid):
            az = np.degrees(np.arctan2(valid[:, 1], valid[:, 0])) % 360
            azimuth_bins.update((np.floor(az[rxy > edge] / AZIMUTH_STEP_DEG).astype(int) % 144).tolist())
    dense_fixed_cells = set().union(*(per_trace_cells[n] for n in dense_names if n in per_trace_cells))
    dwell, held = _dwell_metrics(folder, measured_names, edge, radius)
    baseline = _base_cells(Path(manifest["source"]), edge, radius)
    if not baseline:
        baseline = _base_cells(Path(manifest["source"]).parent, edge, radius)
    methods = {}
    if not manifest.get("smoke"):
        one = _symmetry_proxy(folder, edge, radius, four_cut=False)
        four = _symmetry_proxy(folder, edge, radius, four_cut=True)
        hull_one = _hull_proxy(folder, edge, radius, four_cut=False)
        hull_four = _hull_proxy(folder, edge, radius, four_cut=True)
        methods = {"one_cut_rotation": one, "four_cut_interp_symmetry": four,
                   "one_cut_hull": hull_one, "four_cut_hull": hull_four}
    trace_seconds = {r["name"]: r["elapsed_s"] for r in manifest["traces"]}
    total_measurement_seconds = float(sum(trace_seconds.values()))
    runtimes = {
        "dense_reference": sum(trace_seconds.get(name, 0.0) for name in dense_names),
        "one_cut_rotation": trace_seconds.get("plane_0", 0.0),
        "four_cut_interp_symmetry": sum(trace_seconds.get(f"plane_{a:g}", 0.0) for a in (0, 15, 30, 45)),
    }
    method_summaries = {}
    previously_known = direct_cells | baseline
    for name, cells in methods.items():
        verified = cells & direct_cells
        v2_only = (cells & baseline) - direct_cells
        method_summaries[name] = dict(
            estimated_cells=len(cells), v3_confirmed_cells=len(verified),
            v2_only_measured_cells=len(v2_only), unverified_additions=len(cells - previously_known),
            missed_direct_cells=len(direct_cells - cells), missed_v2_cells=len(baseline - cells),
            coverage_of_direct=float(len(verified) / len(direct_cells)) if direct_cells else 0.0,
            coverage_of_combined_known=float(len(cells & previously_known) / len(previously_known))
            if previously_known else 0.0,
            measured_held_cells_in_profile=len(cells & held) if "hull" not in name else None,
            boundary=_boundary_counts(cells, edge, radius))
    independent_compare = {}
    for angle, counterpart in ((90, 0), (135, 45), (180, 0), (225, 45), (270, 0), (315, 45)):
        if f"control_{angle}" not in per_trace_cells or f"plane_{counterpart}" not in per_trace_cells:
            continue
        direct = per_trace_cells.get(f"control_{angle}", set())
        reference_points, _ = _load_tcp(folder, f"plane_{counterpart}")
        observed_points, _ = _load_tcp(folder, f"control_{angle}")
        expected_points = _rotate_points(reference_points, angle - counterpart)
        base = set(map(tuple, cells_from_points(expected_points, edge, radius).tolist()))
        point_error = np.linalg.norm(observed_points - expected_points, axis=1) * 1000
        independent_compare[str(angle)] = dict(observed=len(direct),
                                               rotated_confirmed=len(direct & base),
                                               symmetric_difference=len(direct ^ base),
                                               mean_tcp_error_mm=float(point_error.mean()),
                                               p95_tcp_error_mm=float(np.percentile(point_error, 95)),
                                               max_tcp_error_mm=float(point_error.max()))
    dynamic_symmetry = {}
    mix4_cells = per_trace_cells.get("mix4", set())
    if "mix4" in measured_names:
        mix4_points, _ = _load_tcp(folder, "mix4")
        for angle in (90, 180, 270):
            name = f"mix4_rot{angle}"
            if name not in per_trace_cells:
                continue
            observed, _ = _load_tcp(folder, name)
            expected = _rotate_points(mix4_points, angle)
            point_error = np.linalg.norm(observed - expected, axis=1) * 1000
            expected_cells = set(map(tuple, cells_from_points(expected, edge, radius).tolist()))
            dynamic_symmetry[str(angle)] = dict(
                mean_tcp_error_mm=float(point_error.mean()),
                p95_tcp_error_mm=float(np.percentile(point_error, 95)),
                max_tcp_error_mm=float(point_error.max()),
                symmetric_difference=len(per_trace_cells[name] ^ expected_cells))
    dynamic_variants = {}
    for name in dynamic_names:
        cells = per_trace_cells.get(name, set())
        others = set().union(*(other for other_name, other in per_trace_cells.items() if other_name != name))
        points, _ = _load_tcp(folder, name)
        upper = _valid_points(points, radius)
        _, variant_held = _dwell_metrics(folder, [name], edge, radius)
        dynamic_variants[name] = dict(
            cells=len(cells), new_vs_v2=len(cells - baseline),
            incremental_vs_mix4=len(cells - mix4_cells) if name.startswith("mix4_m4_") else 0,
            unique_to_trace=len(cells - others), held_cells=len(variant_held),
            max_radius_mm=float(np.linalg.norm(upper, axis=1).max() * 1000) if len(upper) else 0.0,
            max_axis_distance_mm=float(np.hypot(upper[:, 0], upper[:, 1]).max() * 1000)
            if len(upper) else 0.0,
            runtime_s=trace_seconds.get(name, 0.0))
    growth_cells = direct_cells - baseline
    result = dict(
        version=VERSION, source=str(manifest["source"]), edge_m=edge, radius_m=radius,
        hold_threshold_s=HOLD_THRESHOLD_S, measured_traces=measured_names,
        direct=dict(cells=len(direct_cells), fixed_dense_cells=len(dense_fixed_cells),
                    new_vs_v2=len(growth_cells), samples=sum(int(r["tcp_samples"]) for r in manifest["traces"]),
                    v2_cells_not_reobserved=len(baseline - direct_cells),
                    combined_v2_v3_cells=len(baseline | direct_cells),
                    net_change_if_v3_replaced_v2=len(direct_cells) - len(baseline),
                    growth_cells_per_measured_minute=float(len(growth_cells) * 60 / total_measurement_seconds)
                    if total_measurement_seconds else 0.0,
                    held_cells=len(held), held_fraction=float(len(held) / len(direct_cells)) if direct_cells else 0.0,
                    max_dwell_s=max(dwell.values(), default=0.0),
                    azimuth_bins_2p5deg=len(azimuth_bins), boundary=_boundary_counts(direct_cells, edge, radius)),
        baseline_v2_cells=len(baseline), independent_symmetry=independent_compare,
        dynamic_symmetry=dynamic_symmetry, dynamic_variants=dynamic_variants,
        methods=method_summaries, runtime_s=runtimes,
        total_measurement_runtime_s=total_measurement_seconds,
        trace_runtime_s=trace_seconds, analysis_elapsed_s=time.monotonic() - started,
        profiles={"v3_direct": _json_cells(direct_cells), "v3_held": _json_cells(held),
                  "v2_baseline": _json_cells(baseline),
                  **{name: _json_cells(cells) for name, cells in methods.items()}},
        per_cell_dwell_s={"%d,%d,%d" % key: round(value, 6) for key, value in dwell.items()
                          if value >= HOLD_THRESHOLD_S},
    )
    _atomic_json(folder / "analysis.json", result)
    write_map(folder, result)
    return result


def write_map(folder, result):
    template = Path(__file__).with_name("sweep_v3_map.html").read_text()
    data = {k: v for k, v in result.items() if k != "per_cell_dwell_s"}
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    (Path(folder) / "comparison.html").write_text(template.replace("SWEEP_V3_DATA", payload))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resume", action="store_true", help="Continue an existing V3 folder after interruption.")
    parser.add_argument("--analyze-only", action="store_true", help="Rebuild metrics and the comparison map.")
    parser.add_argument("--smoke", action="store_true", help="Run only two short checks; no coverage claim.")
    parser.add_argument("--min-free-gib", type=float, default=PAUSE_AVAILABLE_BYTES / 1e9)
    parser.add_argument("--poll-s", type=int, default=PAUSE_POLL_S)
    args = parser.parse_args()
    folder = args.out or Path("logs/conti/experiments") / (
        "sweep-v3-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    if args.analyze_only:
        if args.smoke:
            parser.error("--analyze-only reads smoke state from sweep.json.")
        analyze(folder)
    else:
        run(folder, args.source, smoke=args.smoke, resume=args.resume,
            min_free_bytes=int(args.min_free_gib * 1e9), poll_s=args.poll_s)
        if not args.smoke:
            analyze(folder)
    output = folder / ("sweep.json" if args.smoke else "comparison.html")
    print(f"[Sweep V3] Ergebnis · {output}", flush=True)


if __name__ == "__main__":
    cli()
