"""Gepaarter 2D-XZ-Randomvergleich für Sweep V3.1."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import mujoco
import numpy as np

from robots.conti import sweep_v3_1 as sweep

VERSION = "3.1-random-1"
DEFAULT_SOURCE = Path("logs/conti/experiments/sweep-v3.1-20261227-174400")
DEFAULT_BUDGET = 2000
DEFAULT_SEEDS = (20261228, 20261229, 20261230)
VARIANTS = ("baseline", "single_m1", "single_m3", "fine_low", "fast_independent")
VARIANT_LABELS = {
    "baseline": "V3.1 Random-Baseline",
    "single_m1": "M1 variabel · M3 konstant",
    "single_m3": "M3 variabel · M1 konstant",
    "fine_low": "Feines Raster · niedrige Vorspannung",
    "fast_independent": "Schnelle unabhängige Rampen",
}
EDGE_M = .01
CONTROL_DT_S = .01
STRIDE = 100
MEMORY_FLOOR_BYTES = int(1.5e9)
POLL_S = 60
GAP = {(r, z) for r in range(2, 8) for z in range(42, 50)}


def _append_ramp(chunks, previous, target, ticks, budget):
    target = np.asarray(target, dtype=float)
    take = min(int(ticks), budget - sum(len(chunk) for chunk in chunks))
    if take > 0:
        chunks.append(np.linspace(previous, target, int(ticks) + 1, dtype=float)[1:take + 1])
    return target if take == int(ticks) else np.asarray(chunks[-1][-1], dtype=float)


def _pair_for_fixed_counter(m1_nm, m3_nm, limit_nm):
    """Solve V3.1's q,d pair formula while keeping one pair motor fixed."""
    m1, m3 = float(m1_nm) / limit_nm, float(m3_nm) / limit_nm
    difference = m1 - m3
    magnitude = abs(difference)
    if magnitude >= 1:
        raise ValueError("Fixed-counter pair cannot have a full-scale difference.")
    common = m3 / (1 - magnitude) if difference >= 0 else (m3 - magnitude) / (1 - magnitude)
    if not 0 <= common <= 1:
        raise ValueError("Cannot represent requested pair with the V3.1 formula.")
    pair = sweep.pair_commands(0.0, common, difference)
    if not np.allclose(pair, (m1, m3), atol=1e-12, rtol=0):
        raise AssertionError("V3.1 q,d conversion did not preserve the requested pair.")
    return common, difference


def _finish(chunks, budget):
    commands = np.vstack(chunks)[:budget].astype(np.float32)
    if len(commands) != budget:
        raise AssertionError(f"Expected exactly {budget} control steps, got {len(commands)}.")
    if not np.isfinite(commands).all() or commands.min() < -1e-7 or commands.max() > .200001:
        raise ValueError("Commands must be finite and within the model's 0..0.2 N·m range.")
    return commands


def baseline_commands(limit_nm, seed, budget=DEFAULT_BUDGET):
    """Exact prefix of the established random_commands(seed) generator."""
    commands, _, _ = sweep.random_commands(limit_nm, seed=seed, targets=96)
    if len(commands) < budget:
        commands, _, _ = sweep.random_commands(limit_nm, seed=seed, targets=256)
    return _finish([commands[:budget]], budget)


def single_motor_commands(limit_nm, seed, side, budget=DEFAULT_BUDGET):
    """Hold M2=M4 and the counter motor constant; ramp only M1 or M3."""
    if side not in {"m1", "m3"}:
        raise ValueError("side must be m1 or m3")
    rng = np.random.default_rng(seed)
    passive_nm, counter_nm = .005, .020
    passive = passive_nm / limit_nm
    counter = counter_nm / limit_nm
    active_index = 0 if side == "m1" else 2
    start = np.array([0, passive_nm, counter_nm, passive_nm] if side == "m1"
                     else [counter_nm, passive_nm, 0, passive_nm], dtype=float)
    chunks = [start[None, :]]
    current = start
    grid = np.round(np.arange(0, .0600001, .0025), 6)
    order, cursor = np.empty(0, dtype=int), 0
    while sum(len(chunk) for chunk in chunks) < budget:
        if cursor >= len(order):
            order = rng.permutation(len(grid))
            cursor = 0
        active_nm = float(grid[order[cursor]])
        cursor += 1
        m1_nm, m3_nm = ((active_nm, counter_nm) if side == "m1"
                        else (counter_nm, active_nm))
        common, difference = _pair_for_fixed_counter(m1_nm, m3_nm, limit_nm)
        target = sweep.target(passive, common, difference, limit_nm)
        ticks = int(rng.integers(8, 25))
        previous = _append_ramp(chunks, current, target, ticks, budget)
        current = target if sum(len(chunk) for chunk in chunks) >= budget else previous
    commands = _finish(chunks, budget)
    return commands, dict(side=side, passive_nm=passive_nm, counter_nm=counter_nm,
                          active_grid_nm=grid.tolist(), ramp_ticks=[8, 24])


def fine_low_commands(limit_nm, seed, budget=DEFAULT_BUDGET):
    """Fine q,d combinations at zero through 10 mN·m passive preload."""
    rng = np.random.default_rng(seed)
    passives = np.array([0, .0125, .025, .05], dtype=float)
    commons = np.round(np.arange(0, .2000001, .01), 6)
    differences = np.round(np.arange(-.10, .100001, .01), 6)
    combos = np.array([(p, q, d) for p in passives for q in commons for d in differences])
    order, cursor = rng.permutation(len(combos)), 0
    chunks = [np.zeros((1, 4), dtype=float)]
    current = chunks[0][0]
    while sum(len(chunk) for chunk in chunks) < budget:
        if cursor >= len(order):
            order, cursor = rng.permutation(len(combos)), 0
        p, q, difference = combos[order[cursor]]
        cursor += 1
        target = sweep.target(p, q, difference, limit_nm)
        ticks = int(rng.integers(8, 31))
        previous = _append_ramp(chunks, current, target, ticks, budget)
        current = target if sum(len(chunk) for chunk in chunks) >= budget else previous
    return _finish(chunks, budget), dict(passive_fractions=passives.tolist(),
        active_common_fraction=[0.0, .20], active_common_step=.01,
        difference_fraction=[-.10, .10], difference_step=.01, ramp_ticks=[8, 30])


def fast_independent_commands(limit_nm, seed, budget=DEFAULT_BUDGET):
    """Rapidly alternate the sign of randomized independent q,p,d targets."""
    rng = np.random.default_rng(seed)
    levels = np.asarray(sweep.PRELOADS, dtype=float)
    chunks = [np.zeros((1, 4), dtype=float)]
    current = chunks[0][0]
    target_index = 0
    while sum(len(chunk) for chunk in chunks) < budget:
        passive = float(rng.choice(levels))
        common = float(rng.choice(levels))
        magnitude = float(rng.uniform(0, 1))
        difference = magnitude if target_index % 2 == 0 else -magnitude
        target_index += 1
        target = sweep.target(passive, common, difference, limit_nm)
        ticks = int(rng.integers(5, 21))
        previous = _append_ramp(chunks, current, target, ticks, budget)
        current = target if sum(len(chunk) for chunk in chunks) >= budget else previous
    return _finish(chunks, budget), dict(passive_fractions=levels.tolist(),
        active_common_fractions=levels.tolist(), alternating_difference_sign=True,
        ramp_ticks=[5, 20])


def commands_for(variant, limit_nm, seed, budget=DEFAULT_BUDGET):
    if variant == "baseline":
        return baseline_commands(limit_nm, seed, budget), dict(generator="sweep_v3_1.random_commands",
            seed=seed, take="first control_budget steps")
    if variant == "single_m1":
        return single_motor_commands(limit_nm, seed, "m1", budget)
    if variant == "single_m3":
        return single_motor_commands(limit_nm, seed, "m3", budget)
    if variant == "fine_low":
        return fine_low_commands(limit_nm, seed, budget)
    if variant == "fast_independent":
        return fast_independent_commands(limit_nm, seed, budget)
    raise ValueError(f"Unknown variant: {variant}")


def make_plan(limit_nm, *, seeds=DEFAULT_SEEDS, budget=DEFAULT_BUDGET):
    jobs = []
    for seed in seeds:
        for variant in VARIANTS:
            commands, parameters = commands_for(variant, limit_nm, int(seed), budget)
            jobs.append((variant, int(seed), commands, parameters))
    return jobs


def _atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def _atomic_npz(path, **arrays):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def run(folder, source=DEFAULT_SOURCE, *, seeds=DEFAULT_SEEDS, budget=DEFAULT_BUDGET,
        smoke=False, resume=False, min_free_bytes=MEMORY_FLOOR_BYTES, poll_s=POLL_S):
    folder, source = Path(folder), Path(source).resolve()
    source_manifest_path = source / "sweep.json"
    source_xml = source / "robot.xml"
    if not source_manifest_path.is_file() or not source_xml.is_file():
        raise FileNotFoundError("Expected a completed V3.1 source run with sweep.json and robot.xml.")
    source_manifest = json.loads(source_manifest_path.read_text())
    if source_manifest.get("status") != "measured":
        raise ValueError("The source V3.1 run is incomplete.")
    seeds = tuple(map(int, seeds))
    effective_seeds = seeds[:1] if smoke else seeds
    effective_budget = min(budget, 40) if smoke else budget
    manifest_path = folder / "sweep.json"
    if folder.exists() and not resume:
        raise FileExistsError(f"Choose a new output folder or pass --resume: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (not resume or manifest.get("version") != VERSION or
                manifest.get("model_sha256") != sweep._sha(source_xml) or
                manifest.get("seeds") != list(effective_seeds) or manifest.get("control_budget") != effective_budget or
                manifest.get("smoke") != smoke):
            raise ValueError("Resume must match the source model, seeds, budget and smoke mode.")
    else:
        shutil.copyfile(source_xml, folder / "robot.xml")
        model = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))
        jobs = make_plan(float(model.actuator_ctrlrange[0, 1]), seeds=effective_seeds,
                         budget=effective_budget)
        manifest = dict(version=VERSION, status="running", started_at=datetime.now(timezone.utc).isoformat(),
                        source=str(source), source_sweep_sha256=sweep._sha(source_manifest_path),
                        model_sha256=sweep._sha(source_xml), edge_m=EDGE_M, radius_m=float(source_manifest["radius_m"]),
                        control_dt_s=CONTROL_DT_S, physics_dt_s=float(model.opt.timestep),
                        control_budget=effective_budget, seeds=list(effective_seeds), smoke=smoke,
                        variants=list(VARIANTS), passive_pair="M2=M4", active_pair="M1/M3",
                        method_labels=VARIANT_LABELS, memory_floor_bytes=min_free_bytes,
                        worker_nice=15, blas_threads=1,
                        jobs=[dict(variant=name, seed=seed, steps=len(commands), parameters=parameters)
                              for name, seed, commands, parameters in jobs], traces=[], pauses=0)
        _atomic_json(manifest_path, manifest)
    budget = effective_budget
    seeds = tuple(effective_seeds)
    model = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))
    jobs = {(name, seed): (commands, parameters)
            for name, seed, commands, parameters in make_plan(
                float(model.actuator_ctrlrange[0, 1]), seeds=seeds, budget=budget)}
    done = {(r["variant"], r["seed"]) for r in manifest.get("traces", [])}
    try:
        os.nice(15)
    except (AttributeError, OSError):
        pass
    for key, (commands, parameters) in jobs.items():
        variant, seed = key
        name = f"{variant}-seed{seed}"
        path = folder / f"{name}.npz"
        if key in done and path.is_file():
            continue
        print(f"[V3.1 Random] Start {name} · {len(commands):,} Kontrollschritte", flush=True)
        measured = sweep.measure_trace(model, path, commands,
                                       min_free_bytes=min_free_bytes, poll_s=poll_s)
        _atomic_npz(path, tcp=measured["tcp"], ctrl=measured["ctrl"],
                    physics_dt=measured["physics_dt"], control_dt=measured["control_dt"])
        record = dict(variant=variant, seed=seed, file=path.name, control_steps=len(commands),
                      tcp_samples=len(measured["tcp"]), simulated_s=len(commands) * CONTROL_DT_S,
                      elapsed_s=measured["elapsed_s"], paused_s=measured["paused_s"],
                      ram_pauses=measured["ram_pauses"], parameters=parameters)
        manifest["traces"] = [r for r in manifest.get("traces", [])
                              if (r["variant"], r["seed"]) != key] + [record]
        manifest["pauses"] += measured["ram_pauses"]
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(manifest_path, manifest)
        print(f"[V3.1 Random] Fertig {name} · {record['elapsed_s']:.1f} s", flush=True)
    manifest["status"] = "measured"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(manifest_path, manifest)
    return manifest


def _gap_hit_details(points, commands, stride):
    xbin = np.floor(np.abs(points[:, 0]) / EDGE_M).astype(int)
    zbin = np.floor(points[:, 2] / EDGE_M).astype(int)
    mask = ((points[:, 2] >= 0) & (xbin >= 2) & (xbin < 8) & (zbin >= 42) & (zbin < 50))
    sample_idx = np.flatnonzero(mask)
    if not len(sample_idx):
        return [], None
    control_idx = np.minimum(sample_idx // stride, len(commands) - 1)
    hit_steps = sorted(set(map(int, control_idx)))
    best_pos = sample_idx[int(np.argmax(points[sample_idx, 2]))]
    best_ctrl = min(int(best_pos // stride), len(commands) - 1)
    best = dict(sample_index=int(best_pos), control_step=best_ctrl,
                tcp_mm=np.round(points[best_pos] * 1000, 3).tolist(),
                motor_mnm=np.round(commands[best_ctrl] * 1000, 3).tolist())
    return hit_steps, best


def _clusters(values):
    if not values:
        return []
    out, start, previous = [], values[0], values[0]
    for value in values[1:]:
        if value != previous + 1:
            out.append([start, previous])
            start = value
        previous = value
    out.append([start, previous])
    return out


def _old_random_gap_report(source):
    path = Path(source) / "random_2d.npz"
    with np.load(path) as archive:
        points, commands = archive["tcp"], archive["ctrl"]
    stride = STRIDE
    steps, best = _gap_hit_details(points, commands, stride)
    gap_commands = np.rint(commands[steps] * 1000).astype(int) if steps else np.empty((0, 4), dtype=int)
    counts = Counter(map(tuple, gap_commands.tolist()))
    cells = _upper_cells(points, fold=True) & GAP
    return dict(control_steps_in_gap=len(steps), hit_step_ranges=_clusters(steps),
                unique_gap_cells=len(cells), motor_min_mnm=gap_commands.min(0).tolist() if len(steps) else [],
                motor_max_mnm=gap_commands.max(0).tolist() if len(steps) else [],
                rounded_1mNm_command_counts=[dict(motor_mnm=list(k), controls=v)
                    for k, v in counts.most_common(12)], best_upper_gap=best)


def _upper_cells(points, *, fold=False):
    return sweep._xz_cells(points, EDGE_M, fold=fold, upper_only=True)


def _record_metrics(points, commands, radius, base_cells, stride):
    signed = _upper_cells(points)
    folded = _upper_cells(points, fold=True)
    profile = sweep._ring_profile(points, EDGE_M, radius)
    ring = sweep._rotate_profile(profile, EDGE_M, radius)
    gap_cells = folded & GAP
    outer = {cell for cell in folded if (cell[0] + .5) * EDGE_M >= .35}
    hit_steps, best = _gap_hit_details(points, commands, stride)
    return dict(upper_signed_cells=len(signed), upper_folded_cells=len(folded),
                new_vs_slow_fast_cells=len(signed - base_cells),
                rotated_estimated_3d_voxels=len(ring), radial_height_pairs=len(profile),
                upper_gap_observed=len(gap_cells), upper_gap_missing=len(GAP - gap_cells),
                outer_r350_cells=len(outer), gap_hit_control_steps=len(hit_steps),
                best_upper_gap=best)


def analyze(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "sweep.json").read_text())
    if manifest.get("status") != "measured":
        raise ValueError("Random experiment is incomplete; run or resume it first.")
    source = Path(manifest["source"])
    slow_fast = set()
    for trace in ("slow_shared", "slow_independent", "fast_shared", "fast_independent"):
        with np.load(source / f"{trace}.npz") as archive:
            slow_fast.update(_upper_cells(archive["tcp"]))
    records, plot = [], []
    for item in manifest["traces"]:
        with np.load(folder / item["file"]) as archive:
            points, commands = archive["tcp"], archive["ctrl"]
            stride = round(float(archive["control_dt"]) / float(archive["physics_dt"]))
        metrics = _record_metrics(points, commands, float(manifest["radius_m"]), slow_fast, stride)
        record = dict(variant=item["variant"], seed=item["seed"], control_steps=item["control_steps"],
                      runtime_s=item["elapsed_s"], **metrics)
        records.append(record)
        sample = points[::stride]
        if len(sample) != len(commands) + 1:
            sample = np.vstack((sample, points[-1]))
        plot.append(dict(variant=item["variant"], seed=item["seed"],
                         points_mm=np.round(sample[:, (0, 2)] * 1000, 1).tolist()))
    summaries = {}
    metric_names = ("upper_signed_cells", "upper_folded_cells", "new_vs_slow_fast_cells",
                    "rotated_estimated_3d_voxels", "upper_gap_observed", "outer_r350_cells", "runtime_s")
    for variant in VARIANTS:
        rows = [r for r in records if r["variant"] == variant]
        if not rows:
            continue
        summaries[variant] = dict(label=VARIANT_LABELS[variant], n=len(rows),
            mean={key: float(np.mean([r[key] for r in rows])) for key in metric_names},
            std={key: float(np.std([r[key] for r in rows], ddof=1)) if len(rows) > 1 else 0.0
                 for key in metric_names},
            min={key: float(min(r[key] for r in rows)) for key in metric_names},
            max={key: float(max(r[key] for r in rows)) for key in metric_names})
    ranked = sorted(summaries, key=lambda variant: (
        summaries[variant]["mean"]["upper_gap_observed"],
        summaries[variant]["mean"]["new_vs_slow_fast_cells"],
        summaries[variant]["mean"]["upper_signed_cells"]), reverse=True)
    best_record = max(records, key=lambda r: (r["upper_gap_observed"],
        r["new_vs_slow_fast_cells"], r["upper_signed_cells"])) if records else None
    result = dict(version=VERSION, source=str(source), control_budget=manifest["control_budget"],
                  seeds=manifest["seeds"], edge_m=EDGE_M, radius_m=manifest["radius_m"],
                  slow_fast_base_upper_cells=len(slow_fast),
                  paired_seed_summary=summaries, records=records,
                  best_variant_by_mean_gap_then_new_cells=ranked[0] if ranked else None,
                  best_seed_combination=best_record,
                  old_random_2d_gap_commands=_old_random_gap_report(source), plot=plot)
    _atomic_json(folder / "analysis.json", result)
    template = Path(__file__).with_name("sweep_v3_1_random_map.html").read_text()
    payload = json.dumps(result, separators=(",", ":")).replace("<", "\\u003c")
    (folder / "comparison.html").write_text(template.replace("RANDOM_V3_1_DATA", payload))
    return result


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=MEMORY_FLOOR_BYTES / 1e9)
    parser.add_argument("--poll-s", type=int, default=POLL_S)
    args = parser.parse_args()
    folder = args.out or Path("logs/conti/experiments") / (
        "sweep-v3.1-random-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    if args.analyze_only:
        result = analyze(folder)
    else:
        manifest = run(folder, args.source, seeds=args.seeds, budget=args.budget,
                       smoke=args.smoke, resume=args.resume,
                       min_free_bytes=int(args.min_free_gib * 1e9), poll_s=args.poll_s)
        result = None if args.smoke else analyze(folder)
    print(f"[V3.1 Random] Ergebnis · {folder / ('sweep.json' if args.smoke else 'comparison.html')}", flush=True)


if __name__ == "__main__":
    cli()
