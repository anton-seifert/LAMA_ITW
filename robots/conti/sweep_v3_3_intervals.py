"""V3.3: paired continuous low-preload interval walks on the V3.1 model."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import mujoco
import numpy as np

from robots.conti import sweep_v3_1 as sweep

VERSION = "3.3-intervals-1"
SOURCE = Path("logs/conti/experiments/sweep-v3.1-20261227-174400")
DEFAULT_SEEDS = (20261228, 20261229, 20261230)
DEFAULT_BUDGET = 2000
MEMORY_FLOOR_BYTES = int(1.5e9)
POLL_S = 60
PASSIVE_NM = .005
COUNTER_NM = .020
WINDOW_WIDTH_NM = .050
WINDOW_STEP_NM = .025


def interval_windows(width=WINDOW_WIDTH_NM, step=WINDOW_STEP_NM):
    """Return overlapping 50 mN·m windows, traversed up and then down."""
    if not 0 < step <= width or width > .2:
        raise ValueError("Require 0 < step <= width <= 0.2 N·m.")
    starts = np.arange(0.0, .2 - width + step * .5, step)
    upward = [(float(lo), float(lo + width), 1) for lo in starts]
    downward = [(float(lo), float(lo + width), -1) for lo in starts[-2::-1]]
    return tuple(upward + downward)


def _pair_for_fixed_counter(m1_nm, m3_nm, limit_nm):
    """Numerically stable inverse of V3.1's common/difference parameterization."""
    m1, m3 = float(m1_nm) / limit_nm, float(m3_nm) / limit_nm
    difference = m1 - m3
    magnitude = abs(difference)
    common = (m3 / (1 - magnitude) if difference >= 0
              else (m3 - magnitude) / (1 - magnitude))
    if -1e-10 <= common <= 1 + 1e-10:
        common = float(np.clip(common, 0.0, 1.0))
    if not 0 <= common <= 1:
        raise ValueError("Fixed-counter pair is outside V3.1's representable range.")
    pair = sweep.pair_commands(0.0, common, difference)
    if not np.allclose(pair, (m1, m3), atol=1e-10, rtol=0):
        raise AssertionError("V3.1 pair conversion changed the requested motor values.")
    return common, difference


def interval_commands(limit_nm, seed, side, budget=DEFAULT_BUDGET,
                      *, width=WINDOW_WIDTH_NM, step=WINDOW_STEP_NM):
    """Build continuous randomized ramps while walking overlapping torque windows.

    M2=M4 stay at 5 mN·m. The counter motor of the active M1/M3 pair stays
    at 20 mN·m. The selected active motor visits 0..200 mN·m and returns.
    Random ordered interior targets and independently sampled ramp durations
    avoid hard window transitions while retaining deterministic coverage.
    """
    if side not in {"m1", "m3"}:
        raise ValueError("side must be m1 or m3")
    if limit_nm < .2 or budget < 1:
        raise ValueError("Expected the V3.1 0.2 N·m model and a positive budget.")
    rng = np.random.default_rng(int(seed))
    current = np.array([COUNTER_NM, PASSIVE_NM, 0.0, PASSIVE_NM], dtype=float)
    if side == "m1":
        current[[0, 2]] = current[[2, 0]]
    chunks = [current[None, :]]
    steps = 0
    win_meta = []
    tail_ramps = []
    windows = interval_windows(width, step)
    for wi, (lo, hi, direction) in enumerate(windows):
        # Starts and ends match the previous and next window boundaries.
        active_index = 0 if side == "m1" else 2
        current_active = float(current[active_index])
        start = min(max(current_active, lo), hi)
        end = hi if direction > 0 else lo
        if direction > 0:
            interior = np.sort(rng.uniform(start, hi, size=2))
        else:
            interior = np.sort(rng.uniform(lo, start, size=2))[::-1]
        values = np.r_[interior, end]
        if not np.isclose(current_active, start, atol=1e-10):
            values = np.r_[start, values]
        ramp_records = []
        for value in values:
            pair = (float(value), COUNTER_NM) if side == "m1" else (COUNTER_NM, float(value))
            common, difference = _pair_for_fixed_counter(*pair, limit_nm)
            target = sweep.target(PASSIVE_NM / limit_nm, common, difference, limit_nm)
            ticks = int(rng.integers(10, 76))
            take = min(ticks, budget - steps)
            if take <= 0:
                break
            ramp = np.linspace(current, target, ticks + 1, dtype=float)[1:take + 1]
            chunks.append(ramp)
            steps += take
            current = target if take == ticks else ramp[-1]
            ramp_records.append(dict(target_active_nm=float(value), ramp_ticks=ticks))
            if steps >= budget:
                break
        win_meta.append(dict(low_nm=lo, high_nm=hi, direction="up" if direction > 0 else "down",
                             targets=ramp_records))
        if steps >= budget:
            break
    commands = np.vstack(chunks).astype(np.float32)
    if len(commands) < budget:
        # Spend the remaining equal-control budget on randomized low-window
        # ramps, reserving a complete smooth return to zero as the final ramp.
        remaining = budget - len(commands)
        while remaining > 75:
            reserve = int(rng.integers(10, 76))
            ticks = min(int(rng.integers(10, 76)), remaining - reserve)
            if ticks < 1:
                break
            active = float(rng.uniform(0, .05))
            pair = (active, COUNTER_NM) if side == "m1" else (COUNTER_NM, active)
            common, difference = _pair_for_fixed_counter(*pair, limit_nm)
            target = sweep.target(PASSIVE_NM / limit_nm, common, difference, limit_nm)
            ramp = np.linspace(commands[-1], target, ticks + 1, dtype=float)[1:]
            commands = np.vstack((commands, ramp))
            remaining -= ticks
            tail_ramps.append(dict(target_active_nm=active, ramp_ticks=ticks, range_nm=[0.0, .05]))
        if remaining > 0:
            pair = (0.0, COUNTER_NM) if side == "m1" else (COUNTER_NM, 0.0)
            common, difference = _pair_for_fixed_counter(*pair, limit_nm)
            target = sweep.target(PASSIVE_NM / limit_nm, common, difference, limit_nm)
            ramp = np.linspace(commands[-1], target, remaining + 1, dtype=float)[1:]
            commands = np.vstack((commands, ramp))
            tail_ramps.append(dict(target_active_nm=0.0, ramp_ticks=remaining, final_return=True))
    commands = commands[:budget]
    if not np.isfinite(commands).all() or commands.min() < 0 or commands.max() > limit_nm + 1e-7:
        raise ValueError("Generated motor commands exceed model limits.")
    if not np.allclose(commands[:, 1], PASSIVE_NM, atol=2e-7) or not np.allclose(
            commands[:, 3], PASSIVE_NM, atol=2e-7):
        raise AssertionError("M2=M4 passive preload changed unexpectedly.")
    active_idx, counter_idx = (0, 2) if side == "m1" else (2, 0)
    if not np.allclose(commands[:, counter_idx], COUNTER_NM, atol=2e-7):
        raise AssertionError("The weak counter motor changed unexpectedly.")
    return commands, dict(side=side, seed=int(seed), passive_pair_nm=PASSIVE_NM,
                          counter_motor_nm=COUNTER_NM, active_motor="M1" if side == "m1" else "M3",
                          active_range_nm=[0.0, .2], interval_width_nm=width,
                          interval_step_nm=step, windows=win_meta, tail_ramps=tail_ramps,
                          active_motor_index=active_idx)


def _atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def run(folder, *, source=SOURCE, seeds=DEFAULT_SEEDS, budget=DEFAULT_BUDGET,
        smoke=False, resume=False, min_free_bytes=MEMORY_FLOOR_BYTES, poll_s=POLL_S):
    folder, source = Path(folder), Path(source).resolve()
    source_xml = source / "robot.xml"
    source_manifest_path = source / "sweep.json"
    if not source_xml.is_file() or not source_manifest_path.is_file():
        raise FileNotFoundError("Expected completed V3.1 source model and manifest.")
    source_manifest = json.loads(source_manifest_path.read_text())
    if source_manifest.get("status") != "measured":
        raise ValueError("V3.1 source experiment is incomplete.")
    seeds = tuple(map(int, seeds))[:1] if smoke else tuple(map(int, seeds))
    effective_budget = min(int(budget), 40) if smoke else int(budget)
    manifest_path = folder / "sweep.json"
    if folder.exists() and not resume:
        raise FileExistsError(f"Use a new folder or pass --resume: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (not resume or manifest.get("version") != VERSION or
                manifest.get("model_sha256") != sweep._sha(source_xml) or
                manifest.get("seeds") != list(seeds) or manifest.get("control_budget") != effective_budget or
                manifest.get("smoke") != smoke):
            raise ValueError("Resume must match model, seeds, budget and smoke mode.")
    else:
        shutil.copyfile(source_xml, folder / "robot.xml")
        model = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))
        if not np.isclose(model.actuator_ctrlrange[0, 1], .2, atol=1e-9):
            raise ValueError("V3.3 requires the V3.1 model with 0.2 N·m control limit.")
        jobs = [(side, seed, *interval_commands(.2, seed, side, effective_budget))
                for seed in seeds for side in ("m3", "m1")]
        manifest = dict(version=VERSION, status="running", started_at=datetime.now(timezone.utc).isoformat(),
                        source=str(source), source_model_sha256=sweep._sha(source_xml),
                        model_sha256=sweep._sha(source_xml), source_sweep_sha256=sweep._sha(source_manifest_path),
                        control_budget=effective_budget, control_dt_s=.01,
                        physics_dt_s=float(model.opt.timestep), edge_m=.01, radius_m=float(source_manifest["radius_m"]),
                        seeds=list(seeds), smoke=smoke, passive_pair_nm=PASSIVE_NM,
                        counter_motor_nm=COUNTER_NM, window_width_nm=WINDOW_WIDTH_NM,
                        window_step_nm=WINDOW_STEP_NM, memory_floor_bytes=min_free_bytes,
                        worker_nice=15, blas_threads=1,
                        jobs=[dict(side=side, seed=seed, steps=len(commands), parameters=parameters)
                              for side, seed, commands, parameters in jobs], traces=[], pauses=0)
        _atomic_json(manifest_path, manifest)
    model = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))
    jobs = {(side, seed): interval_commands(.2, seed, side, effective_budget)
            for seed in seeds for side in ("m3", "m1")}
    completed = {(row["side"], int(row["seed"])) for row in manifest.get("traces", [])}
    try:
        os.nice(15)
    except (AttributeError, OSError):
        pass
    for (side, seed), (commands, parameters) in jobs.items():
        path = folder / f"{side}-interval-seed{seed}.npz"
        if (side, seed) in completed and path.is_file():
            continue
        print(f"[V3.3 Intervall] Start {side} seed {seed} · {len(commands):,} Schritte", flush=True)
        measured = sweep.measure_trace(model, path, commands,
                                       min_free_bytes=min_free_bytes, poll_s=poll_s)
        sweep._atomic_npz(path, tcp=measured["tcp"], ctrl=measured["ctrl"],
                          physics_dt=measured["physics_dt"], control_dt=measured["control_dt"])
        record = dict(side=side, seed=seed, file=path.name, control_steps=len(commands),
                      tcp_samples=len(measured["tcp"]), simulated_s=len(commands) * .01,
                      elapsed_s=measured["elapsed_s"], paused_s=measured["paused_s"],
                      ram_pauses=measured["ram_pauses"], parameters=parameters)
        manifest["traces"] = [r for r in manifest.get("traces", [])
                              if (r["side"], int(r["seed"])) != (side, seed)] + [record]
        manifest["pauses"] += measured["ram_pauses"]
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(manifest_path, manifest)
        print(f"[V3.3 Intervall] Fertig {side} seed {seed} · {record['elapsed_s']:.1f} s", flush=True)
    manifest["status"] = "measured"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(manifest_path, manifest)
    return manifest


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("logs/conti/experiments/sweep-v3.3-intervals-20261228"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=MEMORY_FLOOR_BYTES / 1e9)
    parser.add_argument("--poll-s", type=int, default=POLL_S)
    args = parser.parse_args()
    result = run(args.out, source=args.source, seeds=args.seeds, budget=args.budget,
                 smoke=args.smoke, resume=args.resume,
                 min_free_bytes=int(args.min_free_gib * 1e9), poll_s=args.poll_s)
    print(f"[V3.3 Intervall] Ergebnis · {args.out / 'sweep.json'} · {result['status']}", flush=True)


if __name__ == "__main__":
    cli()
