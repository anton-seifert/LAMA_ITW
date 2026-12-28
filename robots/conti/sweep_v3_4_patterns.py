"""Run 18 distinct seeded V3.4 2D command-pattern sweeps on the V3.1 model."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_variable] = "1"

import mujoco
import numpy as np

from robots.conti import sweep_v3_1 as sweep
from robots.conti import sweep_v3_3_intervals as intervals

VERSION = "3.4-patterns-1"
SOURCE = Path("logs/conti/experiments/sweep-v3.1-20261227-174400")
DEFAULT_SEEDS = (20261231, 20261232, 20261233)
DEFAULT_BUDGET = 2000
DEFAULT_WORKERS = 6
MEMORY_FLOOR_BYTES = int(1.5e9)
POLL_S = 60
PATTERNS = (
    "slow_fade_triangle", "speed_fade_triangle", "differential_chirp", "preload_chirp",
    "fast_counter_sweep", "local_random_walk", "jump_random_walk", "exp_random_targets",
    "cluster_random_targets", "stratified_random_targets", "burst_hold_random", "fine_low_gap",
    "high_common_outer", "alternating_opposition", "phase_jittered_multisine", "qd_spiral",
    "preload_sawtooth", "mixed_pair_fade",
)
LABELS = {
    "slow_fade_triangle": "Slow-Fade · gemeinsame Zugstärke",
    "speed_fade_triangle": "Speed-Fade · Rampen werden schneller/langsamer",
    "differential_chirp": "Differenz-Chirp · steigende Frequenz",
    "preload_chirp": "Vorspannungs-Chirp · zufälliger Verlauf",
    "fast_counter_sweep": "Schnelle Gegenbewegung · Dreiecksdifferenz",
    "local_random_walk": "Random Walk · kleine lokale Schritte",
    "jump_random_walk": "Random Walk · große Sprünge",
    "exp_random_targets": "Zufallsziele · log-verteilte Rampen",
    "cluster_random_targets": "Zufallsziele · vier Zugbereiche",
    "stratified_random_targets": "Stratifizierte Zufallsziele · Latin-Hypercube",
    "burst_hold_random": "Random Bursts · kurze Rampen und Halte",
    "fine_low_gap": "Feines Low-Preload-Raster",
    "high_common_outer": "Hoher gemeinsamer Zug · Außenbereich",
    "alternating_opposition": "Wechselnde Gegendifferenz · schnelle Vorzeichen",
    "phase_jittered_multisine": "Phasen-Jitter · mehrere Sinusverläufe",
    "qd_spiral": "q-d-Spirale · gekoppelter Verlauf",
    "preload_sawtooth": "Vorspannungs-Sägezahn · volle Motorpalette",
    "mixed_pair_fade": "Paar-Fade · passive und aktive Kopplung",
}
_WORKER_MODEL = None


def _reflect(value, low=0.0, high=1.0):
    span = high - low
    u = (float(value) - low) % (2 * span)
    return low + (u if u <= span else 2 * span - u)


def _triangle(phase):
    phase = float(phase) % 1.0
    return 1.0 - abs(2.0 * phase - 1.0)


def iter_waypoints(pattern, seed):
    """Yield seeded `(passive, common, difference, ramp, hold)` targets forever."""
    if pattern not in PATTERNS:
        raise ValueError(f"Unknown V3.4 pattern: {pattern}")
    rng = np.random.default_rng(int(seed) + (PATTERNS.index(pattern) + 1) * 1_000_003)
    phase = float(rng.uniform(0, 2 * np.pi))
    i = 0
    if pattern == "slow_fade_triangle":
        while True:
            u = i / 32.0
            fade = .5 - .5 * np.cos(2 * np.pi * u + phase)
            passive = .015 + .72 * fade
            common = .04 + .90 * fade
            difference = .88 * np.sin(2 * np.pi * u + phase + .6)
            yield passive, common, difference, int(rng.integers(42, 66)), 0
            i += 1
    elif pattern == "speed_fade_triangle":
        while True:
            # Seed-specific phase offset makes this a genuinely paired stochastic
            # variant while retaining the same fade and ramp-speed profile.
            u = ((i % 48) / 47.0 + phase / (2 * np.pi)) % 1.0
            fade = _triangle(u)
            speed = 10 + round(68 * abs(1 - 2 * u))
            passive = .04 + .60 * fade
            common = .08 + .78 * _triangle(u + .13)
            difference = (.25 + .70 * fade) * (1 if (i // 48) % 2 == 0 else -1)
            yield passive, common, difference, speed, 0
            i += 1
    elif pattern == "differential_chirp":
        phase = float(rng.uniform(0, 2 * np.pi))
        angle = phase
        while True:
            angle += .035 + .00075 * (i % 90)
            passive = .02 + .12 * (.5 + .5 * np.sin(.09 * i + phase))
            common = .12 + .72 * (.5 + .5 * np.sin(.047 * i + phase * .7))
            difference = .96 * np.sin(angle)
            yield passive, common, difference, int(rng.integers(12, 24)), 0
            i += 1
    elif pattern == "preload_chirp":
        angle = phase
        while True:
            angle += .018 + .00055 * (i % 120)
            passive = .01 + .82 * (.5 + .5 * np.sin(angle))
            common = .06 + .50 * (.5 + .5 * np.sin(.075 * i + phase))
            difference = .78 * np.sin(.23 * i + phase / 3)
            yield passive, common, difference, int(rng.integers(20, 34)), 0
            i += 1
    elif pattern == "fast_counter_sweep":
        while True:
            signwave = 2 * _triangle(i / 16.0) - 1
            amplitude = .68 + .27 * np.sin(.19 * i + phase) ** 2
            passive = .02 + .04 * rng.random()
            common = .18 + .52 * rng.random()
            yield passive, common, float(np.clip(signwave * amplitude, -1, 1)), 5, 0
            i += 1
    elif pattern == "local_random_walk":
        state = np.array([.04, .20, 0.0])
        while True:
            state[0] = _reflect(state[0] + rng.normal(0, .018), 0, .18)
            state[1] = _reflect(state[1] + rng.normal(0, .040), 0, .48)
            state[2] = _reflect(state[2] + rng.normal(0, .075), -1, 1)
            yield *state, int(rng.integers(9, 20)), 0
    elif pattern == "jump_random_walk":
        state = np.array([.25, .48, 0.0])
        while True:
            state[0] = _reflect(state[0] + rng.normal(0, .22), 0, 1)
            state[1] = _reflect(state[1] + rng.normal(0, .28), 0, 1)
            state[2] = _reflect(state[2] + rng.normal(0, .62), -1, 1)
            yield *state, int(rng.integers(6, 42)), 0
    elif pattern == "exp_random_targets":
        levels = np.asarray(sweep.PRELOADS, dtype=float)
        while True:
            p, q = float(rng.choice(levels)), float(rng.choice(levels))
            d = float(rng.uniform(-1, 1))
            ticks = max(5, int(round(np.exp(rng.uniform(np.log(6), np.log(85))))))
            yield p, q, d, ticks, 0
    elif pattern == "cluster_random_targets":
        while True:
            cluster = int(rng.choice(4, p=[.30, .25, .20, .25]))
            if cluster == 0:
                p, q, d = rng.uniform(0, .10), rng.uniform(0, .32), rng.uniform(-1, 1)
            elif cluster == 1:
                p, q, d = rng.uniform(.20, .62), rng.uniform(.15, .65), rng.uniform(-.45, .45)
            elif cluster == 2:
                p, q, d = rng.uniform(.35, .9), rng.uniform(.70, 1), rng.uniform(-.3, .3)
            else:
                p, q, d = rng.uniform(.02, .2), rng.uniform(.30, .85), rng.choice([-1, 1]) * rng.uniform(.72, 1)
            yield float(p), float(q), float(d), int(rng.integers(8, 48)), 0
    elif pattern == "stratified_random_targets":
        count = 120
        while True:
            p = (rng.permutation(count) + rng.random(count)) / count
            q = (rng.permutation(count) + rng.random(count)) / count
            d = -1 + 2 * (rng.permutation(count) + rng.random(count)) / count
            order = rng.permutation(count)
            for j in order:
                yield float(p[j]), float(q[j]), float(d[j]), 17, 0
    elif pattern == "burst_hold_random":
        while True:
            p = float(rng.choice([0, .025, .05, .1, .2, .5, .8]))
            q = float(rng.uniform(0, 1))
            d = float(rng.uniform(-1, 1))
            yield p, q, d, int(rng.integers(5, 17)), int(rng.integers(12, 44))
    elif pattern == "fine_low_gap":
        combinations = np.asarray([(p, q, d) for p in np.arange(0, .10001, .0125)
                                   for q in np.arange(0, .35001, .025)
                                   for d in np.arange(-1, 1.0001, .10)], dtype=float)
        while True:
            for j in rng.permutation(len(combinations)):
                p, q, d = combinations[j]
                yield float(p), float(q), float(d), int(rng.integers(10, 19)), 0
    elif pattern == "high_common_outer":
        while True:
            passive = float(rng.uniform(.25, .85))
            common = float(rng.uniform(.65, 1.0))
            difference = float(rng.choice([-1, 1]) * rng.uniform(.02, .48))
            yield passive, common, difference, int(rng.integers(8, 31)), 0
    elif pattern == "alternating_opposition":
        while True:
            sign = 1 if i % 2 == 0 else -1
            magnitude = float(rng.uniform(.30, 1.0))
            yield float(rng.uniform(0, .7)), float(rng.uniform(.1, 1)), sign * magnitude, \
                int(rng.integers(5, 14)), int(rng.integers(2, 9))
            i += 1
    elif pattern == "phase_jittered_multisine":
        fp, fq, fd = rng.uniform(.022, .075), rng.uniform(.018, .061), rng.uniform(.03, .11)
        pp, pq, pd = rng.uniform(0, 2 * np.pi, 3)
        while True:
            p = np.clip(.45 + .30 * np.sin(fp * i + pp) + .18 * np.sin(.41 * fp * i + pp * 1.9), 0, 1)
            q = np.clip(.48 + .32 * np.sin(fq * i + pq) + .15 * np.cos(.57 * fq * i + pq), 0, 1)
            d = np.clip(.70 * np.sin(fd * i + pd) + .22 * np.sin(.43 * fd * i + pd * 1.7), -1, 1)
            yield float(p), float(q), float(d), int(rng.integers(16, 33)), 0
            i += 1
    elif pattern == "qd_spiral":
        while True:
            phase = (i % 64) / 64
            q = .5 + .48 * np.cos(2 * np.pi * phase)
            d = .94 * np.sin(2 * np.pi * (phase + .75 * phase * phase) + .4 * np.sin(2 * np.pi * phase))
            passive = .02 + .28 * phase
            yield float(passive), float(q), float(d), int(rng.integers(13, 25)), 0
            i += 1
    elif pattern == "preload_sawtooth":
        while True:
            phase = (i % 48) / 48
            passive = _triangle(phase)
            common = .12 + .80 * _triangle(phase + .29)
            difference = float(rng.uniform(-.25, .25))
            yield passive, common, difference, int(rng.integers(20, 38)), 0
            i += 1
    elif pattern == "mixed_pair_fade":
        while True:
            phase = (i % 48) / 48
            fade = _triangle(phase)
            passive = .02 + .50 * fade
            common = .90 - .78 * fade
            sign = 1 if (i // 24) % 2 == 0 else -1
            difference = sign * (.15 + .80 * (1 - fade))
            yield passive, common, difference, int(rng.integers(24, 45)), 0
            i += 1


def commands_for(pattern, seed, budget=DEFAULT_BUDGET, limit_nm=.2):
    """Convert a pattern's waypoints to a continuous fixed-budget motor trace."""
    if budget < 1:
        raise ValueError("budget must be positive")
    waypoints = iter_waypoints(pattern, seed)
    current = np.zeros(4, dtype=float)
    chunks = [current[None, :]]
    steps = 1
    waypoint_count = 0
    min_ramp, max_ramp = 10**9, 0
    while steps < budget:
        passive, common, difference, ticks, hold = next(waypoints)
        target = sweep.target(passive, common, difference, limit_nm)
        ticks = max(1, int(ticks))
        take = min(ticks, budget - steps)
        ramp = np.linspace(current, target, ticks + 1, dtype=float)[1:take + 1]
        chunks.append(ramp)
        steps += take
        current = target if take == ticks else ramp[-1]
        waypoint_count += 1
        min_ramp, max_ramp = min(min_ramp, ticks), max(max_ramp, ticks)
        if take < ticks:
            break
        if hold > 0 and steps < budget:
            hold_take = min(int(hold), budget - steps)
            chunks.append(np.repeat(current[None, :], hold_take, axis=0))
            steps += hold_take
    commands = np.vstack(chunks).astype(np.float32)[:budget]
    if commands.shape != (budget, 4) or not np.isfinite(commands).all():
        raise AssertionError("Pattern did not produce the requested finite control budget.")
    if commands.min() < -1e-7 or commands.max() > limit_nm + 1e-7:
        raise ValueError("Pattern exceeds the model's 0..0.2 N·m actuator range.")
    parameters = dict(pattern=pattern, seed=int(seed), waypoints=waypoint_count,
                      ramp_ticks_min=int(min_ramp), ramp_ticks_max=int(max_ramp),
                      control_budget=int(budget), seeded=True)
    return commands, parameters


def make_plan(seeds=DEFAULT_SEEDS, budget=DEFAULT_BUDGET):
    jobs = []
    per_seed_hashes = {}
    for seed in map(int, seeds):
        seen = set()
        for pattern in PATTERNS:
            commands, parameters = commands_for(pattern, seed, budget)
            digest = hashlib.sha256(commands.tobytes()).hexdigest()
            if digest in seen:
                raise AssertionError(f"Duplicate V3.4 patterns for seed {seed}: {pattern}")
            seen.add(digest)
            jobs.append(dict(pattern=pattern, seed=seed, commands=commands,
                             parameters=parameters, command_sha256=digest))
        per_seed_hashes[str(seed)] = len(seen)
    return jobs, per_seed_hashes


def _atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def _worker_init(xml_path):
    global _WORKER_MODEL
    try:
        os.nice(15)
    except (AttributeError, OSError):
        pass
    _WORKER_MODEL = mujoco.MjModel.from_xml_path(str(xml_path))


def _measure_job(folder, item, min_free_bytes, poll_s):
    path = Path(folder) / item["file"]
    measured = sweep.measure_trace(_WORKER_MODEL, path, item["commands"],
                                   min_free_bytes=min_free_bytes, poll_s=poll_s)
    sweep._atomic_npz(path, tcp=measured["tcp"], ctrl=measured["ctrl"],
                      physics_dt=measured["physics_dt"], control_dt=measured["control_dt"])
    return dict(pattern=item["pattern"], seed=item["seed"], file=item["file"],
                control_steps=len(item["commands"]), tcp_samples=len(measured["tcp"]),
                elapsed_s=measured["elapsed_s"], paused_s=measured["paused_s"],
                ram_pauses=measured["ram_pauses"], command_sha256=item["command_sha256"],
                parameters=item["parameters"])


def run(folder, *, source=SOURCE, seeds=DEFAULT_SEEDS, budget=DEFAULT_BUDGET,
        workers=DEFAULT_WORKERS, smoke=False, resume=False,
        min_free_bytes=MEMORY_FLOOR_BYTES, poll_s=POLL_S, selected_patterns=None):
    wall_started = time.monotonic()
    folder, source = Path(folder), Path(source).resolve()
    source_xml = source / "robot.xml"
    source_manifest_path = source / "sweep.json"
    if not source_xml.is_file() or not source_manifest_path.is_file():
        raise FileNotFoundError("Expected the completed V3.1 source run and robot.xml.")
    source_manifest = json.loads(source_manifest_path.read_text())
    if source_manifest.get("status") != "measured":
        raise ValueError("V3.1 source run is incomplete.")
    seeds = tuple(map(int, seeds))[:1] if smoke else tuple(map(int, seeds))
    effective_budget = min(int(budget), 40) if smoke else int(budget)
    effective_workers = min(int(workers), 6)
    if effective_workers < 1:
        raise ValueError("workers must be at least one")
    manifest_path = folder / "sweep.json"
    prior_wall_elapsed = 0.0
    if folder.exists() and not resume:
        raise FileExistsError(f"Use a new V3.4 folder or pass --resume: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        prior_wall_elapsed = float(manifest.get("wall_elapsed_s", 0.0))
        if (not resume or manifest.get("version") != VERSION or
                manifest.get("model_sha256") != sweep._sha(source_xml) or
                manifest.get("seeds") != list(seeds) or manifest.get("control_budget") != effective_budget or
                manifest.get("smoke") != smoke or manifest.get("patterns") != list(PATTERNS)):
            raise ValueError("Resume must match model, patterns, seeds, budget and smoke mode.")
    else:
        shutil.copyfile(source_xml, folder / "robot.xml")
        model = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))
        if not np.isclose(model.actuator_ctrlrange[0, 1], .2, atol=1e-9):
            raise ValueError("V3.4 requires the V3.1 model with 0.2 N·m control limit.")
        jobs, uniqueness = make_plan(seeds, effective_budget)
        manifest = dict(version=VERSION, status="running", started_at=datetime.now(timezone.utc).isoformat(),
                        source=str(source), source_model_sha256=sweep._sha(source_xml),
                        model_sha256=sweep._sha(source_xml), source_sweep_sha256=sweep._sha(source_manifest_path),
                        control_budget=effective_budget, control_dt_s=.01,
                        physics_dt_s=float(model.opt.timestep), edge_m=.01, radius_m=float(source_manifest["radius_m"]),
                        seeds=list(seeds), smoke=smoke, patterns=list(PATTERNS), labels=LABELS,
                        pattern_unique_command_hashes=uniqueness, workers=effective_workers,
                        worker_nice=15, blas_threads=1, memory_floor_bytes=min_free_bytes,
                        jobs=[dict(pattern=j["pattern"], seed=j["seed"], steps=len(j["commands"]),
                                   file=f"{j['pattern']}-seed{j['seed']}.npz", parameters=j["parameters"],
                                   command_sha256=j["command_sha256"]) for j in jobs],
                        traces=[], pauses=0)
        _atomic_json(manifest_path, manifest)
    jobs, uniqueness = make_plan(seeds, effective_budget)
    for item in jobs:
        item["file"] = f"{item['pattern']}-seed{item['seed']}.npz"
    selected = set(selected_patterns or PATTERNS)
    unknown = selected.difference(PATTERNS)
    if unknown:
        raise ValueError(f"Unknown V3.4 patterns: {sorted(unknown)}")
    done = {(r["pattern"], int(r["seed"])) for r in manifest.get("traces", [])}
    missing = [item for item in jobs if item["pattern"] in selected and
               ((item["pattern"], item["seed"]) not in done or
                not (folder / item["file"]).is_file() or
                (resume and any(r["pattern"] == item["pattern"] and
                                int(r["seed"]) == item["seed"] and
                                r["command_sha256"] != item["command_sha256"]
                                for r in manifest.get("traces", []))))]
    print(f"[V3.4] {len(PATTERNS)} Muster × {len(seeds)} Seeds = {len(jobs)} Jobs; "
          f"{len(missing)} offen, {effective_workers} MuJoCo-Worker, RAM-Schwelle 1,5 GB", flush=True)
    if missing:
        with ProcessPoolExecutor(max_workers=effective_workers, initializer=_worker_init,
                                 initargs=(folder / "robot.xml",)) as pool:
            futures = {pool.submit(_measure_job, folder, item, min_free_bytes, poll_s): item for item in missing}
            for future in as_completed(futures):
                record = future.result()
                key = (record["pattern"], record["seed"])
                manifest["traces"] = [r for r in manifest.get("traces", [])
                                      if (r["pattern"], int(r["seed"])) != key] + [record]
                manifest["jobs"] = [dict(j, command_sha256=record["command_sha256"],
                                         parameters=record["parameters"])
                                    if j["pattern"] == record["pattern"] and
                                       int(j["seed"]) == int(record["seed"]) else j
                                    for j in manifest["jobs"]]
                manifest["pauses"] += int(record["ram_pauses"])
                manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
                _atomic_json(manifest_path, manifest)
                print(f"[V3.4] Fertig {record['pattern']} seed {record['seed']} · "
                      f"{record['elapsed_s']:.1f} s", flush=True)
    manifest["status"] = "measured"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    manifest["total_measurement_s"] = float(sum(r["elapsed_s"] for r in manifest["traces"]))
    manifest["pauses"] = sum(int(r["ram_pauses"]) for r in manifest["traces"])
    current_wall = float(time.monotonic() - wall_started)
    wall_runs = manifest.get("wall_runs_s")
    if not isinstance(wall_runs, list):
        wall_runs = [prior_wall_elapsed] if prior_wall_elapsed else []
    wall_runs.append(current_wall)
    manifest["wall_runs_s"] = wall_runs
    manifest["wall_elapsed_s"] = float(sum(wall_runs))
    _atomic_json(manifest_path, manifest)
    return manifest


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path,
                        default=Path("logs/conti/experiments/sweep-v3.4-patterns-20261228"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--patterns", nargs="+", choices=PATTERNS,
                        help="Only schedule these patterns; useful for targeted remeasurement with --resume.")
    parser.add_argument("--min-free-gib", type=float, default=MEMORY_FLOOR_BYTES / 1e9)
    parser.add_argument("--poll-s", type=int, default=POLL_S)
    args = parser.parse_args()
    result = run(args.out, source=args.source, seeds=args.seeds, budget=args.budget,
                 workers=args.workers, smoke=args.smoke, resume=args.resume,
                 min_free_bytes=int(args.min_free_gib * 1e9), poll_s=args.poll_s,
                 selected_patterns=args.patterns)
    print(f"[V3.4] Ergebnis · {args.out / 'sweep.json'} · {result['status']} · "
          f"{len(result['traces'])} Spuren", flush=True)


if __name__ == "__main__":
    cli()
