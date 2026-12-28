"""Resolve one versioned sweep workspace, with offline reuse and grid re-derivation."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Any

for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_variable] = "1"

import numpy as np

from robots.conti import arm_workspace, voxels, workspace, workspace_artifact, workspace_hull
from robots.conti.sweep_v3_4_hull_compare import straight_lengths
from robots.conti.workspace_artifact import load as load_artifact, write as write_artifact
from shared.paths import project_path

CACHE = "logs/conti/workspaces"
RAW_VERSION = "3.5-7-traces-1"
RAW_NAMES = ("slow_shared", "slow_independent", "fast_shared", "fast_independent",
             "burst_seed20261231", "burst_seed20261232", "burst_seed20261233")
BURST_SEEDS = (20261231, 20261232, 20261233)
MEMORY_FLOOR_BYTES = int(1.5e9)
MEMORY_POLL_S = 60
_RAW_WORKER_MODEL = None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _remember(pointer: Path, path: Path) -> None:
    pointer.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=pointer.parent, mode="w", delete=False) as tmp:
        tmp.write(str(path.resolve()))
    Path(tmp.name).replace(pointer)


def last_map(root: str | Path | None = None) -> Path:
    root = project_path(root or CACHE)
    pointer = root / "last.txt"
    if not pointer.is_file():
        raise ValueError("Kein Workspace gespeichert. Erst sweep oder train --arm --prepare-only ausführen.")
    path = Path(pointer.read_text().strip())
    if not path.is_file():
        raise ValueError(f"Workspace-Verweis ist veraltet: {path}")
    return path


def _read_trace(entry: dict[str, Any]) -> np.ndarray:
    with np.load(entry["path"]) as archive:
        if "tcp" not in archive.files:
            raise ValueError(f"Sweep-Spur enthält keine TCP-Samples: {entry['path']}")
        points = np.asarray(archive["tcp"], dtype=np.float64)
        if "ctrl" in archive.files:
            control = np.asarray(archive["ctrl"], dtype=np.float64)
            if (control.ndim != 2 or control.shape[1] != 4 or not np.isfinite(control).all()
                    or control.shape[0] != entry.get("control_steps")):
                raise ValueError(f"Sweep-Kontrollen sind ungültig: {entry['path']}")
            limit = entry.get("motor_limit_nm")
            if limit is not None and (control.min() < -1e-8 or control.max() > float(limit) + 1e-8):
                raise ValueError(f"Sweep-Kontrollen überschreiten das Modelllimit: {entry['path']}")
        if "physics_dt" in archive.files and entry.get("physics_dt_s") is not None:
            if not np.isclose(float(archive["physics_dt"]), float(entry["physics_dt_s"]), atol=1e-12):
                raise ValueError(f"Sweep-Physikperiode passt nicht zum Raw-Manifest: {entry['path']}")
        if "control_dt" in archive.files and entry.get("control_dt_s") is not None:
            if not np.isclose(float(archive["control_dt"]), float(entry["control_dt_s"]), atol=1e-12):
                raise ValueError(f"Sweep-Controlperiode passt nicht zum Raw-Manifest: {entry['path']}")
        if entry.get("tcp_samples") is not None and len(points) != entry["tcp_samples"]:
            raise ValueError(f"TCP-Samplezahl passt nicht zum Raw-Manifest: {entry['path']}")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"TCP-Spur muss Form (n, 3) haben: {entry['path']}")
    return points


def _raw_entries(root: Path, model_sha: str) -> list[dict[str, Any]] | None:
    pointer = root / "raw-v3.5/last.txt"
    candidates = []
    if pointer.is_file():
        candidates.append(Path(pointer.read_text().strip()))
    raw_root = root / "raw-v3.5"
    if raw_root.is_dir():
        candidates.extend(sorted((path for path in raw_root.iterdir() if path.is_dir()),
                                 key=lambda path: path.stat().st_mtime_ns, reverse=True))
    seen = set()
    for folder in candidates:
        if folder in seen:
            continue
        seen.add(folder)
        manifest_path = folder / "sweep.json"
        if not manifest_path.is_file():
            continue
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        if (manifest.get("version") != RAW_VERSION or manifest.get("status") != "measured"
                or manifest.get("model_sha256") != model_sha or manifest.get("names") != list(RAW_NAMES)):
            continue
        xml_path = folder / "robot.xml"
        if not xml_path.is_file() or _fingerprint(xml_path) != model_sha:
            continue
        entries = []
        valid = True
        for record in manifest.get("traces", []):
            path = folder / record.get("file", "")
            if not path.is_file() or _fingerprint(path) != record.get("trace_sha256"):
                valid = False
                break
            name = record.get("name")
            if name not in RAW_NAMES:
                valid = False
                break
            entry = dict(record, run_id=folder.name, source_version=RAW_VERSION,
                         manifest_sha256=_sha256(raw), model_sha256=model_sha,
                         path=path, robot_xml=xml_path,
                         motor_limit_nm=manifest.get("motor_limit_nm"),
                         physics_dt_s=manifest.get("physics_dt_s"),
                         control_dt_s=manifest.get("control_dt_s"))
            entry["seed"] = record.get("parameters", {}).get("seed")
            entry["pattern"] = ("burst_hold_random" if name.startswith("burst_seed") else None)
            _read_trace(entry)
            entries.append(entry)
        if valid and tuple(sorted(row["name"] for row in entries)) == tuple(sorted(RAW_NAMES)):
            return sorted(entries, key=lambda row: RAW_NAMES.index(row["name"]))
    return None


def _raw_worker_init(xml_path: str) -> None:
    global _RAW_WORKER_MODEL
    try:
        os.nice(15)
    except (AttributeError, OSError):
        pass
    import mujoco

    _RAW_WORKER_MODEL = mujoco.MjModel.from_xml_path(xml_path)


def _raw_worker_measure(folder: str, job: dict[str, Any]) -> dict[str, Any]:
    from robots.conti import sweep_v3_1

    if not np.isclose(_RAW_WORKER_MODEL.actuator_ctrlrange[0, 1], job["motor_limit_nm"], atol=1e-10):
        raise ValueError("Raw worker loaded a model with a different motor limit.")
    path = Path(folder) / job["file"]
    measured = sweep_v3_1.measure_trace(_RAW_WORKER_MODEL, path, job["commands"],
                                         min_free_bytes=MEMORY_FLOOR_BYTES,
                                         poll_s=MEMORY_POLL_S)
    sweep_v3_1._atomic_npz(path, tcp=measured["tcp"], ctrl=measured["ctrl"],
                           physics_dt=measured["physics_dt"], control_dt=measured["control_dt"])
    return {"name": job["name"], "file": path.name,
            "control_steps": len(job["commands"]), "tcp_samples": len(measured["tcp"]),
            "elapsed_s": measured["elapsed_s"], "paused_s": measured["paused_s"],
            "ram_pauses": measured["ram_pauses"], "trace_sha256": _fingerprint(path),
            "parameters": job["parameters"]}


def raw_plan(limit_nm: float) -> list[tuple[str, np.ndarray, dict[str, Any]]]:
    """Build the exact 4 triangular + 3 seeded burst profiles for this limit."""
    from robots.conti import sweep_v3_1, sweep_v3_4_patterns

    jobs = []
    for speed in ("slow", "fast"):
        for coupling in ("shared", "independent"):
            name = f"{speed}_{coupling}"
            commands = sweep_v3_1.triangle_commands(limit_nm, speed=speed, coupling=coupling)
            jobs.append((name, commands, {"family": "v3.1-triangle", "speed": speed,
                                           "coupling": coupling,
                                           "preloads": list(sweep_v3_1.PRELOADS)}))
    for seed in BURST_SEEDS:
        commands, parameters = sweep_v3_4_patterns.commands_for(
            "burst_hold_random", seed, budget=2000, limit_nm=limit_nm)
        jobs.append((f"burst_seed{seed}", commands, {"family": "v3.4-random-burst", **parameters}))
    if tuple(item[0] for item in jobs) != RAW_NAMES:
        raise AssertionError("Unexpected v3.5 trace names or order.")
    return jobs


def _measure_raw(config: dict[str, Any], root: Path, workers: int) -> list[dict[str, Any]]:
    """Record all four V3.1 triangular and three V3.4 burst traces on this model."""
    from datetime import datetime, timezone
    model_sha = workspace.mechanical_signature(config)["effective_xml_sha256"]
    raw_root = root / "raw-v3.5"
    raw_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    folder = raw_root / f"{model_sha[:16]}-{timestamp}-{os.getpid()}"
    folder.mkdir(exist_ok=False)
    xml_path = Path(config["robot_model_path"])
    (folder / "robot.xml").write_bytes(xml_path.read_bytes())
    if _fingerprint(folder / "robot.xml") != model_sha:
        raise ValueError("Copied arm XML does not match the effective model checksum.")
    limit = float(config["max_control_torque_nm"])
    if not np.isclose(limit, config["max_control_torque_nm"], atol=1e-10):
        raise ValueError("Generated arm XML and configured motor limit disagree.")
    jobs = raw_plan(limit)
    manifest = {
        "version": RAW_VERSION, "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "model_sha256": model_sha, "physics": workspace.mechanical_signature(config),
        "radius_m": float(sum(config["arm_parameters"]["lengths_m"])),
        "control_dt_s": float(config["control_timestep_s"]),
        "physics_dt_s": float(config["arm_parameters"]["timestep_s"]), "motor_limit_nm": limit,
        "names": list(RAW_NAMES), "workers": int(workers), "worker_nice": 15,
        "device": "cpu", "blas_threads": 1, "memory_floor_bytes": MEMORY_FLOOR_BYTES,
        "jobs": [{"name": name, "file": f"{name}.npz", "control_steps": len(commands),
                  "parameters": parameters} for name, commands, parameters in jobs],
        "traces": [],
    }
    manifest_path = folder / "sweep.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"[Workspace] Neuaufnahme {len(jobs)} Spuren · {workers} Worker nice +15 · "
          f"RAM-Pause unter {MEMORY_FLOOR_BYTES/1e9:.1f} GB", flush=True)
    started = time.monotonic()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                             initializer=_raw_worker_init,
                             initargs=(str(folder / "robot.xml"),)) as pool:
        for name, commands, parameters in jobs:
            job = {"name": name, "file": f"{name}.npz", "commands": commands,
                   "motor_limit_nm": limit,
                   "parameters": parameters}
            print(f"[Workspace] Start {name} · {len(commands):,} Kontrollschritte · "
                  f"{workers} CPU-Worker", flush=True)
            record = pool.submit(_raw_worker_measure, str(folder), job).result()
            manifest["traces"].append(record)
            manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
            manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
            print(f"[Workspace] Fertig {name} · {record['tcp_samples']:,} TCP · "
                  f"{record['elapsed_s']:.1f} s", flush=True)
    manifest["status"] = "measured"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    manifest["elapsed_s"] = time.monotonic() - started
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    _remember(raw_root / "last.txt", manifest_path)
    return _raw_entries(root, model_sha) or []


def _cache_key(config: dict[str, Any], edge_mm: float, entries: list[dict[str, Any]]) -> str:
    body = {
        "schema": workspace_artifact.SCHEMA_VERSION,
        "physics": workspace.mechanical_signature(config),
        "goal_distance_m": float(config["goal_distance"]),
        "edge_mm": float(edge_mm),
        "hull_algorithm": workspace_hull.HULL_ALGORITHM,
        "hull_defaults": workspace_hull.DEFAULTS,
        "sources": [{key: entry[key] for key in ("run_id", "name", "manifest_sha256", "trace_sha256", "model_sha256")}
                    for entry in entries],
    }
    return _sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())[:24]


def _compatible_starts(config: dict[str, Any], source_root: Path,
                       cache_root: Path | None = None) -> list[dict[str, Any]] | None:
    expected = workspace.mechanical_signature(config)
    goal = float(config["goal_distance"])
    roots = source_root / "logs/conti/workspaces"
    paths = list(roots.glob("*/workspace.json")) if roots.is_dir() else []
    if cache_root is not None and cache_root.is_dir():
        paths.extend(cache_root.glob("*/workspace.json"))
    paths = sorted(set(paths), key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for path in paths:
        try:
            artifact = load_artifact(path)
        except (ValueError, OSError, KeyError, TypeError):
            continue
        model = artifact.get("model", {})
        poses = artifact.get("starts", {}).get("poses")
        if (model.get("physics") == expected and np.isclose(model.get("goal_distance_m", -1), goal)
                and isinstance(poses, list) and len(poses) == 20):
            return poses
    return None


def _grid_total(radius: float, edge: float) -> int:
    return int(voxels.grid(radius, edge)[0].sum())


def _replay_manifest(entries: list[dict[str, Any]], model_sha: str,
                     radius: float, physics: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": "3.5-workspace-pipeline",
        "status": "measured_and_derived",
        "model_sha256": model_sha,
        "physics": physics,
        "radius_m": radius,
        "source_runs": [{key: value for key, value in entry.items() if key not in ("path", "robot_xml")}
                        for entry in entries],
        "replay_traces": [
            {"name": entry["name"], "trace_path": str(entry["path"].resolve()),
             "robot_xml": str(entry["robot_xml"].resolve()),
             "source_version": entry["source_version"], "seed": entry.get("seed")}
            for entry in entries
        ],
    }


def _derive_artifact(config: dict[str, Any], edge_mm: float, entries: list[dict[str, Any]],
                     start_bank: list[dict[str, Any]], length_mm: float, key: str) -> dict[str, Any]:
    edge_m = edge_mm / 1000.0

    def samples():
        for entry in entries:
            yield _read_trace(entry)

    derived = workspace_hull.derive(samples(), edge_m, sum(config["arm_parameters"]["lengths_m"]),
                                    length_mm, options=workspace_hull.DEFAULTS)
    growth = {}
    for entry, count in zip(entries, derived["per_trace_cell_growth"].values(), strict=True):
        growth[entry["name"]] = int(count)
    source_runs = [{key: entry[key] for key in
                    ("run_id", "name", "pattern", "seed", "source_version", "manifest_sha256",
                     "trace_sha256", "model_sha256", "control_steps") if key in entry}
                   for entry in entries]
    derivation = {
        "method": "measured-tcp+r-z-pchip-adaptive-rotation-v1",
        "cache_key": key,
        "source_runs": source_runs,
        "radial_coordinate": "r=hypot(x,y)",
        "angle_rule": "floor(degrees(atan2(r,z))); 1-degree bins; empty bins stay empty",
        "cell_center_rule": "floor(xyz/edge_m), then cell centers within L",
        "layers": ["measured_cells", "rotated_cells", "hull_cells", "workspace_cells"],
        "hull_options": workspace_hull.DEFAULTS,
        "length_reference": {"length_mm": round(float(length_mm), 9),
                             "basis": "qpos_spring_zero_gravity",
                             "source": "boundary_0_center to tcp"},
        "outside_length_diagnostics": {
            "measured_cell_centers": int(derived["direct_centers_outside_length"]),
            "rotated_cell_centers": int(derived["rotated_outside_length"]),
            "hull_cell_centers": int(derived["hull_outside_length"]),
        },
    }
    return workspace_artifact.create(
        physics=workspace.mechanical_signature(config),
        radius_m=sum(config["arm_parameters"]["lengths_m"]), edge_m=edge_m,
        cells=derived["measured_cells"], sample_count=derived["sample_count_inside_sphere"],
        starts=start_bank, goal_distance_m=config["goal_distance"],
        total_cells=_grid_total(sum(config["arm_parameters"]["lengths_m"]), edge_m),
        growth=growth, sweep_version=3,
        rotated_cells=derived["rotated_cells"], hull_cells=derived["hull_cells"],
        folded_rz_cells=derived["folded_rz_cells"], signed_xz_cells=derived["signed_xz_cells"],
        derivation=derivation,
    )


def _write_bundle(folder: Path, artifact: dict[str, Any], entries: list[dict[str, Any]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    write_artifact(folder / "workspace.json", artifact)
    physics = artifact["model"]["physics"]
    manifest = _replay_manifest(entries, artifact["model"]["model_sha256"],
                                artifact["model"]["radius_m"], physics)
    (folder / "sweep.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    workspace.write_map(folder, artifact)
    return folder / "workspace.json"


def _legacy_fallback(config, *, exact, reuse, resweep, edge_mm, workers, root):
    return arm_workspace.resolve(config, exact=exact, reuse=reuse, resweep=resweep,
                                 edge_mm=edge_mm, workers=workers, root=root)


def resolve(config: dict[str, Any], *, exact: str | Path | None = None,
            reuse: str | Path | None = None, resweep: bool = False,
            edge_mm: float | None = None, workers: int = 1,
            root: str | Path | None = None,
            source_root: str | Path | None = None) -> dict[str, Any]:
    """Resolve an exact map, a derived cache, or fresh raw measurements."""
    if workers < 1:
        raise ValueError("Mindestens ein Sweep-Worker ist erforderlich.")
    if sum((reuse is not None, exact is not None, resweep)) > 1:
        raise ValueError("Nur eines von --workspace, --reuse und --force ist erlaubt.")
    if (reuse is not None or exact is not None) and edge_mm is not None:
        raise ValueError("Explizite Karten enthalten bereits ihr Raster.")
    root = project_path(root or CACHE)
    source_root = Path(source_root).resolve() if source_root is not None else Path(__file__).resolve().parents[2]
    if exact is not None or reuse is not None:
        return _legacy_fallback(config, exact=exact, reuse=reuse, resweep=False,
                                edge_mm=None, workers=workers, root=root)

    edge_mm = 10.0 if edge_mm is None else float(edge_mm)
    radius_m = float(sum(config["arm_parameters"]["lengths_m"]))
    if not np.isfinite(edge_mm) or not 0 < edge_mm <= radius_m * 1000:
        raise ValueError("Erwartet wird 0 < --edge-mm <= Armlänge in mm.")
    if radius_m * 1000 / edge_mm > 200:
        raise ValueError(f"Raster zu groß. Mindestens --edge-mm {radius_m*1000/200:g} wählen.")

    model_sha = workspace.mechanical_signature(config)["effective_xml_sha256"]
    entries = None if resweep else _raw_entries(root, model_sha)
    if not entries:
        entries = _measure_raw(config, root, workers)
    if len(entries) != len(RAW_NAMES):
        raise ValueError("Neuer Sweep-Cache ist unvollständig; verwende --force für einen neuen Versuch.")

    length_mm = float(straight_lengths(entries[0]["robot_xml"])["length_mm"])
    if not np.isclose(length_mm / 1000.0, radius_m, atol=1e-8):
        raise ValueError("qpos_spring length differs from the arm radius in this profile.")
    key = _cache_key(config, edge_mm, entries)
    folder = root / key
    path = folder / "workspace.json"
    if not resweep and path.is_file():
        artifact = load_artifact(path)
        if artifact["occupancy"]["provenance"]["layer_derivation"].get("cache_key") != key:
            raise ValueError("Workspace cache identity mismatch; use --force to rebuild.")
        result = workspace.attach_work(config, artifact)
        _remember(root / "last.txt", path)
        print(f"[Workspace] Exact cache · {path}", flush=True)
        return result

    start_bank = _compatible_starts(config, source_root, cache_root=root)
    if start_bank is None:
        start_bank = workspace.measure_starts(config, workers)
    print(f"[Workspace] Deriving {edge_mm:g} mm grid from {len(entries)} stored TCP traces", flush=True)
    artifact = _derive_artifact(config, edge_mm, entries, start_bank, length_mm, key)
    result = workspace.attach_work(config, artifact)
    if folder.exists():
        folder = root / f"{key}-force-{int(time.time())}"
        path = folder / "workspace.json"
    _write_bundle(folder, artifact, entries)
    _remember(root / f"{key}.txt", path)
    _remember(root / "last.txt", path)
    print(f"[Workspace] Saved · measured={len(artifact['occupancy']['measured_cells'])} · "
          f"rotated={len(artifact['occupancy']['rotated_cells'])} · "
          f"hull={len(artifact['occupancy']['hull_cells'])} · "
          f"final={len(artifact['occupancy']['workspace_cells'])} · {path}", flush=True)
    return result

