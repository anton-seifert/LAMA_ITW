"""Resolve measured workspace artifacts before any Validation or training work."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

import numpy as np

from robots.conti import sweep, voxels, workspace
from robots.conti.workspace_artifact import load as load_artifact, write as write_artifact
from shared.paths import project_path

BUNDLED = Path(__file__).with_name("workspace_v2.json")
CACHE = "logs/conti/workspaces"


def _key(config, edge_mm):
    spec = dict(workspace_schema=1, physics=workspace.mechanical_signature(config),
                goal_distance=config["goal_distance"], edge_mm=float(edge_mm),
                sweep_version=sweep.VERSION)
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]


def _remember(pointer, path):
    pointer.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=pointer.parent, mode="w", delete=False) as tmp:
        tmp.write(str(path.resolve()))
    Path(tmp.name).replace(pointer)


def last_map(root=None):
    pointer = project_path(root or CACHE) / "last.txt"
    if not pointer.is_file() or not (path := Path(pointer.read_text().strip())).is_file():
        raise ValueError("No previous measured arm. Use --reuse PATH or omit --reuse.")
    return path


def recording_for(path):
    """Derived grids share the original recording without duplicating sweep data."""
    source = path.parent / "recording.txt"
    return Path(source.read_text().strip()) if source.exists() else path.parent


def _reuse(config, path, workers):
    work = load_artifact(path)
    sig = workspace.mechanical_signature(config)
    radius = sum(config["arm_parameters"]["lengths_m"])
    model = work["model"]
    if not np.isclose(model["radius_m"], radius):
        raise ValueError("Arm length changed. Run without --reuse to measure a new workspace.")
    if model["physics"] != sig or not np.isclose(model["goal_distance_m"], config["goal_distance"]):
        print("[Reuse] Different physics or success radius. Keeping measured cells only. "
              "Results are explicitly marked as transfer.", flush=True)
        bank = work["starts"]["poses"]
        if model["physics"] != sig:
            bank = workspace.measure_starts(config, workers)
        work = workspace.transfer(work, config, bank)
    return workspace.attach_work(config, work)


def _recording(root, signature):
    files = [*root.glob("*/sweep.json"), *root.glob("recordings/*/sweep.json")]
    for path in sorted(files, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        meta = json.loads(path.read_text())
        if (meta.get("version") == sweep.VERSION and meta.get("mechanics", meta.get("physics")) == signature
                and all((path.parent / f"{name}.npz").is_file() for name in meta["names"])):
            return path.parent
    return None


def _measure(root, config, workers):
    bank = workspace.measure_starts(config, workers)
    directory = root / "recordings"
    directory.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        pending = Path(tmp) / "measurement"
        sweep.scan(pending, workers, config)
        (pending / "starts.json").write_text(json.dumps(bank, allow_nan=False))
        folder = directory / uuid4().hex[:16]
        pending.rename(folder)
    return folder, bank


def _cached_bank(folder):
    if (folder / "starts.json").exists():
        return json.loads((folder / "starts.json").read_text())
    if (folder / "workspace.json").exists():
        return load_artifact(folder / "workspace.json")["starts"]["poses"]
    return None


def resolve(config, *, exact=None, reuse=None, resweep=False, edge_mm=None,
            workers=4, root=None):
    """Return a measured artifact; this resolver never creates Validation splits."""
    root = project_path(root or CACHE)
    if workers < 1:
        raise ValueError("Expected at least one sweep worker.")
    if sum((reuse is not None, exact is not None, resweep)) > 1:
        raise ValueError("Choose only one of --workspace, --reuse or --resweep.")
    if (reuse is not None or exact is not None) and edge_mm is not None:
        raise ValueError("Explicit maps already define their grid.")
    if reuse is not None:
        path = last_map(root) if reuse == "last" else project_path(reuse)
        print(f"[Reuse] {path}", flush=True)
        return _reuse(config, path, workers)
    if exact is not None:
        path = project_path(exact)
        work = workspace.attach(config, path)
        if not work.get("occupancy", {}).get("provenance", {}).get("transfer"):
            _remember(root / "last.txt", path)
        print(f"[Workspace] Explicit artifact · {path}", flush=True)
        return work

    edge_mm = 10. if edge_mm is None else edge_mm
    radius = sum(config["arm_parameters"]["lengths_m"])
    if not 0 < edge_mm <= radius * 1000:
        raise ValueError("Expected 0 < edge-mm <= arm length in mm.")
    if radius * 1000 / edge_mm > 200:
        raise ValueError(f"Grid too large. Increase --edge-mm to at least {radius*1000/200:g}.")
    key = _key(config, edge_mm)
    folder = root / key
    pointer = root / f"{key}.txt"
    path = Path(pointer.read_text().strip()) if pointer.exists() else folder / "workspace.json"
    if not resweep and path.is_file():
        work = workspace.attach(config, path)
        if work["occupancy"]["provenance"].get("sweep_version") != sweep.VERSION:
            raise ValueError("Unexpected workspace in measured cache. Use --resweep.")
        print(f"[Workspace] Exact match · {path} · {path.with_name('map.html')}", flush=True)
        _remember(root / "last.txt", path)
        return work

    signature = workspace.mechanical_signature(config)
    root.mkdir(parents=True, exist_ok=True)
    source = None if resweep else _recording(root, signature)
    bundled = None
    if not resweep and edge_mm == 10 and BUNDLED.exists():
        candidate = load_artifact(BUNDLED)
        if (candidate["model"]["physics"] == signature
                and np.isclose(candidate["model"]["radius_m"], radius)
                and np.isclose(candidate["model"]["goal_distance_m"], config["goal_distance"])):
            bundled = candidate
    with TemporaryDirectory(dir=root) as tmp:
        pending = Path(tmp) / "map"
        pending.mkdir()
        excluded = []
        if bundled is not None and source is None:
            print(f"[Workspace] Bundled measured map · {BUNDLED}", flush=True)
            work = workspace.attach_work(config, bundled)
        else:
            if source is None:
                print(f"[Workspace] Measuring arm · {radius*1000:g} mm · "
                      f"{config['max_control_torque_nm']:g} N·m · {workers} workers", flush=True)
                source, bank = _measure(root, config, workers)
            else:
                print(f"[Workspace] Matching sweep · {source}", flush=True)
                bank = _cached_bank(source) or workspace.measure_starts(config, workers)
            print(f"[Workspace] Rebuilding measured grid · {edge_mm:g} mm", flush=True)
            data = voxels.build(source, edge=edge_mm / 1000, excluded=excluded)
            (pending / "recording.txt").write_text(str(source.resolve()))
            work = workspace.complete(data, config, bank)
        write_artifact(pending / "workspace.json", work)
        workspace.write_map(pending, work, excluded=excluded)
        if folder.exists():
            folder = root / f"{key}-{uuid4().hex[:8]}"
        pending.rename(folder)
    path = folder / "workspace.json"
    _remember(pointer, path)
    _remember(root / "last.txt", path)
    print(f"[Workspace] Saved measured artifact · {path} · {folder / 'map.html'}", flush=True)
    return work
