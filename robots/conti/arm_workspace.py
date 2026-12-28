"""Resolve a measured workspace before starting any arm training or W&B run."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

import numpy as np

from robots.conti import sweep, voxels, workspace
from shared.paths import project_path

BUNDLED = Path(__file__).with_name("workspace_v2.json")
CACHE = "logs/conti/workspaces"


def _key(config, edge_mm, holdout):
    spec = dict(physics=workspace.mechanical_signature(config), goal_distance=config["goal_distance"],
                edge_mm=float(edge_mm), holdout=float(holdout),
                sweep_version=sweep.VERSION, split_version=voxels.VERSION)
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
    """Derived grids share the original recording without duplicating hundreds of MB."""
    source = path.parent / "recording.txt"
    return Path(source.read_text().strip()) if source.exists() else path.parent


def _reuse(config, path, workers):
    work = json.loads(path.read_text())
    sig = workspace.mechanical_signature(config)
    if work.get("reused_from"):
        raise ValueError("Use the original measured workspace, not a transfer snapshot.")
    if work["physics"] != sig or work["goal_distance"] != config["goal_distance"]:
        if not np.isclose(sum(config["arm_parameters"]["lengths_m"]), work["radius_m"]):
            raise ValueError("Arm length changed. Run without --reuse to measure a new workspace.")
        print("[Reuse] Different physics or success radius. Keeping targets only. "
              "Reachability unverified. Results are marked as transfer.", flush=True)
        work["reused_from"] = dict(physics=work["physics"], goal_distance=work["goal_distance"],
                                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if work["physics"] != sig:
            work["starts"] = workspace.measure_starts(config, workers)
        work["physics"] = sig
        work["goal_distance"] = config["goal_distance"]
    return workspace.attach_work(config, work)


def _recording(root, signature):
    # Older caches kept recordings directly next to their first voxel grid.
    files = [*root.glob("*/sweep.json"), *root.glob("recordings/*/sweep.json")]
    for path in sorted(files, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        meta = json.loads(path.read_text())
        if (meta.get("version") == sweep.VERSION and meta.get("mechanics", meta["physics"]) == signature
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
        # Persist a successful sweep even if this grid or goal radius turns out to be unsuitable.
        folder = directory / uuid4().hex[:16]
        pending.rename(folder)
    return folder, bank


def _cached_bank(folder):
    if (folder / "starts.json").exists():
        return json.loads((folder / "starts.json").read_text())
    if (folder / "workspace.json").exists():
        return json.loads((folder / "workspace.json").read_text())["starts"]
    return None


def resolve(config, *, exact=None, reuse=None, resweep=False, edge_mm=None, holdout=None,
            workers=4, root=None):
    """Automatically reuse matching physics. Transferred maps never enter the measured cache."""
    root = project_path(root or CACHE)
    if workers < 1:
        raise ValueError("Expected at least one sweep worker.")
    if sum((reuse is not None, exact is not None, resweep)) > 1:
        raise ValueError("Choose only one of --workspace, --reuse or --resweep.")
    if (reuse is not None or exact is not None) and (edge_mm is not None or holdout is not None):
        raise ValueError("Explicit maps already define their grid and holdouts.")
    if reuse is not None:
        path = last_map(root) if reuse == "last" else project_path(reuse)
        print(f"[Reuse] {path}", flush=True)
        return _reuse(config, path, workers)
    if exact is not None:
        path = project_path(exact)
        work = workspace.attach(config, path)
        if not work.get("reused_from"):
            _remember(root / "last.txt", path)
        print(f"[Workspace] Explicit map · {path}", flush=True)
        return work

    edge_mm = 10. if edge_mm is None else edge_mm
    holdout = .25 if holdout is None else holdout
    radius = sum(config["arm_parameters"]["lengths_m"])
    if not 0 < holdout < 1 or not 0 < edge_mm <= radius * 1000:
        raise ValueError("Expected 0 < holdout < 1 and 0 < edge-mm <= arm length in mm.")
    if radius * 1000 / edge_mm > 200:
        raise ValueError(f"Grid too large. Increase --edge-mm to at least {radius*1000/200:g}.")
    key = _key(config, edge_mm, holdout)
    folder = root / key
    pointer = root / f"{key}.txt"
    path = Path(pointer.read_text().strip()) if pointer.exists() else folder / "workspace.json"
    if not resweep and path.is_file():
        work = workspace.attach(config, path)
        if work.get("reused_from") or work.get("sweep_version") != sweep.VERSION or work["version"] != voxels.VERSION:
            raise ValueError("Unexpected workspace in measured cache. Use --resweep.")
        print(f"[Workspace] Exact match · {path} · {path.with_name('map.html')}", flush=True)
        _remember(root / "last.txt", path)
        return work

    signature = workspace.mechanical_signature(config)
    root.mkdir(parents=True, exist_ok=True)
    source = None if resweep else _recording(root, signature)
    bundled = None
    if not resweep and edge_mm == 10 and holdout == .25 and BUNDLED.exists():
        ref = json.loads(BUNDLED.read_text())
        if (ref.get("sweep_version") == sweep.VERSION and ref["version"] == voxels.VERSION
                and ref["physics"] == signature):
            bundled = ref
    with TemporaryDirectory(dir=root) as tmp:
        pending = Path(tmp) / "map"
        pending.mkdir()
        excluded = []
        if bundled is not None and source is None:
            print(f"[Workspace] Bundled measurement · {BUNDLED}", flush=True)
            work = workspace.complete(bundled, config, bundled["starts"])
        else:
            if source is None:
                print(f"[Workspace] Measuring arm · {radius*1000:g} mm · "
                      f"{config['max_control_torque_nm']:g} N·m · {workers} workers", flush=True)
                source, bank = _measure(root, config, workers)
            else:
                print(f"[Workspace] Matching sweep · {source}", flush=True)
                bank = _cached_bank(source) or workspace.measure_starts(config, workers)
            print(f"[Workspace] Rebuilding grid · {edge_mm:g} mm · {holdout:.1%} reserved", flush=True)
            data = voxels.build(source, edge=edge_mm / 1000, share=holdout, excluded=excluded)
            (pending / "recording.txt").write_text(str(source.resolve()))
            (pending / "voxels.json").write_text(json.dumps(data, allow_nan=False))
            work = workspace.complete(data, config, bank)
        workspace.attach_work(config, work)
        (pending / "workspace.json").write_text(json.dumps(work, allow_nan=False))
        workspace.write_map(pending, work, excluded=excluded)
        # Keep previous run paths valid even after an explicit resweep.
        if folder.exists():
            folder = root / f"{key}-{uuid4().hex[:8]}"
        pending.rename(folder)
    path = folder / "workspace.json"
    _remember(pointer, path)
    _remember(root / "last.txt", path)
    print(f"[Workspace] Saved · {path} · {folder / 'map.html'}", flush=True)
    return work
