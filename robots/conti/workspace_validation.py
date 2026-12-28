"""Versioned split assignments and target generation over a measured workspace."""

from __future__ import annotations

from collections import deque
from itertools import product
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from robots.conti import arm_workspace, workspace
from robots.conti import workspace_artifact
from robots.conti.workspace_artifact import document as workspace_document
from robots.conti.workspace_artifact import validate as validate_workspace
from shared.paths import project_path


SCHEMA = "lama-itw.conti.workspace-splits"
SCHEMA_VERSION = 1
SPLIT_NAMES = ("train", "fixed", "random", "extended", "test")


def canonical_bytes(document: dict[str, Any]) -> bytes:
    body = {key: value for key, value in document.items() if key != "split_id"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _grow(available, origin, size):
    """Grow by faces in a stable order so existing seeds reproduce their maps."""
    todo = deque([origin])
    region = {origin}
    while todo and len(region) < size:
        x, y, z = todo.popleft()
        for cell in ((x+1, y, z), (x, y+1, z), (x, y, z+1),
                     (x-1, y, z), (x, y-1, z), (x, y, z-1)):
            if cell in available and cell not in region:
                todo.append(cell)
                region.add(cell)
                if len(region) == size:
                    break
    return region


def partition(cells, seed, size=15):
    """Grow one face-connected holdout field per split and quadrant."""
    rng = np.random.default_rng(seed)
    left = set(map(tuple, np.asarray(cells, dtype=int).tolist()))
    result = {key: [] for key in ("fixed", "random", "extended", "test")}
    if size < 5:
        raise ValueError("At least five cells per region required.")
    for sx, sy in product((1, -1), repeat=2):
        available = {cell for cell in left if (cell[0] + .5) * sx > 0 and (cell[1] + .5) * sy > 0}
        for name in result:
            order = sorted(available)
            rng.shuffle(order)
            for origin in order:
                region = _grow(available, origin, size)
                if len(region) == size:
                    result[name].extend(sorted(region))
                    available -= region
                    left -= region
                    break
            else:
                raise ValueError(f"No connected region of {size} cells for {name}. Reduce --region-size.")
    if not left:
        raise ValueError("No training cells left.")
    result["train"] = sorted(left)
    return result


def proportional_partition(cells, seed, share=.25):
    """Distribute the reserved fraction equally across pools and quadrants."""
    if not 0 < share < 1:
        raise ValueError("Expected 0 < holdout share < 1.")
    rng = np.random.default_rng(seed)
    left = set(map(tuple, np.asarray(cells, dtype=int).tolist()))
    result = {key: [] for key in ("fixed", "random", "extended", "test")}
    groups = [{cell for cell in left if (cell[0] + .5) * sx > 0 and (cell[1] + .5) * sy > 0}
              for sx, sy in product((1, -1), repeat=2)]
    target = min(max(5, round(len(left) * share / 16)), (min(map(len, groups)) - 1) // 4)
    if target < 5:
        raise ValueError("Too few cells per quadrant for 4 pools of 5 plus training. Check coverage or use a finer grid.")
    if target <= 20:
        for attempt in range(16):
            try:
                split = partition(cells, seed if not attempt else [seed, attempt], target)
                return split, [target]
            except ValueError:
                if attempt == 15:
                    raise ValueError("Too few connected cells for the requested holdouts. Use a finer grid or reduce --holdout.") from None
    sizes = [len(v) for v in np.array_split(np.arange(target), max(2, round(target / 15)))]
    for available in groups:
        order = sorted(available)
        rng.shuffle(order)
        for size in sizes:
            for name in result:
                while order:
                    origin = order.pop()
                    if origin not in available:
                        continue
                    region = _grow(available, origin, size)
                    if len(region) == size:
                        result[name].extend(sorted(region))
                        available -= region
                        left -= region
                        break
                else:
                    raise ValueError("Workspace too fragmented for the requested fields. Check coverage or reduce the holdout share.")
    result["train"] = sorted(left)
    return result, sizes


def point(cell, edge, radius, rng):
    """Draw a target uniformly inside an upper-hemisphere cell."""
    cell = np.asarray(cell, dtype=int)
    if cell.shape != (3,) or cell[2] < 0 or not 0 < edge <= radius:
        raise ValueError(f"Invalid upper workspace cell {cell.tolist()}.")
    for _ in range(10000):
        xyz = cell * edge + rng.random(3) * edge
        if xyz[2] >= 0 and xyz @ xyz <= radius**2:
            return xyz
    near = np.maximum(cell, -cell - 1) * edge
    slack = radius**2 - near @ near
    if slack > 0:
        width = np.minimum(edge, np.sqrt(slack + near**2) - near)
        for _ in range(256):
            xyz = np.where(cell < 0, -1, 1) * (near + rng.random(3) * width)
            if xyz @ xyz <= radius**2 and (np.floor(xyz / edge) == cell).all():
                return xyz
    raise ValueError(f"No sampled volume in cell {cell.tolist()}.")


def balanced(cells, count, rng):
    if not cells:
        raise ValueError("Cannot sample an empty workspace split.")
    while count > 0:
        order = rng.permutation(len(cells))
        for index in order[:count]:
            yield cells[index]
        count -= len(cells)


def _split_body(work, splits, *, seed, holdout_share, region_sizes, method, source=None):
    grid = work["grid"]
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "workspace_id": work["workspace_id"],
        "workspace_model_sha256": work["model"]["model_sha256"],
        "grid": {key: grid[key] for key in
                 ("edge_m", "origin_m", "unit", "coordinate_frame", "cell_index_order", "index_rule", "cell_bounds")},
        "seed": int(seed),
        "holdout_share": float(holdout_share),
        "region_sizes_per_quadrant": list(region_sizes),
        "method": method,
        "source_legacy_workspace_sha256": source,
        "splits": {key: [list(cell) for cell in splits[key]] for key in SPLIT_NAMES},
        "counts": {key: len(splits[key]) for key in SPLIT_NAMES},
    }


def _split_cells(work):
    """Use the final workspace for new splits, retaining embedded legacy assignments."""
    provenance = work["occupancy"]["provenance"]
    if work.get("_legacy_split") is not None or provenance.get("legacy_split_source") is not None:
        return work["occupancy"]["measured_cells"]
    return workspace_artifact.workspace_cells(work)


def _seal(body):
    document = dict(body)
    document["split_id"] = _sha256(canonical_bytes(document))
    return document


def create(work, *, seed=613, holdout_share=.25, region_size=None):
    """Create a deterministic split sidecar over an exact workspace artifact."""
    validate_workspace(workspace_document(work))
    cells = _split_cells(work)
    if region_size is None:
        splits, sizes = proportional_partition(cells, seed, holdout_share)
        share = 1 - len(splits["train"]) / len(cells)
    else:
        splits, sizes = partition(cells, seed, region_size), [region_size]
        share = 1 - len(splits["train"]) / len(cells)
    body = _split_body(work, splits, seed=seed, holdout_share=share,
                       region_sizes=sizes, method="connected_quadrant_fields_v1")
    body["requested_holdout_share"] = float(holdout_share)
    result = _seal(body)
    return validate(result, work)


def from_legacy(work, legacy):
    """Preserve an embedded v1/v2 split as a separate sidecar without reassigning cells."""
    validate_workspace(workspace_document(work))
    if not isinstance(legacy, dict) or not isinstance(legacy.get("splits"), dict):
        raise ValueError("Legacy split metadata is missing.")
    splits = {key: legacy["splits"].get(key) for key in SPLIT_NAMES}
    body = _split_body(
        work, splits, seed=legacy.get("seed", 613),
        holdout_share=1 - len(splits["train"]) / len(_split_cells(work)),
        region_sizes=[legacy["region_size"]] if legacy.get("region_size") else [],
        method=f"preserved_legacy_v{legacy.get('version')}",
        source=legacy.get("workspace_sha256"),
    )
    body["requested_holdout_share"] = legacy.get("holdout_share", body["holdout_share"])
    result = _seal(body)
    return validate(result, work)


def validate(document, work):
    """Validate checksum, exact workspace identity, and a complete disjoint partition."""
    validate_workspace(workspace_document(work))
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError("Unsupported workspace split artifact.")
    if type(document.get("schema_version")) is not int or document["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported workspace split version.")
    if document.get("workspace_id") != work.get("workspace_id"):
        raise ValueError("Workspace split points to a different measured workspace.")
    if document.get("workspace_model_sha256") != work["model"]["model_sha256"]:
        raise ValueError("Workspace split model identity differs from its measured workspace.")
    expected_grid = _split_body(work, {key: [] for key in SPLIT_NAMES}, seed=0,
                                holdout_share=.25, region_sizes=[], method="test")["grid"]
    if document.get("grid") != expected_grid:
        raise ValueError("Workspace split raster identity differs from its measured workspace.")
    splits = document.get("splits")
    if not isinstance(splits, dict) or set(splits) != set(SPLIT_NAMES):
        raise ValueError("Workspace split artifact must contain exactly the five named groups.")
    flattened = []
    for name in SPLIT_NAMES:
        cells = splits[name]
        if not isinstance(cells, list) or not cells:
            raise ValueError(f"Workspace split {name!r} is empty or malformed.")
        if any(not isinstance(cell, list) or len(cell) != 3 or any(type(v) is not int for v in cell)
               for cell in cells):
            raise ValueError(f"Workspace split {name!r} contains a malformed cell.")
        keys = [tuple(cell) for cell in cells]
        if len(set(keys)) != len(keys):
            raise ValueError(f"Workspace split {name!r} contains duplicate cells.")
        flattened.extend(keys)
        if document.get("counts", {}).get(name) != len(cells):
            raise ValueError(f"Workspace split {name!r} count does not match its cells.")
    if len(flattened) != len(set(flattened)):
        raise ValueError("Workspace split groups overlap.")
    universe = {tuple(cell) for cell in _split_cells(work)}
    if set(flattened) != universe:
        raise ValueError("Workspace split groups must partition every eligible workspace cell exactly once.")
    if len(splits["fixed"]) < 20:
        raise ValueError("Workspace fixed validation split needs at least 20 cells.")
    if type(document.get("seed")) is not int or document["seed"] < 0:
        raise ValueError("Workspace split seed must be a non-negative integer.")
    share = document.get("holdout_share")
    if type(share) not in (int, float) or not 0 < share < 1 or not np.isfinite(share):
        raise ValueError("Invalid workspace split holdout share.")
    requested_share = document.get("requested_holdout_share", share)
    if (type(requested_share) not in (int, float) or not 0 < requested_share < 1
            or not np.isfinite(requested_share)):
        raise ValueError("Invalid requested workspace split share.")
    expected = _sha256(canonical_bytes(document))
    if document.get("split_id") != expected:
        raise ValueError("Workspace split checksum mismatch.")
    return document


def load(path, work):
    return validate(json.loads(Path(path).read_text()), work)


def write(path, split, work):
    payload = json.dumps(validate(split, work), indent=2, allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        stream.write(payload)
    Path(stream.name).replace(path)


def cases(work, split, name, count, seed, *, round_index=0):
    """Materialize deterministic target cases from a validated sidecar."""
    validate(split, work)
    if name not in SPLIT_NAMES:
        raise ValueError(f"Unknown workspace split {name!r}.")
    rng = np.random.default_rng(seed)
    cells = split["splits"][name]
    bank = work["starts"]["poses"]
    positions = np.asarray([item["start_tcp_m"] for item in bank], dtype=float)
    edge, radius = work["grid"]["edge_m"], work["model"]["radius_m"]
    goal_distance = work["model"]["goal_distance_m"]
    if name == "fixed":
        if count != 20:
            raise ValueError("Fixed panel requires four sectors with five tasks each.")
        groups = np.array_split(np.asarray(cells), 4)
        picks = []
        for group in groups:
            remaining = group.tolist()
            for task in ("compression", "bend", "edge", "short", "long"):
                v = np.asarray(remaining, dtype=float) + .5
                values = {"compression": -np.linalg.norm(v, axis=1),
                          "bend": np.linalg.norm(v[:, :2], axis=1),
                          "edge": np.linalg.norm(v, axis=1)}.get(task)
                index = int(np.argmax(values)) if values is not None else rng.integers(len(v))
                picks.append((task, remaining.pop(index)))
    elif name == "random":
        n = len(cells)
        cycle, offset = divmod(round_index * count, n)
        picks = []
        while len(picks) < count:
            order = np.random.default_rng([split["seed"], cycle]).permutation(n)
            picks.extend((name, cells[i]) for i in order[offset:offset + count - len(picks)])
            cycle, offset = cycle + 1, 0
    else:
        picks = [(name, cell) for cell in balanced(cells, count, rng)]
    rows = []
    for index, (task, cell) in enumerate(picks):
        xyz = point(cell, edge, radius, rng)
        distances = np.linalg.norm(positions - xyz, axis=1)
        valid = np.flatnonzero(distances > goal_distance + .005)
        if not len(valid):
            raise ValueError(f"No sufficiently distant measured start for {cell}.")
        if task in ("short", "long"):
            nearest = np.argmin if task == "short" else np.argmax
            start_index = valid[nearest(distances[valid])]
        else:
            start_index = rng.choice(valid)
        rows.append(dict(case_id=index, seed=seed + index, name=f"{task}-{index}",
                         voxel=list(cell), target_pos=xyz.tolist(), **bank[start_index]))
    return rows


def _sidecar_path(root, work, *, seed, holdout_share, region_size):
    spec = {"workspace_id": work["workspace_id"], "schema_version": SCHEMA_VERSION,
            "seed": seed, "holdout_share": holdout_share, "region_size": region_size}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return root / "splits" / f"{key}.json"


def _sidecar_matches_request(split, *, seed, holdout_share, region_size):
    if split["seed"] != seed:
        return False
    if region_size is not None:
        return split.get("region_sizes_per_quadrant") == [region_size]
    return (split.get("method") == "connected_quadrant_fields_v1"
            and np.isclose(split.get("requested_holdout_share", split["holdout_share"]), holdout_share))


def _legacy_matches_options(legacy, *, seed, holdout_share, region_size,
                            holdout_explicit=False, seed_explicit=False):
    if not legacy:
        return False
    if seed_explicit and seed != legacy.get("seed", 613):
        return False
    if region_size is not None and region_size != legacy.get("region_size"):
        return False
    stored_share = legacy.get("holdout_share", .25)
    if holdout_explicit and not np.isclose(stored_share, holdout_share):
        return False
    return True


def resolve(config, *, exact=None, reuse=None, resweep=False, edge_mm=None,
            holdout_share=.25, seed=613, region_size=None, split_options_explicit=False,
            holdout_explicit=False, seed_explicit=False, workers=4, root=None):
    """Load/measure once through Workspace, then persist a separate split sidecar."""
    from robots.conti import workspace_pipeline

    root = project_path(root or arm_workspace.CACHE)
    work = workspace_pipeline.resolve(config, exact=exact, reuse=reuse, resweep=resweep,
                                      edge_mm=edge_mm, workers=workers, root=root)
    legacy = work.get("_legacy_split")
    sidecar = _sidecar_path(root, work, seed=seed, holdout_share=holdout_share,
                            region_size=region_size)
    adjacent = (project_path(exact).parent / "workspace_splits.json" if exact is not None else None)
    adjacent_split = None
    if adjacent is not None and adjacent.is_file():
        candidate = load(adjacent, work)
        candidate_region_sizes = candidate.get("region_sizes_per_quadrant")
        matches = True
        if seed_explicit:
            matches = matches and candidate["seed"] == seed
        if holdout_explicit:
            matches = (matches and np.isclose(candidate.get("requested_holdout_share", candidate["holdout_share"]),
                                               holdout_share))
        if region_size is not None:
            matches = matches and candidate_region_sizes == [region_size]
        if split_options_explicit and not matches:
            raise ValueError("The selected workspace has an adjacent workspace_splits.json that conflicts "
                             "with the requested seed, holdout share, or region size. Use matching options "
                             "or select a workspace without that sidecar.")
        if matches or not split_options_explicit:
            adjacent_split = candidate
    split = None
    if adjacent_split is not None:
        # A matching checkpoint-adjacent sidecar is the explicit pair selected by the user.
        split = adjacent_split
    elif sidecar.is_file():
        candidate = load(sidecar, work)
        if _sidecar_matches_request(candidate, seed=seed, holdout_share=holdout_share,
                                    region_size=region_size):
            split = candidate
    if split is None:
        if legacy is None:
            source = work["occupancy"]["provenance"].get("legacy_split_source")
            if source is not None:
                candidates = [arm_workspace.BUNDLED,
                              Path(__file__).with_name("workspace_v1.json"),
                              Path(__file__).with_name("workspace_v2.json")]
                if exact is not None:
                    candidates.insert(0, project_path(exact))
                legacy = None
                for candidate_path in dict.fromkeys(candidates):
                    if not candidate_path.is_file():
                        continue
                    raw = json.loads(candidate_path.read_text())
                    if raw.get("version") not in (1, 2):
                        continue
                    _, possible = workspace_artifact.from_legacy(raw)
                    if possible["workspace_sha256"] == source["workspace_sha256"]:
                        legacy = possible
                        break
                if legacy is None:
                    raise ValueError("Legacy workspace split provenance is retained, but its source split map "
                                     "is unavailable. Pass the original legacy map or its workspace_splits.json.")
        preserve_legacy = _legacy_matches_options(
            legacy, seed=seed, holdout_share=holdout_share, region_size=region_size,
            holdout_explicit=holdout_explicit, seed_explicit=seed_explicit)
        split = (from_legacy(work, legacy) if preserve_legacy else
                 create(work, seed=seed, holdout_share=holdout_share, region_size=region_size))
        cache_seed = split["seed"]
        cache_share = split.get("requested_holdout_share", holdout_share)
        cache_region = region_size
        if split["method"].startswith("preserved_legacy_"):
            sizes = split.get("region_sizes_per_quadrant", [])
            cache_region = sizes[0] if sizes else None
        cache_path = _sidecar_path(root, work, seed=cache_seed, holdout_share=cache_share,
                                   region_size=cache_region)
        write(cache_path, split, work)
    attach(config, work, split)
    return work, split


def attach(config, work, split):
    """Bind the exact split sidecar to training configuration after model checks."""
    workspace.attach_work(config, work)
    validate(split, work)
    provenance = work["occupancy"]["provenance"]
    config.update(
        workspace_id=work["workspace_id"], workspace_sha256=work["workspace_id"],
        workspace_split_id=split["split_id"], workspace_seed=split["seed"],
        training_voxels=split["splits"]["train"], voxel_starts=work["starts"]["poses"],
        voxel_edge_m=work["grid"]["edge_m"], voxel_radius_m=work["model"]["radius_m"],
        voxel_algorithm_version=1, voxel_sweep_version=provenance.get("sweep_version", 1),
        n_eval_episodes=40, n_check_envs=1, eval_freq=30000,
    )
    config.pop("workspace_reused_from", None)
    if provenance.get("transfer"):
        config["workspace_reused_from"] = provenance["transfer"]
    return config


def final_suite(config, work, split):
    seed = config["test_seed"]
    return dict(version=3, seed=seed,
                kind="transfer" if work["occupancy"]["provenance"].get("transfer") else "benchmark",
                physics=workspace.mechanical_signature(config),
                workspace_id=work["workspace_id"], workspace_split_id=split["split_id"],
                cases=cases(work, split, "test", 500, seed))
