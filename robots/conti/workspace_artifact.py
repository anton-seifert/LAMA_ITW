"""Versioned, split-free artifacts for measured continuum workspaces."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from pathlib import Path
from typing import Any


SCHEMA = "lama-itw.conti.workspace"
SCHEMA_VERSION = 2
_EPHEMERAL_KEYS = {"_legacy_split", "_legacy_workspace_sha256"}


def canonical_bytes(document: dict[str, Any]) -> bytes:
    body = {key: value for key, value in document.items()
            if key != "workspace_id" and key not in _EPHEMERAL_KEYS}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cell(value: Any) -> bool:
    return (isinstance(value, list) and len(value) == 3
            and all(type(axis) is int for axis in value))


def _validate_cells(cells: Any, edge_m: float, radius_m: float, origin_m: list[float]) -> None:
    if not isinstance(cells, list) or not all(_cell(cell) for cell in cells):
        raise ValueError("Workspace cells must be integer xyz triples.")
    keys = [tuple(cell) for cell in cells]
    if keys != sorted(set(keys)):
        raise ValueError("Workspace cells must be unique and lexicographically sorted.")
    for cell in cells:
        if cell[2] < 0:
            raise ValueError("Workspace may contain only upper-hemisphere cells.")
        low = [origin_m[i] + cell[i] * edge_m for i in range(3)]
        high = [value + edge_m for value in low]
        nearest = [max(low[i], -high[i], 0.0) for i in range(3)]
        if sum(value * value for value in nearest) >= radius_m * radius_m:
            raise ValueError(f"Workspace cell {cell} does not intersect the arm-length sphere.")


def create(*, physics: dict[str, Any], radius_m: float, edge_m: float,
           cells: list[list[int]], sample_count: int, starts: list[dict[str, Any]],
           goal_distance_m: float, total_cells: int, growth: dict[str, int],
           sweep_version: int, provenance_kind: str = "measured_tcp_sweeps",
           transfer: dict[str, Any] | None = None,
           measured_under_model_sha256: str | None = None,
           lower_cells: list[list[int]] | None = None,
           legacy_split_source: dict[str, Any] | None = None,
           rotated_cells: list[list[int]] | None = None,
           hull_cells: list[list[int]] | None = None,
           folded_rz_cells: list[list[int]] | None = None,
           signed_xz_cells: list[list[int]] | None = None,
           derivation: dict[str, Any] | None = None) -> dict[str, Any]:
    """Seal direct and separately identified estimated layers without split data."""
    cells = sorted([list(cell) for cell in cells])
    rotated_cells = sorted([list(cell) for cell in (rotated_cells or [])])
    hull_cells = sorted([list(cell) for cell in (hull_cells or [])])
    length_limited = [cell for cell in cells if _center_inside(cell, float(edge_m), float(radius_m))]
    workspace_cells = sorted({tuple(cell) for cell in length_limited} | {tuple(cell) for cell in hull_cells})
    model_sha = physics.get("effective_xml_sha256")
    if not isinstance(model_sha, str) or not model_sha:
        raise ValueError("Workspace physics must include the effective XML checksum.")
    body: dict[str, Any] = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "model": {
            "physics": physics,
            "model_sha256": model_sha,
            "radius_m": float(radius_m),
            "goal_distance_m": float(goal_distance_m),
        },
        "grid": {
            "edge_m": float(edge_m),
            "origin_m": [0.0, 0.0, 0.0],
            "unit": "m",
            "coordinate_frame": "world_xyz",
            "cell_index_order": ["x", "y", "z"],
            "index_rule": "floor((xyz-origin_m)/edge_m)",
            "cell_bounds": "lower-inclusive, upper-exclusive",
        },
        "occupancy": {
            "measured_cells": cells,
            "rotated_cells": rotated_cells,
            "hull_cells": hull_cells,
            "workspace_cells": [list(cell) for cell in workspace_cells],
            "estimated_cells": [],
            "provenance": {
                "kind": provenance_kind,
                "method": ("TCP samples from MuJoCo sweep traces"
                           if provenance_kind == "measured_tcp_sweeps"
                           else "occupied cells preserved from a legacy measured workspace"
                           if provenance_kind == "legacy_measured_grid"
                           else "measured cells explicitly transferred from a source workspace"),
                "estimated": bool(rotated_cells or hull_cells),
                "rotated": bool(rotated_cells),
                "hull_filled": bool(hull_cells),
                "sampling_basis": "direct_tcp_occupancy",
                "sweep_version": int(sweep_version),
                "sample_count_inside_sphere": int(sample_count),
                "per_sweep_cell_growth": growth,
                "measured_under_model_sha256": measured_under_model_sha256 or model_sha,
                "transfer": transfer,
                "legacy_split_source": legacy_split_source,
                "layer_derivation": derivation or {
                    "method": "direct-only",
                    "source_runs": [],
                    "length_reference": {"length_mm": round(float(radius_m) * 1000, 6),
                                         "basis": "model_length_only"},
                },
            },
        },
        "starts": {"provenance": {"kind": "measured_settled_poses", "seed": 1111},
                   "poses": starts},
        "quality": {
            "geometric_cell_count": int(total_cells),
            "measured_cell_count": len(cells),
            "rotated_cell_count": len(rotated_cells),
            "hull_cell_count": len(hull_cells),
            "workspace_cell_count": len(workspace_cells),
        },
        "diagnostics": {"lower_measured_cells": sorted([list(cell) for cell in (lower_cells or [])]),
                        "folded_rz_cells": sorted([list(cell) for cell in (folded_rz_cells or [])]),
                        "signed_xz_cells": sorted([list(cell) for cell in (signed_xz_cells or [])])},
    }
    validate(body, require_id=False)
    body["workspace_id"] = _sha256(canonical_bytes(body))
    return body


def validate(document: dict[str, Any], *, require_id: bool = True) -> dict[str, Any]:
    """Reject malformed, estimated, incompatible, or split-contaminated documents."""
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError("Unsupported workspace artifact schema.")
    if type(document.get("schema_version")) is not int or document["schema_version"] not in (1, SCHEMA_VERSION):
        raise ValueError("Unsupported workspace artifact version.")
    if require_id and document.get("workspace_id") != _sha256(canonical_bytes(document)):
        raise ValueError("Workspace artifact checksum mismatch.")
    if "splits" in document or "training_voxels" in document:
        raise ValueError("Workspace artifacts must not contain validation splits or training cells.")
    model, grid, occupancy, starts = (document.get(key) for key in ("model", "grid", "occupancy", "starts"))
    if not all(isinstance(value, dict) for value in (model, grid, occupancy, starts)):
        raise ValueError("Workspace artifact is missing model, grid, occupancy, or starts metadata.")
    radius = model.get("radius_m")
    edge = grid.get("edge_m")
    origin = grid.get("origin_m")
    if (type(radius) not in (int, float) or type(edge) not in (int, float)
            or radius <= 0 or edge <= 0 or edge > radius
            or grid.get("unit") != "m" or grid.get("coordinate_frame") != "world_xyz"
            or grid.get("cell_index_order") != ["x", "y", "z"]
            or grid.get("index_rule") != "floor((xyz-origin_m)/edge_m)"
            or grid.get("cell_bounds") != "lower-inclusive, upper-exclusive"
            or not isinstance(origin, list) or len(origin) != 3
            or any(type(value) not in (int, float) for value in origin)
            or not all(math.isfinite(value) for value in [radius, edge, *origin])):
        raise ValueError("Invalid workspace grid units, frame, radius, edge, origin, or boundary rule.")
    if origin != [0, 0, 0] and origin != [0.0, 0.0, 0.0]:
        raise ValueError("Workspace grid origin must be [0, 0, 0] metres; the target sampler is base-anchored.")
    physics = model.get("physics")
    if (not isinstance(physics, dict) or physics.get("effective_xml_sha256") != model.get("model_sha256")
            or not model.get("model_sha256")):
        raise ValueError("Workspace model identity is incomplete or inconsistent.")
    if (type(model.get("goal_distance_m")) not in (int, float)
            or model["goal_distance_m"] <= 0):
        raise ValueError("Invalid workspace goal distance.")
    cells = occupancy.get("measured_cells")
    _validate_cells(cells, float(edge), float(radius), origin)
    if occupancy.get("estimated_cells") != []:
        raise ValueError("Estimated cells cannot be placed in a measured workspace artifact.")
    provenance = occupancy.get("provenance")
    if (not isinstance(provenance, dict)
            or provenance.get("kind") not in ("measured_tcp_sweeps", "legacy_measured_grid", "explicit_transfer")):
        raise ValueError("Workspace occupancy provenance must identify measured, non-rotated data.")
    if provenance.get("sampling_basis") != "direct_tcp_occupancy":
        raise ValueError("Workspace occupancy must identify direct TCP measurements as its measured layer.")
    version = document["schema_version"]
    if version == 1:
        if (provenance.get("estimated") is not False or provenance.get("rotated") is not False
                or provenance.get("hull_filled") is not False):
            raise ValueError("Version 1 workspace artifacts may contain only direct TCP measurements.")
    else:
        rotated = occupancy.get("rotated_cells")
        hull = occupancy.get("hull_cells")
        final = occupancy.get("workspace_cells")
        _validate_cells(rotated, float(edge), float(radius), origin)
        _validate_cells(hull, float(edge), float(radius), origin)
        _validate_cells(final, float(edge), float(radius), origin)
        if (provenance.get("estimated") is not bool(rotated or hull)
                or provenance.get("rotated") is not bool(rotated)
                or provenance.get("hull_filled") is not bool(hull)):
            raise ValueError("Workspace derived-layer provenance does not match its saved cell fields.")
        if any(not _center_inside(cell, float(edge), float(radius)) for cell in [*rotated, *hull, *final]):
            raise ValueError("Rotated, hull, and final workspace cell centers must remain within the arm length.")
        expected_workspace = sorted(
            {tuple(cell) for cell in cells if _center_inside(cell, float(edge), float(radius))}
            | {tuple(cell) for cell in hull})
        if final != [list(cell) for cell in expected_workspace]:
            raise ValueError("Final workspace cells must be the deduplicated center-limited measured and hull union.")
        if (document.get("quality", {}).get("rotated_cell_count") != len(rotated)
                or document.get("quality", {}).get("hull_cell_count") != len(hull)
                or document.get("quality", {}).get("workspace_cell_count") != len(final)):
            raise ValueError("Workspace derived-layer counts do not match their cells.")
        derivation = provenance.get("layer_derivation")
        if not isinstance(derivation, dict) or not isinstance(derivation.get("method"), str):
            raise ValueError("Workspace derived layers must record their generation method.")
        source_runs = derivation.get("source_runs")
        if not isinstance(source_runs, list) or ((rotated or hull) and not source_runs):
            raise ValueError("Workspace derived layers require their source-run records.")
        names = []
        for source in source_runs:
            if (not isinstance(source, dict) or source.get("model_sha256") != model.get("model_sha256")
                    or not isinstance(source.get("run_id"), str) or not source.get("run_id")
                    or not isinstance(source.get("name"), str) or not source.get("name")
                    or not isinstance(source.get("manifest_sha256"), str)
                    or len(source["manifest_sha256"]) != 64
                    or not isinstance(source.get("trace_sha256"), str)
                    or len(source["trace_sha256"]) != 64):
                raise ValueError("Workspace source-run provenance is incomplete or uses another model.")
            names.append((source["run_id"], source["name"]))
        if len(names) != len(set(names)):
            raise ValueError("Workspace source-run provenance contains duplicate trace identities.")
        if bool(hull):
            length = derivation.get("length_reference")
            if (not isinstance(length, dict) or length.get("basis") != "qpos_spring_zero_gravity"
                    or not np.isclose(float(length.get("length_mm", math.nan)), radius * 1000, atol=1e-5)):
                raise ValueError("Hull cells require the zero-gravity qpos_spring length reference.")
    measured_under = provenance.get("measured_under_model_sha256")
    transfer = provenance.get("transfer")
    if provenance["kind"] == "explicit_transfer":
        if (not isinstance(transfer, dict) or transfer.get("explicit") is not True
                or not isinstance(transfer.get("source_workspace_id"), str)
                or not transfer.get("source_workspace_id")
                or not isinstance(transfer.get("source_model_sha256"), str)
                or not transfer.get("source_model_sha256")
                or measured_under != transfer.get("source_model_sha256")):
            raise ValueError("Transferred occupancy must retain its source workspace and measured model identity.")
    elif transfer is not None or measured_under != model["model_sha256"]:
        raise ValueError("Measured workspace provenance must match its model; transfer metadata is inconsistent.")
    legacy_source = provenance.get("legacy_split_source")
    if provenance["kind"] == "legacy_measured_grid":
        if (not isinstance(legacy_source, dict)
                or type(legacy_source.get("version")) is not int
                or legacy_source.get("version") not in (1, 2)
                or not isinstance(legacy_source.get("workspace_sha256"), str)
                or len(legacy_source["workspace_sha256"]) != 64):
            raise ValueError("Legacy measured workspace must retain the source split-file identity.")
    if type(provenance.get("sample_count_inside_sphere")) is not int or provenance["sample_count_inside_sphere"] < 0:
        raise ValueError("Invalid measured sample count.")
    poses = starts.get("poses")
    if (not isinstance(poses, list) or len(poses) != 20
            or starts.get("provenance") != {"kind": "measured_settled_poses", "seed": 1111}):
        raise ValueError("Workspace requires 20 measured settled start poses.")
    for pose in poses:
        if not isinstance(pose, dict):
            raise ValueError("Invalid measured start pose.")
        torque, xyz = pose.get("start_torque"), pose.get("start_tcp_m")
        if (not isinstance(torque, list) or len(torque) != 4
                or not isinstance(xyz, list) or len(xyz) != 3
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in [*torque, *xyz])):
            raise ValueError("Invalid measured start pose.")
    if document.get("quality", {}).get("measured_cell_count") != len(cells):
        raise ValueError("Workspace measured-cell count does not match occupancy.")
    diagnostics = document.get("diagnostics", {})
    lower = diagnostics.get("lower_measured_cells") if isinstance(diagnostics, dict) else None
    if lower is None or not isinstance(lower, list):
        raise ValueError("Workspace lower-cell diagnostics are malformed.")
    for cell in lower:
        if not _cell(cell) or cell[2] >= 0:
            raise ValueError("Lower diagnostic cells must be measured integer xyz cells below the base.")
        low = [origin[i] + cell[i] * edge for i in range(3)]
        high = [value + edge for value in low]
        nearest = [max(low[i], -high[i], 0.0) for i in range(3)]
        if sum(value * value for value in nearest) >= radius * radius:
            raise ValueError(f"Lower diagnostic cell {cell} does not intersect the arm-length sphere.")
    if [tuple(cell) for cell in lower] != sorted({tuple(cell) for cell in lower}):
        raise ValueError("Lower diagnostic cells must be unique and lexicographically sorted.")
    if version >= 2:
        n = int(math.ceil(radius / edge))
        for name, pairs, xspan in (("folded_rz_cells", diagnostics.get("folded_rz_cells"), n),
                                   ("signed_xz_cells", diagnostics.get("signed_xz_cells"), 2 * n)):
            if (not isinstance(pairs, list)
                    or any(not _cell_pair(pair) for pair in pairs)
                    or [tuple(pair) for pair in pairs] != sorted({tuple(pair) for pair in pairs})):
                raise ValueError(f"Workspace {name} must be unique, sorted integer pairs.")
            for xbin, zbin in pairs:
                if not 0 <= zbin < n or not (0 <= xbin < xspan if name == "folded_rz_cells"
                                               else -n <= xbin < n):
                    raise ValueError(f"Workspace {name} contains a cell outside its raster.")
    return document


def _cell_pair(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 2 and all(type(axis) is int for axis in value)


def _center_inside(cell: list[int] | tuple[int, int, int], edge_m: float, radius_m: float) -> bool:
    return sum(((axis + 0.5) * edge_m) ** 2 for axis in cell) <= radius_m ** 2 + 1e-12


def workspace_cells(work: dict[str, Any]) -> list[list[int]]:
    """Return final center-limited cells, falling back to v1 direct occupancy."""
    occupancy = work["occupancy"]
    return occupancy.get("workspace_cells", occupancy["measured_cells"])


def from_legacy(document: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read v1/v2 maps without modifying them and separate their old split sidecar."""
    if (not isinstance(document, dict) or type(document.get("version")) is not int
            or document["version"] not in (1, 2)):
        raise ValueError("Unsupported legacy workspace version.")
    groups = document.get("splits")
    if (not isinstance(groups, dict)
            or any(name not in groups for name in ("train", "fixed", "random", "extended", "test"))):
        raise ValueError("Legacy workspace is missing its split groups.")
    cells = sorted({tuple(cell) for group in groups.values() for cell in group})
    old_sha = _sha256(json.dumps(document, allow_nan=False).encode("utf-8"))
    physics = document.get("physics")
    old_transfer = document.get("transfer", document.get("reused_from"))
    provenance_transfer = None
    provenance_kind = "legacy_measured_grid"
    measured_under = physics.get("effective_xml_sha256")
    if old_transfer is not None:
        if not isinstance(old_transfer, dict):
            raise ValueError("Legacy transfer metadata is malformed; refusing to label transferred cells as measured.")
        source_sha = old_transfer.get("source_model_sha256", old_transfer.get("measured_under_model_sha256"))
        source_id = old_transfer.get("source_workspace_id", old_transfer.get("workspace_id"))
        if not source_sha or not source_id:
            raise ValueError("Legacy transfer lacks source model/workspace identity; provenance cannot be preserved.")
        provenance_kind = "explicit_transfer"
        measured_under = source_sha
        provenance_transfer = {"explicit": True, "source_workspace_id": source_id,
                               "source_model_sha256": source_sha}
    body = create(
        physics=physics,
        radius_m=document["radius_m"],
        edge_m=document["edge_m"],
        cells=[list(cell) for cell in cells],
        sample_count=document.get("samples", 0),
        starts=document["starts"],
        goal_distance_m=document["goal_distance"],
        total_cells=document.get("total", len(cells)),
        growth=document.get("growth", {}),
        sweep_version=document.get("sweep_version", 1),
        provenance_kind=provenance_kind,
        transfer=provenance_transfer,
        measured_under_model_sha256=measured_under,
        legacy_split_source={"version": document["version"], "workspace_sha256": old_sha},
        lower_cells=[],
    )
    legacy = {
        "splits": {name: [list(cell) for cell in groups[name]]
                   for name in ("train", "fixed", "random", "extended", "test")},
        "seed": int(document.get("seed", 613)),
        "region_size": document.get("region_size"),
        "holdout_share": document.get("holdout_share", .25),
        "workspace_sha256": old_sha,
        "version": document["version"],
    }
    body["_legacy_split"] = legacy
    body["_legacy_workspace_sha256"] = old_sha
    return body, legacy


def load(path: Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, dict) and raw.get("schema") == SCHEMA:
        return validate(raw)
    converted, _ = from_legacy(raw)
    return converted


def document(workspace: dict[str, Any]) -> dict[str, Any]:
    """Return only persisted schema fields, never transient legacy split metadata."""
    result = {key: value for key, value in workspace.items() if key not in _EPHEMERAL_KEYS}
    return validate(result)


def write(path: Path, workspace: dict[str, Any]) -> None:
    body = document(workspace)
    with Path(path).open("w") as stream:
        if body["schema_version"] >= 2:
            json.dump(body, stream, separators=(",", ":"), allow_nan=False)
        else:
            json.dump(body, stream, indent=2, allow_nan=False)
        stream.write("\n")
