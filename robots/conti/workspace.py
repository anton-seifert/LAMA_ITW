"""Measure, identify, validate, and display split-free continuum workspaces."""

import argparse
import base64
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robots.conti.arm import arm_config
from robots.conti import workspace_artifact
from robots.conti.config_baseline import get_config
from robots.conti.env import RobotWorldEnv
from robots.conti.model_generator import RobotParameters, generate_xml
from robots.conti.runtime import effective_xml
from robots.conti.test_set import physics_signature, settled_pose
from robots.conti.voxels import VERSION
from robots.conti.workspace_artifact import create, document, load, validate, write
from shared.paths import project_path


def _start(job):
    config, torque = job
    with RobotWorldEnv(config) as env:
        xyz = settled_pose(env, torque, 1111)
    return dict(start_torque=torque.tolist(), start_tcp_m=xyz.tolist())


def starts(config, workers):
    limit = config["max_control_torque_nm"] * config["reset_torque_fraction"]
    jobs = [(config, limit * np.roll(row, k)) for row in
            ([1, 0, 0, 0], [1, 1, 0, 0], [.65, 0, 0, 0], [1, .5, 0, 0], [.5, 1, 0, 0])
            for k in range(4)]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_start, jobs))


def mechanical_signature(config):
    """Treat the optional second IMU as instrumentation only, after verifying the XML."""
    sig = physics_signature(config)
    if config.get("imu_boundary") is not None:
        params = RobotParameters(**config["arm_parameters"])

        def digest(boundary):
            xml = generate_xml(params, imu_boundary=boundary,
                               operating_limit_nm=config["max_control_torque_nm"])
            return hashlib.sha256(effective_xml(xml.encode(), config)).hexdigest()

        if sig["effective_xml_sha256"] != digest(config["imu_boundary"]):
            raise ValueError("Unexpected dual IMU model.")
        sig["effective_xml_sha256"] = digest(None)
    return sig


def measure_starts(config, workers):
    print("[Workspace] Measuring 20 start poses", flush=True)
    return starts(config, workers)


def _check_starts(work, cfg):
    """Check measured start geometry against every measured upper cell."""
    bank = work["starts"]["poses"]
    xyz = np.asarray([s["start_tcp_m"] for s in bank], dtype=float)
    torque = np.asarray([s["start_torque"] for s in bank], dtype=float)
    limit = cfg["max_control_torque_nm"] * cfg["reset_torque_fraction"]
    if (xyz.shape != (20, 3) or torque.shape != (20, 4)
            or not np.isfinite(xyz).all() or not np.isfinite(torque).all()
            or (torque < 0).any() or (torque > limit + 1e-12).any()):
        raise ValueError("Invalid measured start poses or out-of-range start torques.")
    margin = cfg["goal_distance"] + .005
    if np.linalg.norm(xyz[None] - xyz[:, None], axis=2).max() > 2 * margin:
        return
    grid = work["grid"]
    edge = grid["edge_m"]
    origin = np.asarray(grid["origin_m"], dtype=float)
    cells = workspace_artifact.workspace_cells(work)
    for offset in range(0, len(cells), 1024):
        chunk = np.asarray(cells[offset:offset+1024], dtype=float)
        centres = origin + (chunk + .5) * edge
        nearest = np.maximum(np.abs(centres[:, None] - xyz[None]) - edge/2, 0)
        bound = np.linalg.norm(nearest, axis=2).max(axis=1)
        if bound.min() <= margin:
            cell = cells[offset + int(bound.argmin())]
            raise ValueError(f"Cannot guarantee a start farther than {margin * 1000:g} mm "
                             f"for the entire voxel {cell}. Check start poses or reduce --goal-mm.")


def complete(work, cfg, bank=None):
    """Turn an occupancy grid or a legacy map into a sealed measured artifact."""
    if work.get("schema") == "lama-itw.conti.workspace":
        artifact = validate(work)
    elif "splits" in work and work.get("version") in (1, 2):
        from robots.conti.workspace_artifact import from_legacy
        artifact, legacy = from_legacy(work)
        if bank is not None:
            artifact = transfer(artifact, cfg, bank)
            artifact["_legacy_split"] = legacy
            artifact["_legacy_workspace_sha256"] = legacy["workspace_sha256"]
    else:
        artifact = create(
            physics=work["physics"], radius_m=work["radius_m"], edge_m=work["edge_m"],
            cells=work["cells"], sample_count=work["samples"], starts=bank or [],
            goal_distance_m=cfg["goal_distance"], total_cells=work["total"],
            growth=work.get("growth", {}), sweep_version=work.get("sweep_version", 1),
            provenance_kind=work.get("provenance_kind", "measured_tcp_sweeps"),
            lower_cells=work.get("lower_cells", []),
        )
    return attach_work(cfg, artifact)


def transfer(work, cfg, bank):
    """Make an explicit same-length transfer while retaining measurement provenance."""
    old_model = work["model"]
    old_provenance = work["occupancy"]["provenance"]
    radius = sum(cfg["arm_parameters"]["lengths_m"])
    if not np.isclose(radius, old_model["radius_m"]):
        raise ValueError("Arm length changed. Run without --reuse to measure a new workspace.")
    previous_transfer = old_provenance.get("transfer")
    source_id = (previous_transfer["source_workspace_id"] if previous_transfer
                 else work["workspace_id"])
    source_model_sha = (previous_transfer["source_model_sha256"] if previous_transfer
                        else old_model["model_sha256"])
    result = create(
        physics=mechanical_signature(cfg), radius_m=radius, edge_m=work["grid"]["edge_m"],
        cells=work["occupancy"]["measured_cells"],
        sample_count=old_provenance["sample_count_inside_sphere"],
        starts=bank,
        goal_distance_m=cfg["goal_distance"],
        total_cells=work["quality"]["geometric_cell_count"],
        growth=old_provenance.get("per_sweep_cell_growth", {}),
        sweep_version=old_provenance.get("sweep_version", 1),
        provenance_kind="explicit_transfer",
        measured_under_model_sha256=old_provenance["measured_under_model_sha256"],
        transfer={"explicit": True, "source_workspace_id": source_id,
                  "source_model_sha256": source_model_sha},
        legacy_split_source=old_provenance.get("legacy_split_source"),
        lower_cells=work.get("diagnostics", {}).get("lower_measured_cells", []),
    )
    if work.get("_legacy_split"):
        result["_legacy_split"] = work["_legacy_split"]
        result["_legacy_workspace_sha256"] = work["_legacy_workspace_sha256"]
    return attach_work(cfg, result)


def prepare(folder, workers, config=None, bank=None):
    folder = Path(folder)
    raw = json.loads((folder / "voxels.json").read_text())
    with TemporaryDirectory() as tmp:
        cfg = config or arm_config(get_config(), Path(tmp) / "arm.xml")
        artifact = complete(raw, cfg, bank or measure_starts(cfg, workers))
    path = folder / "workspace.json"
    write(path, artifact)
    write_map(folder, artifact)
    print(f"[Workspace] Ready · {path}", flush=True)
    return artifact


def map_data(work, excluded=None):
    work = validate(document(work))
    occupancy = work["occupancy"]
    cells = occupancy["measured_cells"]
    lower = excluded if excluded is not None else work["diagnostics"]["lower_measured_cells"]
    return {
        "layers": {"measured": cells,
                   "rotated": occupancy.get("rotated_cells", []),
                   "hull": occupancy.get("hull_cells", []),
                   "workspace": workspace_artifact.workspace_cells(work),
                   "excluded": lower},
        "edge_m": work["grid"]["edge_m"],
        "radius_m": work["model"]["radius_m"],
        "samples": work["occupancy"]["provenance"]["sample_count_inside_sphere"],
        "occupied": len(cells),
        "rotated": len(occupancy.get("rotated_cells", [])),
        "hull": len(occupancy.get("hull_cells", [])),
        "workspace": len(workspace_artifact.workspace_cells(work)),
        "total": work["quality"]["geometric_cell_count"],
        "limit": work["model"]["physics"]["max_control_torque_nm"],
        "source_limit": None,
        "below": sum(row["start_tcp_m"][2] < 0 for row in work["starts"]["poses"]),
        "starts": len(work["starts"]["poses"]),
        "estimated": len(occupancy.get("rotated_cells", [])) + len(occupancy.get("hull_cells", [])),
        "workspace_id": work["workspace_id"],
        "layer_provenance": occupancy["provenance"].get("layer_derivation", {}),
    }


def map_data_v2(work):
    """Encode projected cell layers compactly for the interactive local map."""
    work = validate(document(work))
    edge = float(work["grid"]["edge_m"])
    radius = float(work["model"]["radius_m"])
    length = float(work["occupancy"]["provenance"].get("layer_derivation", {}).get(
        "length_reference", {}).get("length_mm", radius * 1000))
    n = int(np.ceil(length / (edge * 1000)))
    occupancy = work["occupancy"]
    final = workspace_artifact.workspace_cells(work)
    cells_by_layer = {
        "measured": occupancy["measured_cells"],
        "rotated": occupancy.get("rotated_cells", []),
        "hull": occupancy.get("hull_cells", []),
        "workspace": final,
    }
    dimensions = {"radial": (n, n), "signed": (2 * n, n), "top": (2 * n, 2 * n)}
    layers, counts = {}, {}
    cell_ids = {}
    length_m = length / 1000
    for name, cells in cells_by_layer.items():
        masks = {view: np.zeros(width * height, dtype=np.uint8)
                 for view, (width, height) in dimensions.items()}
        ids = []
        for cell in cells:
            if not workspace_artifact._center_inside(cell, edge, length_m):
                continue
            x, y, z = ((axis + .5) * edge for axis in cell)
            rb = int(np.floor(np.hypot(x, y) / edge))
            zi = int(cell[2])
            xi, yi = int(cell[0] + n), int(cell[1] + n)
            ids.append((xi * (2 * n) + yi) * n + zi)
            if 0 <= rb < n and 0 <= zi < n:
                masks["radial"][zi * n + rb] = 1
            if 0 <= xi < 2 * n and 0 <= zi < n:
                masks["signed"][zi * (2 * n) + xi] = 1
            if 0 <= xi < 2 * n and 0 <= yi < 2 * n:
                masks["top"][yi * (2 * n) + xi] = 1
        layers[name] = {view: base64.b64encode(mask.tobytes()).decode("ascii")
                        for view, mask in masks.items()}
        counts[name] = len(cells)
        cell_ids[name] = np.asarray(ids, dtype=np.int64)
    union_counts = [0] * (1 << len(cells_by_layer))
    keys = list(cells_by_layer)
    for mask in range(1, len(union_counts)):
        selected = [cell_ids[keys[index]] for index in range(len(keys)) if mask & (1 << index)]
        union_counts[mask] = int(np.unique(np.concatenate(selected)).size)
    provenance = occupancy["provenance"].get("layer_derivation", {})
    return {
        "n": n, "edge_mm": edge * 1000, "length_mm": length,
        "model_sha256": work["model"]["model_sha256"], "workspace_id": work["workspace_id"],
        "sizes": {name: width * height for name, (width, height) in dimensions.items()},
        "layers": layers, "counts": counts, "union_counts": union_counts, "derivation": provenance,
        "raw_measured_count": len(occupancy["measured_cells"]),
    }


def write_map(folder, work, *, excluded=None, comparisons=()):
    if work.get("schema_version", 1) >= 2:
        template = Path(__file__).with_name("workspace_layers_map.html").read_text()
        data = map_data_v2(work)
    else:
        template = Path(__file__).with_name("workspace_map.html").read_text()
        data = [map_data(work, excluded), *comparisons]
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (Path(folder) / "map.html").write_text(template.replace("WORKSPACE_DATA", payload))


def attach(config, path):
    return attach_work(config, load(project_path(path)))


def attach_work(config, work):
    validate(document(work))
    sig = mechanical_signature(config)
    model = work["model"]
    if model["physics"] != sig or not np.isclose(model["goal_distance_m"], config["goal_distance"]):
        raise ValueError("Workspace physics or success radius differs from training.")
    if not np.isclose(model["radius_m"], sum(config["arm_parameters"]["lengths_m"])):
        raise ValueError("Workspace and arm length differ.")
    _check_starts(work, config)
    config.pop("workspace_reused_from", None)
    transfer_info = work["occupancy"]["provenance"].get("transfer")
    if transfer_info:
        config["workspace_reused_from"] = transfer_info
    workspace_sha = work.get("_legacy_workspace_sha256", work["workspace_id"])
    cells = workspace_artifact.workspace_cells(work)
    config.update(
        workspace_id=work["workspace_id"], workspace_sha256=workspace_sha,
        voxel_edge_m=work["grid"]["edge_m"], voxel_radius_m=model["radius_m"],
        voxel_algorithm_version=VERSION,
        voxel_sweep_version=work["occupancy"]["provenance"].get("sweep_version", 1),
        workspace_cell_count=len(cells),
    )
    return work


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("logs/conti/arm-v1"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--prepare-only", action="store_true", default=True,
                   help="Write the measured workspace artifact and exit (no splits or W&B).")
    args = p.parse_args()
    prepare(args.folder, args.workers)


if __name__ == "__main__":
    cli()
