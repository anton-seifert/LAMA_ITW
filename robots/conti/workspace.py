"""Reproducible, spatially separate case pools for parametric arms."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robots.conti.arm import arm_config
from robots.conti.model_generator import RobotParameters, generate_xml
from robots.conti.runtime import effective_xml
from robots.conti.config_baseline import get_config
from robots.conti.env import RobotWorldEnv
from robots.conti.test_set import physics_signature, settled_pose
from robots.conti.voxels import balanced, point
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


def cases(work, split, count, seed, *, round_index=0):
    rng = np.random.default_rng(seed)
    cells = work["splits"][split]
    bank = work["starts"]
    positions = np.array([s["start_tcp_m"] for s in bank])
    rows = []
    if split == "fixed":
        if count != 20:
            raise ValueError("Fixed panel requires four sectors with five tasks each.")
        # One or more connected fields per quadrant. Choose contrasting geometries within each field.
        groups = np.array_split(np.asarray(cells), 4)
        picks = []
        for group in groups:
            remaining = group.tolist()
            for task in ("compression", "bend", "edge", "short", "long"):
                v = np.array(remaining) + .5
                values = {"compression": -np.linalg.norm(v, axis=1), "bend": np.linalg.norm(v[:, :2], axis=1),
                          "edge": np.linalg.norm(v, axis=1)}.get(task)
                index = int(np.argmax(values)) if values is not None else rng.integers(len(v))
                picks.append((task, remaining.pop(index)))
    elif split == "random":
        # Carry the permutation across evaluation windows so every cell gets equal exposure.
        n = len(cells)
        cycle, offset = divmod(round_index * count, n)
        picks = []
        while len(picks) < count:
            order = np.random.default_rng([work["seed"], cycle]).permutation(n)
            picks.extend((split, cells[i]) for i in order[offset:offset + count - len(picks)])
            cycle, offset = cycle + 1, 0
    else:
        picks = [(split, cell) for cell in balanced(cells, count, rng)]
    for i, (task, cell) in enumerate(picks):
        xyz = point(cell, work["edge_m"], work["radius_m"], rng)
        distances = np.linalg.norm(positions - xyz, axis=1)
        valid = np.flatnonzero(distances > work["goal_distance"] + .005)
        if not len(valid):
            raise ValueError(f"No sufficiently distant start for {cell}")
        if task in ("short", "long"):
            nearest = np.argmin if task == "short" else np.argmax
            idx = valid[nearest(distances[valid])]
        else:
            idx = rng.choice(valid)
        rows.append(dict(case_id=i, seed=seed+i, name=f"{task}-{i}", voxel=list(cell),
                         target_pos=xyz.tolist(), **bank[idx]))
    return rows


def mechanical_signature(config):
    """Treat the optional second IMU as instrumentation only, after verifying the XML."""
    sig = physics_signature(config)
    if config.get("imu_boundary") is not None:
        params = RobotParameters(**config["arm_parameters"])
        def digest(boundary):
            xml = generate_xml(params, imu_boundary=boundary, operating_limit_nm=config["max_control_torque_nm"])
            return hashlib.sha256(effective_xml(xml.encode(), config)).hexdigest()

        if sig["effective_xml_sha256"] != digest(config["imu_boundary"]):
            raise ValueError("Unexpected dual IMU model.")
        sig["effective_xml_sha256"] = digest(None)
    return sig


def measure_starts(config, workers):
    print("[Workspace] Measuring 20 start poses", flush=True)
    return starts(config, workers)


def _check_starts(work, cfg):
    """Prove coverage geometrically, without drawing any test targets."""
    starts = work["starts"]
    xyz = np.asarray([s["start_tcp_m"] for s in starts])
    torque = np.asarray([s["start_torque"] for s in starts])
    limit = cfg["max_control_torque_nm"] * cfg["reset_torque_fraction"]
    if (xyz.shape != (20, 3) or torque.shape != (20, 4)
            or not np.isfinite(xyz).all() or not np.isfinite(torque).all()
            or (torque < 0).any() or (torque > limit + 1e-12).any()):
        raise ValueError("Invalid measured start poses or out-of-range start torques.")
    margin = cfg["goal_distance"] + .005
    # Two starts more than two radii apart cannot both be too close to any single target.
    if np.linalg.norm(xyz[None] - xyz[:, None], axis=2).max() > 2 * margin:
        return
    edge = work["edge_m"]
    for group in work["splits"].values():
        for offset in range(0, len(group), 1024):
            centres = (np.asarray(group[offset:offset+1024]) + .5) * edge
            nearest = np.maximum(abs(centres[:, None] - xyz[None]) - edge/2, 0)
            bound = np.linalg.norm(nearest, axis=2).max(axis=1)
            if bound.min() <= margin:
                cell = group[offset + int(bound.argmin())]
                raise ValueError(f"Cannot guarantee a start farther than {margin * 1000:g} mm "
                                 f"for the entire voxel {cell}. Check start poses or reduce --goal-mm.")


def complete(work, cfg, bank):
    work["starts"] = bank
    work["goal_distance"] = cfg["goal_distance"]
    _check_starts(work, cfg)
    return work


def prepare(folder, workers, config=None, bank=None):
    work = json.loads((folder / "voxels.json").read_text())
    with TemporaryDirectory() as tmp:
        cfg = config or arm_config(get_config(), Path(tmp) / "arm.xml")
        if work["physics"] not in (physics_signature(cfg), mechanical_signature(cfg)):
            raise ValueError("Sweep model does not match the arm.")
        work["physics"] = mechanical_signature(cfg)
        complete(work, cfg, bank or measure_starts(cfg, workers))
    with (folder / "workspace.json").open("x") as stream:
        json.dump(work, stream, allow_nan=False)
    write_map(folder, work)
    print(f"[Workspace] Ready · {folder / 'workspace.json'}", flush=True)
    return work


def map_data(work, excluded=None):
    fields = {k: work[k] for k in ("splits", "edge_m", "radius_m", "samples", "occupied", "total")}
    fields["limit"] = work["physics"]["max_control_torque_nm"]
    fields["source_limit"] = work.get("reused_from", {}).get("physics", {}).get("max_control_torque_nm")
    fields["below"] = sum(row["start_tcp_m"][2] < 0 for row in work["starts"])
    fields["starts"] = len(work["starts"])
    fields["excluded"] = excluded or []
    return fields


def write_map(folder, work, *, excluded=None, comparisons=()):
    template = Path(__file__).with_name("workspace_map.html").read_text()
    data = [map_data(work, excluded), *comparisons]
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (folder / "map.html").write_text(template.replace("WORKSPACE_DATA", payload))


def attach(config, path):
    raw = project_path(path).read_bytes()
    work = json.loads(raw)
    return attach_work(config, work)


def attach_work(config, work):
    sig = mechanical_signature(config)
    if work["physics"] != sig or work["goal_distance"] != config["goal_distance"]:
        raise ValueError("Workspace physics or success radius differs from training.")
    if not np.isclose(work["radius_m"], sum(config["arm_parameters"]["lengths_m"])):
        raise ValueError("Workspace and arm length differ.")
    groups = work["splits"]
    cells = [tuple(c) for key in ("train", "fixed", "random", "extended", "test") for c in groups[key]]
    if (len(cells) != len(set(cells)) or len(cells) != work["occupied"] or any(not v for v in groups.values())
            or len(groups["fixed"]) < 20):
        raise ValueError("Invalid or overlapping voxel splits")
    edge = work["edge_m"]
    xyz = np.asarray(cells)
    if (not 0 < edge <= work["radius_m"] or xyz.shape != (len(cells), 3) or xyz.dtype.kind not in "iu"
            or (xyz[:, 2] < 0).any()
            or (np.linalg.norm(np.maximum(xyz, -xyz-1) * edge, axis=1) >= work["radius_m"]).any()):
        raise ValueError("Invalid voxel coordinates outside the upper hemisphere.")
    _check_starts(work, config)
    config.pop("workspace_reused_from", None)
    if work.get("reused_from"):
        config["workspace_reused_from"] = work["reused_from"]
    canonical = json.dumps(work, allow_nan=False).encode()
    config.update(workspace_sha256=hashlib.sha256(canonical).hexdigest(),
                  voxel_edge_m=work["edge_m"], voxel_radius_m=work["radius_m"],
                  voxel_algorithm_version=work["version"], voxel_sweep_version=work.get("sweep_version", 1),
                  training_voxels=groups["train"], voxel_starts=work["starts"], n_eval_episodes=40, n_check_envs=1,
                  eval_freq=30000, workspace_seed=work["seed"])
    return work


def final_suite(config, work):
    seed = config["test_seed"]
    return dict(version=2, seed=seed, kind="transfer" if work.get("reused_from") else "benchmark",
                physics=physics_signature(config),
                workspace_sha256=config["workspace_sha256"], cases=cases(work, "test", 500, seed))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("logs/conti/arm-v1"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    prepare(args.folder, args.workers)


if __name__ == "__main__":
    cli()
