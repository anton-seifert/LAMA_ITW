"""Build measured upper-hemisphere occupancy from saved TCP sweep traces.

This module intentionally has no holdout, training, validation, or target-sampling
logic. Those assignments belong to the Validation layer.
"""

import argparse
import json
from pathlib import Path

import numpy as np

VERSION = 3


def grid(radius, edge):
    """Return cells intersecting the upper hemisphere, anchored on the base."""
    if not np.isfinite([radius, edge]).all() or not 0 < edge <= radius:
        raise ValueError("Expected 0 < voxel edge <= radius")
    n = int(np.ceil(radius / edge))
    if n > 200:
        raise ValueError(f"Grid too large. Increase --edge-mm to at least {radius*1000/200:g}.")
    lo = np.arange(-n, n)
    near = np.maximum(lo, -lo - 1) ** 2
    distance2 = near[:, None, None] + near[None, :, None] + np.arange(n)[None, None, :]**2
    return distance2 * edge**2 < radius**2, np.array([n, n, 0])


def mark(visited, offset, points, edge, radius):
    """Mark cells reached by measured TCP points; lower points are excluded."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite TCP samples with shape (n, 3).")
    inside = (points[:, 2] >= 0) & (np.sum(points**2, axis=1) <= radius**2)
    cells = np.floor(points[inside] / edge).astype(int) + offset
    visited[tuple(np.minimum(cells, np.array(visited.shape)-1).T)] = True
    return int(inside.sum())


def build(folder, edge=.01, *, excluded=None):
    """Create a split-free occupancy record from persisted, measured traces."""
    folder = Path(folder)
    meta = json.loads((folder / "sweep.json").read_text())
    radius = float(meta["radius_m"])
    volume, offset = grid(radius, edge)
    seen = np.zeros_like(volume)
    below = np.zeros_like(volume) if excluded is not None else None
    count = 0
    growth = {}
    for name in meta["names"]:
        trace_path = folder / f"{name}.npz"
        with np.load(trace_path) as trace:
            points = np.asarray(trace["tcp"], dtype=float)
            count += mark(seen, offset, points, edge, radius)
            if below is not None:
                lower = points[(points[:, 2] < 0) & (np.sum(points**2, axis=1) <= radius**2)]
                indices = np.floor(lower / edge).astype(int) + offset
                indices[:, 2] = -indices[:, 2] - 1
                below[tuple(np.minimum(indices, np.array(below.shape)-1).T)] = True
        growth[name] = int(seen.sum())
    if np.any(seen & ~volume):
        raise ValueError("Boundary-only voxels cannot be sampled")
    cells = (np.argwhere(seen) - offset).tolist()
    lower_cells = []
    if excluded is not None:
        lower = np.argwhere(below) - offset
        lower[:, 2] = -lower[:, 2] - 1
        lower_cells = lower.tolist()
        excluded.extend(lower_cells)
        print(f"[Voxels] {len(lower_cells)} additional cells below base, excluded from all targets.", flush=True)
    print(f"[Voxels] {count}/{meta['samples']} samples · {len(cells)}/{volume.sum()} cells", flush=True)
    return dict(version=VERSION, sweep_version=meta.get("version", 1),
                physics=meta.get("mechanics", meta["physics"]), edge_m=float(edge), radius_m=radius,
                cells=cells, lower_cells=lower_cells, total=int(volume.sum()), samples=count,
                growth=growth, provenance_kind="measured_tcp_sweeps")


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("logs/conti/arm-v1"))
    p.add_argument("--edge-mm", type=float, default=10)
    p.add_argument("--out", type=Path, help="Write the measured occupancy grid here (no splits).")
    args = p.parse_args()
    data = build(args.folder, args.edge_mm / 1000)
    destination = args.out or args.folder / "voxels.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli()
