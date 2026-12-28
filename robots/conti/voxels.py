"""Equal-weight TCP voxels, connected spatial holdouts and reproducible target draws."""
import argparse
from collections import deque
from itertools import product
import json
from pathlib import Path

import numpy as np

VERSION = 2


def grid(radius, edge):
    """Cubes intersecting the upper hemisphere, anchored on the base."""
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
    if not np.isfinite(points).all():
        raise ValueError("Non-finite TCP trace")
    inside = (points[:, 2] >= 0) & (np.sum(points**2, axis=1) <= radius**2)
    cells = np.floor(points[inside] / edge).astype(int) + offset
    # The upper endpoint of the outermost cell belongs to the hemisphere.
    visited[tuple(np.minimum(cells, np.array(visited.shape)-1).T)] = True
    return int(inside.sum())


def _grow(available, origin, size):
    """Grow by faces in a stable order so existing seeds reproduce their maps."""
    todo = deque([origin])
    region = {origin}
    while todo and len(region) < size:
        x, y, z = todo.popleft()
        for v in ((x+1, y, z), (x, y+1, z), (x, y, z+1),
                  (x-1, y, z), (x, y-1, z), (x, y, z-1)):
            if v in available and v not in region:
                todo.append(v)
                region.add(v)
                if len(region) == size:
                    break
    return region


def partition(cells, seed, size=15):
    """Grow one face-connected hole per split per quadrant. Keep the rest for training."""
    rng = np.random.default_rng(seed)
    left = set(map(tuple, np.asarray(cells, dtype=int).tolist()))
    result = {k: [] for k in ("fixed", "random", "extended", "test")}
    if size < 5:
        raise ValueError("At least five cells per region required")
    for sx, sy in product((1, -1), repeat=2):
        available = {c for c in left if (c[0]+.5)*sx > 0 and (c[1]+.5)*sy > 0}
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
        raise ValueError("No training cells left")
    result["train"] = sorted(left)
    return result


def proportional_partition(cells, seed, share=.25):
    """Split the holdout budget equally across four pools and four quadrants.

    Keep many small, face-connected fields when the workspace grows. A field
    needs at least five cells for the fixed tasks. Leave training cells in
    each quadrant, including for asymmetric models.
    """
    if not 0 < share < 1:
        raise ValueError("Expected 0 < holdout share < 1.")
    rng = np.random.default_rng(seed)
    left = set(map(tuple, np.asarray(cells, dtype=int).tolist()))
    result = {k: [] for k in ("fixed", "random", "extended", "test")}
    groups = []
    for sx, sy in product((1, -1), repeat=2):
        groups.append({c for c in left if (c[0]+.5)*sx > 0 and (c[1]+.5)*sy > 0})
    target = min(max(5, round(len(left) * share / 16)), (min(map(len, groups))-1)//4)
    if target < 5:
        raise ValueError("Too few cells per quadrant for 4 pools of 5 plus training. "
                         "Check coverage or use a finer voxel grid.")
    # Reuse the legacy growth rule on small, well-populated grids.
    if target <= 20:
        # A first placement may strand small disconnected islands on a compact grid.
        # Preserve the original split whenever it works, then retry deterministically.
        for attempt in range(16):
            try:
                return partition(cells, seed if not attempt else [seed, attempt], target), [target]
            except ValueError:
                if attempt == 15:
                    raise ValueError("Too few connected cells for the requested holdouts. "
                                     "Use a finer grid or reduce --holdout.") from None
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
                    raise ValueError("Workspace too fragmented for the requested fields. "
                                     "Check coverage or reduce the holdout share.")
    result["train"] = sorted(left)
    return result, sizes


def point(cell, edge, radius, rng):
    """Uniform inside the cell. Only the geometric hemisphere clips boundary cells."""
    cell = np.asarray(cell)
    if cell[2] < 0:
        raise ValueError(f"No sampled volume in cell {cell}")
    # Keep the original stream of seeded draws for existing maps.
    for _ in range(10000):
        xyz = (cell + rng.random(3)) * edge
        if xyz[2] >= 0 and xyz @ xyz <= radius**2:
            return xyz
    # Very thin intersections near the shell need a tighter proposal box.
    near = np.maximum(cell, -cell-1) * edge
    slack = radius**2 - near @ near
    if slack > 0:
        width = np.minimum(edge, np.sqrt(slack + near**2) - near)
        for _ in range(256):
            xyz = np.where(cell < 0, -1, 1) * (near + rng.random(3) * width)
            if xyz @ xyz <= radius**2 and (np.floor(xyz / edge) == cell).all():
                return xyz
    raise ValueError(f"No sampled volume in cell {cell}")


def balanced(cells, n, rng):
    if not len(cells):
        raise ValueError("Empty split")
    while n > 0:
        order = rng.permutation(len(cells))
        for i in order[:n]:
            yield cells[i]
        n -= len(cells)


def build(folder, edge=.01, seed=613, size=None, share=.25, *, excluded=None):
    meta = json.loads((folder / "sweep.json").read_text())
    radius = meta["radius_m"]
    volume, offset = grid(radius, edge)
    seen = np.zeros_like(volume)
    below = np.zeros_like(volume) if excluded is not None else None
    count = 0
    growth = {}
    for name in meta["names"]:
        with np.load(folder / f"{name}.npz") as trace:
            points = trace["tcp"]
            count += mark(seen, offset, points, edge, radius)
            if below is not None:
                # Keep the excluded lower half strictly separate from every target pool.
                lower = points[(points[:, 2] < 0) & (np.sum(points**2, axis=1) <= radius**2)]
                indices = np.floor(lower / edge).astype(int) + offset
                indices[:, 2] = -indices[:, 2] - 1
                below[tuple(indices.T)] = True
        growth[name] = int(seen.sum())
    if np.any(seen & ~volume):
        raise ValueError("Boundary-only voxels cannot be sampled")
    cells = np.argwhere(seen) - offset
    if excluded is not None:
        lower = np.argwhere(below) - offset
        lower[:, 2] = -lower[:, 2] - 1
        excluded.extend(lower.tolist())
        print(f"[Voxels] {len(lower)} additional cells below base, excluded from all targets.", flush=True)
    print(f"[Voxels] {count}/{meta['samples']} samples · {len(cells)}/{volume.sum()} cells", flush=True)
    if size is None:
        split, sizes = proportional_partition(cells, seed, share)
    else:
        split, sizes = partition(cells, seed, size), [size]
    data = dict(version=VERSION, sweep_version=meta.get("version", 1),
                physics=meta.get("mechanics", meta["physics"]), edge_m=edge, radius_m=radius, seed=seed,
                occupied=len(cells), total=int(volume.sum()), samples=count, growth=growth,
                field_sizes_per_quadrant=sizes, splits=split,
                holdout_share=1 - len(split["train"]) / len(cells))
    print({k:len(v) for k,v in split.items()}, flush=True)
    return data


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("logs/conti/arm-v1"))
    p.add_argument("--edge-mm", type=float, default=10)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--region-size", type=int, help="Override automatic sizing with a fixed field size.")
    group.add_argument("--holdout", type=float, default=.25, help="Total validation and test fraction.")
    p.add_argument("--seed", type=int, default=613)
    args = p.parse_args()
    data = build(args.folder, args.edge_mm / 1000, args.seed, args.region_size, args.holdout)
    with (args.folder / "voxels.json").open("x") as stream:
        json.dump(data, stream, allow_nan=False)


if __name__ == "__main__":
    cli()
