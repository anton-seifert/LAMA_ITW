"""Prüfe die rotationssymmetrische Hülle und unabhängige Kontrollbahnen von V3."""
import json
from pathlib import Path
import sys

from . import sweep_v3 as sweep
import numpy as np


def polar(points):
    x, y, z = points.T
    r = np.hypot(x, y)
    return np.minimum(89, np.degrees(np.arctan2(r, z)).astype(int)), np.hypot(r, z)


def evaluate(folder):
    data = json.loads((folder / "analysis.json").read_text())
    edge, radius = data["edge_m"], data["radius_m"]
    profiles = {k: set(map(tuple, v)) for k, v in data["profiles"].items()}
    measured = profiles["v3_direct"] | profiles["v2_baseline"]
    controls = set()
    for path in sorted(folder.glob("control_*.npz")):
        points, _ = sweep._load_tcp(folder, path.stem)
        controls.update(map(tuple, sweep.cells_from_points(points, edge, radius).tolist()))
    n = int(np.ceil(radius / edge))
    lower, upper = np.full(90, np.inf), np.zeros(90)
    for angle in (0, 15, 30, 45):
        points, _ = sweep._load_tcp(folder, f"plane_{angle}")
        bins, lengths = polar(sweep._valid_points(points, radius))
        np.minimum.at(lower, bins, lengths)
        np.maximum.at(upper, bins, lengths)
        if angle in (0, 45):
            cells = set()
            xy = np.indices((2*n, 2*n)).reshape(2, -1).T - n
            for z in range(n):
                indices = np.column_stack((xy, np.full(len(xy), z)))
                b, distances = polar((indices + .5) * edge)
                mask = (distances >= lower[b]) & (distances <= upper[b])
                cells.update(map(tuple, indices[mask].tolist()))
            profiles[f"polar_{angle}"] = cells
    results = {"controls": len(controls), "measured": len(measured)}
    for key in [*data["methods"], "polar_0", "polar_45"]:
        cells = profiles[key]
        results[key] = dict(control_hits=len(cells & controls),
                            measured_hits=len(cells & measured), unchecked=len(cells - measured))
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])), indent=2))
