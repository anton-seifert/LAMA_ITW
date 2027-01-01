"""Measure constant-load caps for the opt-in simulated Conti sweep."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import time

import numpy as np

from robots.conti.sweep_blocks import SweepBlocks
from robots.conti.sweep_model import SweepModel

FOUR_WEIGHTS = ((1, 0, 0, 0), (.65, 0, 0, 0), (1, .5, 0, 0),
                (.5, 1, 0, 0), (1, 1, 0, 0))
FOUR_GRID_NM = (0, .0025, .005, .01, .02, .04, .06, .08, .085, .1, .125, .15, .2)
FIVE_WEIGHTS = ((1, 0, 0, 0), (1, .5, 0, 0), (.5, 1, 0, 0),
                (1, 1, 0, 0), (1, 0, 1, 0), (1, 1, 1, 1))


def load_hull(caps: np.ndarray) -> np.ndarray:
    """Return rounded supporting planes in deterministic order."""
    width = caps.shape[1]
    vertices = np.unique(np.vstack((np.zeros(width), caps)), axis=0)
    faces = vertices[np.asarray(list(combinations(range(len(vertices)), width)))]
    _, singular, vectors = np.linalg.svd(faces[:, 1:] - faces[:, :1], full_matrices=True)
    full_rank = singular[:, -1] > 1e-10
    normals = vectors[full_rank, -1]
    offsets = np.einsum("ij,ij->i", normals, faces[full_rank, 0])
    normals = np.vstack((normals, -normals))
    offsets = np.r_[offsets, -offsets]
    support = np.max(vertices @ normals.T - offsets, axis=0) < 1e-10
    return np.unique(np.round(np.column_stack((normals[support], offsets[support])), 12), axis=0)


def radial_scales(commands: np.ndarray, planes: np.ndarray) -> np.ndarray:
    dot = commands @ planes[:, :-1].T
    bound = planes[:, -1]
    active = (dot > 1e-14) & (bound > 1e-14)
    ratio = np.divide(bound, dot, out=np.full_like(dot, np.inf), where=active)
    return np.minimum(1, ratio.min(axis=1))


def _calibrate_pattern(job: tuple) -> dict:
    variant, kernel, weights, maximum, tolerance = job
    sim = SweepModel(variant)
    blocks = SweepBlocks(sim, kernel)
    weights = np.asarray(weights)
    results = []

    def measure(amplitude):
        row = blocks.calibrate_load(amplitude * weights)
        results.append(dict(amplitude_nm=amplitude, **row))
        return row["passed"]

    lower = 0.0
    if not measure(lower):
        raise RuntimeError(f"No valid unloaded calibration state for {variant}")

    if tolerance:
        upper = None
        for amplitude in sorted({value for value in FOUR_GRID_NM if 0 < value < maximum} | {maximum}):
            if not measure(amplitude):
                upper = amplitude
                break
            lower = amplitude
        while upper is not None and (upper - lower) * weights.max() > tolerance:
            midpoint = lower + (upper - lower) / 2
            if measure(midpoint):
                lower = midpoint
            else:
                upper = midpoint
    else:
        for amplitude in np.linspace(0, maximum, 11)[1:]:
            if not measure(float(amplitude)):
                break
            lower = float(amplitude)
    if lower <= 0:
        raise RuntimeError(f"No positive contiguous load cap for {variant}: {weights}")
    return dict(weights=weights.tolist(), cap_nm=(lower * weights).tolist(), cases=results)


def calibrate(variant: str, kernel, workers: int = 1) -> dict:
    """Recompute the load hull from independent resets of the selected model."""
    start = time.perf_counter()
    sim = SweepModel(variant)
    if variant == "four-local-axial":
        patterns = [np.roll(row, rotation) for row, rotation in product(FOUR_WEIGHTS, range(4))]
        tolerance = .001
    else:
        patterns = np.unique([np.roll(row, rotation) for row, rotation in product(FIVE_WEIGHTS, range(4))], axis=0)
        tolerance = 0.0
    jobs = [(variant, kernel, pattern, sim.control_limit_nm, tolerance) for pattern in patterns]
    if workers == 1:
        rows = list(map(_calibrate_pattern, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_calibrate_pattern, jobs))
    return dict(model_sha256=sim.model_sha256(), patterns=rows,
                calibration_height_limit_mm=None, angle_sum_limit_deg=180,
                elapsed_s=time.perf_counter() - start)
