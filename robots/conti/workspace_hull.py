"""Deterministic Python port of the V3.4 radial envelope used by the viewer."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from robots.conti import sweep_v3_1


HULL_ALGORITHM = "pchip-adaptive-v1"
DEFAULTS = {
    "inner_algorithm": "spline",
    "outer_algorithm": "adaptive",
    "support_count": 4,
    "smoothing": 0.0,
    "adaptive_tolerance_mm": 0.0,
    "curve_pad_mm": 9.0,
    "fix_top": True,
    "fix_bottom": True,
}


def pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Shape-preserving cubic Hermite derivatives, matching the JS card."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    slopes = np.zeros(n, dtype=float)
    if n < 2:
        return slopes
    h = np.diff(x)
    delta = np.diff(y) / h
    if n == 2:
        return np.full(2, delta[0], dtype=float)
    for i in range(1, n - 1):
        if delta[i - 1] == 0 or delta[i] == 0 or np.sign(delta[i - 1]) != np.sign(delta[i]):
            slopes[i] = 0.0
        else:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            slopes[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])

    def endpoint(h0, h1, d0, d1):
        value = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(value) != np.sign(d0):
            return 0.0
        if np.sign(d0) != np.sign(d1) and abs(value) > abs(3 * d0):
            return 3 * d0
        return value

    slopes[0] = endpoint(h[0], h[1], delta[0], delta[1])
    slopes[-1] = endpoint(h[-1], h[-2], delta[-1], delta[-2])
    return slopes


def pchip_value(x: np.ndarray, y: np.ndarray, slopes: np.ndarray, query: float) -> float:
    if len(x) < 2:
        return float(y[0])
    index = min(max(int(np.searchsorted(x, query, side="right") - 1), 0), len(x) - 2)
    h = x[index + 1] - x[index]
    t = (query - x[index]) / h
    t2, t3 = t * t, t * t * t
    return float((2 * t3 - 3 * t2 + 1) * y[index]
                 + (t3 - 2 * t2 + t) * h * slopes[index]
                 + (-2 * t3 + 3 * t2) * y[index + 1]
                 + (t3 - t2) * h * slopes[index + 1])


def _runs(counts: np.ndarray) -> list[list[int]]:
    present = np.flatnonzero(np.asarray(counts) > 0).tolist()
    if not present:
        return []
    out, active = [], [present[0]]
    for index in present[1:]:
        if index == active[-1] + 1:
            active.append(index)
        else:
            out.append(active)
            active = [index]
    out.append(active)
    return out


def _supports(run: list[int], interior: int) -> list[int]:
    if len(run) < 2:
        return run[:]
    want = min(len(run), max(2, int(interior) + 2))
    values = []
    for k in range(want):
        index = run[round(k * (len(run) - 1) / (want - 1))]
        if index not in values:
            values.append(index)
    if values[0] != run[0]:
        values.insert(0, run[0])
    if values[-1] != run[-1]:
        values.append(run[-1])
    return values


def _pchip_fit(knots: list[tuple[float, float]], queries: list[int]) -> list[float]:
    ordered = sorted(knots)
    x = np.asarray([item[0] for item in ordered], dtype=float)
    y = np.asarray([item[1] for item in ordered], dtype=float)
    if len(x) < 2:
        return [float(y[0])] * len(queries)
    slopes = pchip_slopes(x, y)
    return [pchip_value(x, y, slopes, float(q)) for q in queries]


def _adaptive_run(run: list[int], values: np.ndarray, support_count: int,
                  tolerance: float, boundaries: dict[str, tuple[float, float]] | None = None,
                  *, inner: bool = False) -> tuple[list[tuple[int, float]], list[dict], float]:
    boundaries = boundaries or {}
    chosen = {run[0], run[-1]}

    def knots():
        result = [(float(index), float(values[index])) for index in sorted(chosen)]
        result.extend((float(index), float(value)) for index, value in boundaries.values())
        return sorted(result)

    added, max_miss = 0, math.inf
    current = knots()
    while added < max(0, int(support_count)):
        x = np.asarray([item[0] for item in current], dtype=float)
        y = np.asarray([item[1] for item in current], dtype=float)
        slopes = pchip_slopes(x, y)
        best_index, best_miss = None, 0.0
        for index in run:
            if index in chosen:
                continue
            prediction = pchip_value(x, y, slopes, float(index))
            miss = prediction - values[index] if inner else values[index] - prediction
            if miss > best_miss:
                best_index, best_miss = index, float(miss)
        max_miss = best_miss
        if best_index is None or best_miss <= tolerance:
            break
        chosen.add(best_index)
        added += 1
        current = knots()

    x = np.asarray([item[0] for item in current], dtype=float)
    y = np.asarray([item[1] for item in current], dtype=float)
    slopes = pchip_slopes(x, y)
    fitted = [(index, pchip_value(x, y, slopes, float(index))) for index in run]
    residual = [((value - values[index]) if inner else (values[index] - value))
                for index, value in fitted if index not in chosen]
    max_miss = max([0.0, *residual])
    support_rows = [dict(index=index, value=value, adaptive=index in chosen and index not in (run[0], run[-1]))
                    for index, value in current if index not in boundaries]
    for name, (index, value) in boundaries.items():
        support_rows.append(dict(index=index, value=value, endpoint=name))
    return fitted, support_rows, max_miss


def fit_contours(lower: np.ndarray, upper: np.ndarray, counts: np.ndarray,
                 length_mm: float, *, options: dict | None = None) -> dict:
    """Fit inner PCHIP and adaptive outer PCHIP with the card's defaults."""
    opts = dict(DEFAULTS)
    if options:
        opts.update(options)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    counts = np.asarray(counts, dtype=int)
    inner = np.full(90, np.nan, dtype=float)
    outer = np.full(90, np.nan, dtype=float)
    all_supports = {"inner": [], "outer": []}

    # The card uses one run for the six evenly-spaced spline knots. The generic
    # handling below also keeps empty angular bins empty when sources have gaps.
    runs = _runs(counts)
    supports = _supports(runs[0], int(opts["support_count"])) if runs else []
    for run_index, run in enumerate(runs):
        inner_knots = [(float(i), float(lower[i])) for i in _supports(run, int(opts["support_count"]))]
        for index, value in zip(run, _pchip_fit(inner_knots, run), strict=True):
            inner[index] = value
        all_supports["inner"].extend({"index": i, "value": float(lower[i])} for i in _supports(run, int(opts["support_count"])))

        bounds = {}
        if run_index == 0 and opts["fix_top"]:
            bounds["top"] = (-0.5, float(length_mm))
        bottom_r = None
        if opts["fix_bottom"]:
            candidates = []
            for angle in range(90):
                if counts[angle] <= 0 or not np.isfinite(upper[angle]):
                    continue
                theta = math.radians(angle + 0.5)
                r = upper[angle] * math.sin(theta)
                z = upper[angle] * math.cos(theta)
                if z <= 20.0:
                    candidates.append(r)
            bottom_r = max(candidates) if candidates else None
        if run_index == len(runs) - 1 and bottom_r is not None:
            bounds["bottom"] = (89.5, float(bottom_r))
        fitted, support_rows, _ = _adaptive_run(run, upper, int(opts["support_count"]),
                                                float(opts["adaptive_tolerance_mm"]), bounds)
        for index, value in fitted:
            outer[index] = value
        all_supports["outer"].extend(support_rows)

    pad = max(0.0, float(opts["curve_pad_mm"]))
    inner = np.where(np.isfinite(inner), np.clip(inner - pad, 0.0, length_mm), np.nan)
    outer = np.where(np.isfinite(outer), np.clip(outer + pad, 0.0, length_mm), np.nan)
    both = np.isfinite(inner) & np.isfinite(outer)
    crossed = both & (inner > outer)
    midpoint = (inner[crossed] + outer[crossed]) / 2
    inner[crossed] = midpoint
    outer[crossed] = midpoint
    # Endpoints are fit conditions; pad is applied before the same hard clamp
    # as in the interactive card, so the top anchor remains exactly L.
    if runs and opts["fix_top"] and runs[0][0] == 0:
        outer[0] = length_mm
    return dict(inner_mm=inner.tolist(), outer_mm=outer.tolist(), counts=counts.tolist(),
                inner_supports=all_supports["inner"], outer_supports=all_supports["outer"],
                crossed_bins=int(crossed.sum()), length_mm=float(length_mm), pad_mm=pad,
                options=opts)


def _center_distance(cell: tuple[int, int, int], edge_m: float) -> float:
    x, y, z = (axis + 0.5 for axis in cell)
    return math.sqrt(x * x + y * y + z * z) * edge_m


def estimate_cells(contours: dict, edge_m: float, length_m: float) -> set[tuple[int, int, int]]:
    """Rotate valid radial hull intervals through XYZ voxel centers, inside L."""
    n = int(math.ceil(length_m / edge_m))
    axis = (np.arange(-n, n, dtype=float) + 0.5) * edge_m
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    radial = np.hypot(xx, yy)
    inner = np.asarray(contours["inner_mm"], dtype=float) / 1000.0
    outer = np.asarray(contours["outer_mm"], dtype=float) / 1000.0
    counts = np.asarray(contours["counts"], dtype=int)
    cells: set[tuple[int, int, int]] = set()
    for zbin in range(n):
        z = (zbin + 0.5) * edge_m
        dist = np.hypot(radial, z)
        angle = np.clip(np.floor(np.degrees(np.arctan2(radial, z))).astype(int), 0, 89)
        lo, hi = inner[angle], outer[angle]
        allowed = ((counts[angle] > 0) & np.isfinite(lo) & np.isfinite(hi)
                   & (dist <= length_m + 1e-12) & (dist >= lo - 1e-11) & (dist <= hi + 1e-11))
        for ix, iy in np.argwhere(allowed):
            cells.add((int(ix - n), int(iy - n), zbin))
    return cells


def derive(points: Iterable[np.ndarray], edge_m: float, radius_m: float,
           length_mm: float, *, options: dict | None = None) -> dict:
    """Derive direct, rotated, hull and final layers from measured TCP arrays."""
    from robots.conti import sweep_v3

    lower = np.full(90, np.inf, dtype=float)
    upper = np.full(90, -np.inf, dtype=float)
    counts = np.zeros(90, dtype=np.int64)
    measured: set[tuple[int, int, int]] = set()
    profile: set[tuple[int, int]] = set()
    folded: set[tuple[int, int]] = set()
    signed: set[tuple[int, int]] = set()
    sample_count = 0
    per_trace = {}
    measured_before = 0
    for index, points_i in enumerate(points):
        tcp = np.asarray(points_i, dtype=float)
        valid = np.isfinite(tcp).all(axis=1) & (tcp[:, 2] >= 0) & (np.sum(tcp * tcp, axis=1) <= radius_m**2)
        p = tcp[valid]
        sample_count += len(p)
        if len(p):
            radial = np.hypot(p[:, 0], p[:, 1])
            angle = np.clip(np.floor(
                np.degrees(np.arctan2(radial, np.maximum(p[:, 2], 0.0)))).astype(int), 0, 89)
            distance = np.hypot(radial, p[:, 2]) * 1000.0
            np.minimum.at(lower, angle, distance)
            np.maximum.at(upper, angle, distance)
            np.add.at(counts, angle, 1)
            measured.update(map(tuple, sweep_v3.cells_from_points(p, edge_m, radius_m).tolist()))
            profile.update(sweep_v3_1._ring_profile(p, edge_m, radius_m))
            count = int(math.ceil(radius_m / edge_m))
            rb = np.floor(radial / edge_m).astype(int)
            zb = np.floor(p[:, 2] / edge_m).astype(int)
            xb = np.floor(p[:, 0] / edge_m).astype(int)
            folded.update((int(r), int(z)) for r, z in zip(rb, zb, strict=True)
                          if 0 <= r < count and 0 <= z < count)
            signed.update((int(x), int(z)) for x, z in zip(xb, zb, strict=True)
                          if -count <= x < count and 0 <= z < count)
        per_trace[str(index)] = len(measured) - measured_before
        measured_before = len(measured)
    lower[~np.isfinite(lower)] = np.nan
    upper[~np.isfinite(upper)] = np.nan
    rotated = sweep_v3_1._rotate_profile(profile, edge_m, radius_m)
    contours = fit_contours(lower, upper, counts, length_mm, options=options)
    hull = estimate_cells(contours, edge_m, length_mm / 1000.0)
    final = {cell for cell in measured if _center_distance(cell, edge_m) <= length_mm / 1000.0 + 1e-12}
    final.update(hull)
    return dict(measured_cells=sorted(measured), rotated_cells=sorted(rotated),
                hull_cells=sorted(hull), workspace_cells=sorted(final),
                folded_rz_cells=sorted(folded), signed_xz_cells=sorted(signed),
                polar=contours, sample_count_inside_sphere=int(sample_count),
                per_trace_cell_growth=per_trace,
                direct_centers_outside_length=sum(_center_distance(cell, edge_m) > length_mm / 1000.0 + 1e-12
                                                  for cell in measured),
                rotated_outside_length=sum(_center_distance(cell, edge_m) > length_mm / 1000.0 + 1e-12
                                           for cell in rotated),
                hull_outside_length=0)
