"""Area-led search for the local axial profile and global finalist selection."""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from robots.conti.sweep_calibration import radial_scales
from robots.conti.sweep_search import Pulse, area_checkpoints, occupied

FOUR_AREA_STEPS = 10_169_241


@dataclass(frozen=True)
class AreaTrial:
    pulse: Pulse
    cells: frozenset
    minimum_mm: float
    peak_deg: float


def _layers(cells):
    layers = {}
    for z, r in cells:
        layers.setdefault(z, set()).add(r)
    return layers


def _frontier(rows, base):
    base_layers = _layers(base)
    frontier = {}
    for row in rows:
        gain = len(row.cells - base)
        for layer, radial in _layers(row.cells).items():
            old = base_layers.get(layer)
            for direction, radius in ((-1, min(radial)), (1, max(radial))):
                if old and ((direction < 0 and radius >= min(old)) or
                            (direction > 0 and radius <= max(old))):
                    continue
                rank = (direction * radius, gain)
                key = layer, direction
                if key not in frontier or rank > frontier[key][0]:
                    frontier[key] = rank, row
    return [row for _, row in frontier.values()]


def short_trials(search, reference, budget):
    sim = search.sim
    indices = area_checkpoints(search.trace.tcp_m, sim.control_steps, sim.dt * sim.control_steps)
    indices.sort(key=lambda i: (search.trace.tcp_m[i * sim.control_steps, 2], i))
    symmetric = np.full(sim.model.nu, .65 * radial_scales(
        np.ones((1, sim.model.nu)), search.planes)[0])
    patterns = [*search.caps, *(.6 * search.caps + .4 * symmetric)]
    coarse = (
        Pulse(checkpoint, tuple(drive * scale), round(width / sim.dt),
              tuple(symmetric) if delay else search.neutral, round(delay / sim.dt))
        for width_index, (width, scale) in enumerate(product((.03, .06, .11, .16), (1, .8)))
        for index, drive in enumerate(patterns)
        for delay in ((0, .1) if (index + width_index) % 2 == 0 else (.1, 0))
        if not delay or np.ptp(drive) >= 1e-12
        for checkpoint in indices
    )
    rows = []
    seen = set()
    coast = round(.3 / sim.dt)

    def evaluate(catalogue, limit):
        for pulse in catalogue:
            if pulse in seen:
                continue
            prefix = pulse.checkpoint, pulse.preload_nm, pulse.preload_steps, .002
            cost = pulse.steps + coast
            if prefix not in search.prefixes:
                cost += pulse.preload_steps
            remaining = limit - search.physics_steps
            if cost > remaining:
                if remaining < coast + round(.03 / sim.dt):
                    break
                continue
            seen.add(pulse)
            result = search.replay(pulse, .3)
            search.completed.pop((pulse, .3, .002), None)
            if result.valid:
                rows.append(AreaTrial(pulse, occupied(result.tcp_m),
                                      result.minimum_height_m * 1000,
                                      float(result.angles_deg.sum(axis=1).max())))

    evaluate(coarse, round(.72 * budget))
    ranked = sorted(rows, key=lambda row: len(row.cells - reference), reverse=True)
    priorities = list(dict.fromkeys(ranked[:15] + _frontier(rows, reference)))
    fine = (
        replace(row.pulse, drive_nm=tuple(np.asarray(row.pulse.drive_nm) * scale),
                steps=round(row.pulse.steps * width_scale),
                preload_nm=tuple(symmetric) if row.pulse.preload_steps + delta > 0 else search.neutral,
                preload_steps=max(0, row.pulse.preload_steps + delta))
        for scale, width_scale, delta in (
            (.95, 1.15, 0), (.9, .85, 0), (1, 1.25, 500), (.85, 1.4, 500),
            (.92, .75, -500), (.85, 1.2, -500),
        )
        for row in priorities
    )
    evaluate(fine, budget)
    if budget - search.physics_steps >= coast + round(.03 / sim.dt):
        evaluate(coarse, budget)
    if not rows:
        raise RuntimeError("No valid short area continuation")
    return rows


def finalists(lanes, base):
    primary = {}
    covered = set(base)
    while len(primary) < len(lanes):
        choices = ((name, row) for name, lane in lanes.items() if name not in primary for row in lane)
        name, row = max(choices, key=lambda item: len(item[1].cells - covered))
        primary[name] = row
        covered.update(row.cells)

    result = {}
    for name, lane in lanes.items():
        others = base.union(*(row.cells for key, row in primary.items() if key != name))
        layers = _layers(others)
        distinct = [row for row in lane if row.pulse != primary[name].pulse]
        stable = [row for row in distinct if row.minimum_mm > 8 and row.peak_deg < 160]
        complementary = [row for row in stable if row.pulse.preload_steps and any(
            z in layers and radius < min(layers[z]) for z, radius in row.cells - others)]
        other = max(complementary or stable or distinct,
                    key=lambda row: len(row.cells - others), default=None)
        result[name] = [primary[name], other] if other is not None else [primary[name]]
    return result


def select_verified(base, lanes):
    options = [[(candidate, occupied(candidate.tcp_m)) for candidate in lane if candidate.valid]
               for lane in lanes.values()]
    if any(not lane for lane in options):
        raise RuntimeError("The area search did not verify every lane")
    selected = max(product(*options), key=lambda choice: len(base.union(*(cells for _, cells in choice))))
    return {name: candidate for name, (candidate, _) in zip(lanes, selected, strict=True)}
