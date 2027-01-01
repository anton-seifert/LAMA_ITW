"""Near-base checkpoint and pulse policies for the local axial profile."""

from dataclasses import replace
from itertools import product

import numpy as np

from robots.conti.sweep_calibration import radial_scales
from robots.conti.sweep_search import Pulse

TARGET = .00225
HEIGHT_BAND = (.002, .0025)


def _checkpoints(xyz, dt, stride, slow):
    heights = xyz[:, 2] * 1000
    z = heights[::stride]
    speed = np.gradient(heights, dt)[::stride]
    minimum = np.argmin(heights)
    before = minimum // stride
    chosen = []
    for offset in (20, 80):
        candidates = np.flatnonzero(speed[:before] < -20)
        early = candidates[z[candidates] >= heights[minimum] + offset]
        if not len(candidates):
            break
        before = int((early if len(early) else candidates)[-1])
        chosen.append(before)
    if slow:
        first_arc = int(np.argmin(z[:round(1 / (dt * stride)) + 1]))
        for steps in (6, 12):
            index = max(0, first_arc - steps)
            while index > 0 and speed[index] >= -20:
                index -= 1
            if index in chosen:
                index = max(0, index - 1)
            if speed[index] < -20:
                chosen.append(index)
    return list(dict.fromkeys(chosen))


def search_local_axial(name, search):
    sim, trace = search.sim, search.trace
    slow = name.startswith("slow_")
    centers = _checkpoints(trace.tcp_m, sim.dt, sim.control_steps, slow)
    if not centers:
        raise RuntimeError(f"No descending sweep checkpoints for {name}")
    patterns = {}
    for cap in search.caps:
        patterns.setdefault(tuple(np.round(cap / cap.max(), 10)), tuple(cap))
    drives = list(patterns.values())
    measurements = {}

    def width(milliseconds):
        return round(milliseconds / 1000 / sim.dt)

    def evaluate(pulse):
        if pulse not in measurements:
            candidate = search.replay(pulse, .3, minimum_m=-np.inf)
            search.completed.pop((pulse, .3, -np.inf), None)
            measurements[pulse] = candidate.minimum_height_m, candidate.valid
        return measurements[pulse]

    def quality(pulse):
        minimum, valid = measurements[pulse]
        return not valid, abs(minimum - TARGET)

    for checkpoint in centers:
        requested = trace.requested_nm[checkpoint].astype(np.float64)
        controls = drives.copy()
        if requested.max() > 0:
            ratio = requested / requested.max()
            controls.append(tuple(ratio * radial_scales(ratio[None], search.planes)[0]))
        for drive, duration in product(controls, (20, 30, 40, 50, 60, 80)):
            evaluate(Pulse(checkpoint, drive, width(duration), search.neutral))

    candidates = [pulse for pulse in measurements if measurements[pulse][1] and measurements[pulse][0] >= 0]
    if candidates and min(quality(pulse)[1] for pulse in candidates) > .003:
        for index, checkpoint in enumerate(centers):
            by_drive = {}
            for pulse in sorted((p for p in candidates if p.checkpoint == checkpoint), key=quality):
                by_drive.setdefault(pulse.drive_nm, pulse)
            options = list(by_drive)[:3]
            if index >= 2:
                options.extend(drive for drive in drives[1:4] if drive in by_drive and drive not in options)
            for drive, duration in product(options, (100, 150, 200, 250, 275, 300, 325, 400, 600)):
                evaluate(Pulse(checkpoint, drive, width(duration), search.neutral))

    for pulse in sorted(measurements, key=quality)[:4]:
        milliseconds = round(pulse.steps * sim.dt * 1000)
        for duration in range(max(1, milliseconds - 15), milliseconds + 16):
            evaluate(replace(pulse, steps=width(duration)))

    def refine(pulses):
        ordered = sorted(set(pulses), key=lambda pulse: pulse.steps)
        for low, high in zip(ordered, ordered[1:]):
            low_value = measurements[low][0] - TARGET
            if low_value * (measurements[high][0] - TARGET) > 0:
                continue
            while high.steps - low.steps > 1:
                pulse = replace(low, steps=(low.steps + high.steps) // 2)
                minimum, valid = evaluate(pulse)
                if valid and HEIGHT_BAND[0] <= minimum <= HEIGHT_BAND[1]:
                    return
                offset = minimum - TARGET
                if offset * low_value > 0:
                    low, low_value = pulse, offset
                else:
                    high = pulse

    families = {}
    for pulse in measurements:
        families.setdefault((pulse.checkpoint, pulse.drive_nm), []).append(pulse)
    for group in sorted(families.values(), key=lambda group: min(quality(p)[1] for p in group))[:32]:
        refine(group)

    def reached(pulse):
        minimum, valid = measurements[pulse]
        return valid and HEIGHT_BAND[0] <= minimum <= HEIGHT_BAND[1]

    if slow or not any(map(reached, measurements)):
        for checkpoint in centers:
            if any(p.checkpoint == checkpoint and reached(p) for p in measurements):
                continue
            previous = trace.commands_nm[max(0, checkpoint - 1)]
            aligned = sorted(drives, key=lambda drive: -np.dot(drive, previous) / np.linalg.norm(drive))
            for delay in (800, 1400, 300, 180, 90, 0):
                for drive in aligned[:4]:
                    group = [Pulse(checkpoint, drive, width(duration), search.neutral, width(delay))
                             for duration in (140, 180, 220, 300)]
                    for pulse in group:
                        evaluate(pulse)
                    refine(group)
                    if any(p.checkpoint == checkpoint and reached(p) for p in measurements):
                        break
                if any(p.checkpoint == checkpoint and reached(p) for p in measurements):
                    break

    if slow:
        for checkpoint in centers[:2]:
            previous = trace.commands_nm[max(0, checkpoint - 1)]
            aligned = max(search.caps, key=lambda cap: np.dot(cap, previous) / np.linalg.norm(cap))
            for cap in (aligned, search.caps[5], search.caps[16]):
                low, high = .65, 1.0

                def scaled_pulse(scale):
                    return Pulse(checkpoint, tuple(cap * scale), width(350), search.neutral, width(1000))

                upper = evaluate(scaled_pulse(high))
                evaluate(scaled_pulse(low))
                if upper[0] > TARGET:
                    continue
                for _ in range(12):
                    scale = (low + high) / 2
                    pulse = scaled_pulse(scale)
                    minimum, _ = evaluate(pulse)
                    if reached(pulse):
                        break
                    if minimum > TARGET:
                        low = scale
                    else:
                        high = scale
                else:
                    continue
                break

    hits = sorted(filter(reached, measurements), key=lambda pulse: (-pulse.checkpoint, quality(pulse)[1]))
    fallback = sorted((pulse for pulse, (height, valid) in measurements.items()
                       if valid and height >= .002), key=quality)
    best = None
    for pulse in dict.fromkeys(hits + fallback[:10]):
        final = search.replay(pulse, 7)
        if not final.valid:
            continue
        if final.minimum_height_m <= HEIGHT_BAND[1]:
            return final
        if best is None or final.minimum_height_m < best.minimum_height_m:
            best = final
    if best is None:
        raise RuntimeError(f"No valid final height continuation for {name}")
    return best


def search_native(search, cap_depth):
    """Bracket the five-module height target and verify its long coast."""
    from robots.conti.sweep_search import height_checkpoints

    sim, trace = search.sim, search.trace
    stride, dt = sim.control_steps, sim.dt
    centers = height_checkpoints(trace.tcp_m, stride, dt * stride)
    deep = np.argsort(cap_depth)[:6]
    normalized = search.caps / np.linalg.norm(search.caps, axis=1)[:, None]
    tested = {}
    visited = set()
    finals = []

    def make(checkpoint, drive, duration):
        return Pulse(checkpoint, tuple(drive), round(duration / dt), search.neutral)

    def evaluate(pulse, coast, phase):
        identity = pulse, phase
        if identity in visited:
            return None
        visited.add(identity)
        candidate = search.replay(pulse, coast, minimum_m=.002)
        minimum = min(candidate.minimum_height_m, search.prefix_min[pulse.checkpoint * stride])
        row = minimum, float(candidate.angles_deg.sum(axis=1).max()), candidate.valid
        tested[identity] = row
        if phase == "final" and candidate.valid:
            finals.append((row, candidate))
        if phase != "final":
            search.completed.pop((pulse, coast, .002), None)
        return row

    def score(row):
        return abs(row[0] - TARGET), row[1]

    def reached(row):
        return row is not None and row[2] and HEIGHT_BAND[0] <= row[0] <= HEIGHT_BAND[1]

    def ranked():
        return sorted(((pulse, row) for (pulse, _), row in tested.items() if row[2]),
                      key=lambda item: score(item[1]))

    def bracket(group, coast, phase, limit):
        ordered = sorted((item for item in group if item[1][1] < 180),
                         key=lambda item: item[0].steps)
        for (low, lo), (high, hi) in zip(ordered, ordered[1:]):
            if (lo[0] - TARGET) * (hi[0] - TARGET) >= 0:
                continue
            left, right = low.steps * dt, high.steps * dt
            for _ in range(limit):
                duration = (left + right) * .5
                middle = make(low.checkpoint, low.drive_nm, duration)
                row = evaluate(middle, coast, phase)
                if row is None or reached(row):
                    return
                if (lo[0] - TARGET) * (row[0] - TARGET) > 0:
                    left, lo = middle.steps * dt, row
                else:
                    right = middle.steps * dt
            return

    for checkpoint in centers:
        applied = trace.commands_nm
        around = applied[max(0, checkpoint - 10):checkpoint + 1].mean(axis=0)
        if np.linalg.norm(around) < 1e-9:
            prior = applied[max(0, checkpoint - 150):checkpoint + 1]
            around = prior[np.linalg.norm(prior, axis=1).argmax()]
        aligned = deep[np.argmax(normalized[deep] @ around)]
        nearest = np.argsort(normalized @ around)[-3:]
        drives = np.unique(search.caps[np.r_[nearest, aligned]], axis=0)
        evaluate(make(checkpoint, search.neutral, 0), .85, "coarse")
        evaluate(make(checkpoint, search.caps[aligned], 2.4), .85, "coarse")
        for drive, duration in product(drives, (.12, .38, .85, 1.6)):
            evaluate(make(checkpoint, drive, duration), .85, "coarse")

    for pulse, _ in ranked()[:5]:
        if pulse.steps:
            for scale, offset in product((.75, .9, 1), (-.10, 0, .13)):
                evaluate(make(pulse.checkpoint, np.asarray(pulse.drive_nm) * scale,
                              max(.01, pulse.steps * dt + offset)), 1.35, "refine")

    families = {}
    for (pulse, _), row in tested.items():
        families.setdefault((pulse.checkpoint, pulse.drive_nm), []).append((pulse, row))
    for group in families.values():
        bracket(group, 1.35, "bracket", 12)

    shortlist = ranked()
    for pulse, _ in shortlist[:max(10, sum(reached(row) for _, row in shortlist))]:
        if reached(evaluate(pulse, 7, "final")):
            break

    if not any(reached(row) for row, _ in finals):
        families = {}
        for (pulse, phase), row in tested.items():
            if phase == "final" and pulse.steps:
                families.setdefault((pulse.checkpoint, pulse.drive_nm), []).append((pulse, row))
        for (checkpoint, drive), group in list(families.items())[:2]:
            base = group[0][0].steps * dt
            for duration in (max(.01, base - .17), base + .17):
                pulse = make(checkpoint, drive, duration)
                row = evaluate(pulse, 7, "final")
                if row is not None:
                    group.append((pulse, row))
            bracket(group, 7, "final", 10)
            if any(reached(row) for row, _ in finals):
                break

    if not any(reached(row) for row, _ in finals):
        drive = search.caps[int(np.argmin(cap_depth))]
        group = []
        for duration in (.03, .15, .35, .7, 1.4, 2.4):
            pulse = make(1, drive, duration)
            row = evaluate(pulse, 1.5, "early")
            group.append((pulse, row))
            if row[0] < .002:
                break
        bracket(group, 1.5, "early-tune", 13)
        for (pulse, phase), row in tested.copy().items():
            if phase == "early-tune" and reached(row):
                evaluate(pulse, 7, "final")
                break

    if not finals:
        raise RuntimeError("No valid final native height continuation")
    return min(finals, key=lambda item: score(item[0]))[1]
