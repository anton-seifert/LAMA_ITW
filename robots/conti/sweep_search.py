"""Checkpoint search, exact block validation, and radial/height occupancy."""

from collections import OrderedDict
from dataclasses import dataclass
from itertools import product

import numpy as np

from robots.conti.sweep_calibration import radial_scales
from robots.conti.sweep_trace import _check_block, terminal_valid


def occupied(xyz_m):
    xyz = np.asarray(xyz_m) * 1000
    xyz = xyz[xyz[:, 2] >= 2]
    height = np.floor((xyz[:, 2] - 2) / 10).astype(np.int32)
    radius = np.floor(np.hypot(xyz[:, 0], xyz[:, 1]) / 10).astype(np.int32)
    return frozenset(map(tuple, np.unique(np.column_stack((height, radius)), axis=0).tolist()))


def area_checkpoints(xyz, stride, period):
    points = xyz[::stride] * 1000
    z = points[:, 2]
    r = np.hypot(points[:, 0], points[:, 1])
    radial_velocity = np.gradient(r, period)
    edges = np.quantile(z[:-1], np.linspace(0, 1, 5))
    choices = {0}
    for lo, hi in zip(edges, edges[1:]):
        eligible = np.flatnonzero((z[:-1] >= lo) & (z[:-1] <= hi))
        if eligible.size:
            for vector in (r, radial_velocity):
                choices.update((int(eligible[np.argmin(vector[eligible])]),
                                int(eligible[np.argmax(vector[eligible])])))
    return sorted(choices)


def height_checkpoints(xyz, stride, period):
    z = xyz[::stride, 2]
    speed = np.gradient(z, period)
    quality = z - .12 * np.maximum(0, -speed)
    centers = [int(np.argmin(z)), int(np.argmin(speed))]
    for index in np.argsort(quality):
        if all(abs(index - center) * period >= .3 for center in centers):
            centers.append(int(index))
        if len(centers) >= 4:
            break
    return list(dict.fromkeys(centers))


@dataclass(frozen=True)
class Pulse:
    checkpoint: int
    drive_nm: tuple
    steps: int
    preload_nm: tuple
    preload_steps: int = 0


@dataclass
class Candidate:
    pulse: Pulse
    tcp_m: np.ndarray
    angles_deg: np.ndarray
    valid: bool

    @property
    def minimum_height_m(self):
        return float(self.tcp_m[:, 2].min())


class Search:
    def __init__(self, simulation, blocks, trace, caps, planes):
        self.sim = simulation
        self.blocks = blocks
        self.trace = trace
        self.caps = caps
        self.planes = planes
        self.neutral = tuple(np.zeros(simulation.model.nu))
        self.prefixes = {}
        self.completed = {}
        self.pulses = OrderedDict()
        self.physics_steps = 0
        self.prefix_min = np.minimum.accumulate(trace.tcp_m[:, 2])

    def segment(self, command, steps, minimum_m):
        chunks = []
        valid = True
        while steps:
            count = min(steps, self.sim.control_steps)
            xyz, bends, flags = self.blocks.advance(command, count)
            chunks.append((xyz, bends))
            self.physics_steps += len(xyz)
            valid = len(xyz) == count and _check_block(xyz, bends, flags, minimum_m)
            if not valid:
                break
            steps -= count
        return chunks, valid

    def replay(self, pulse, coast_s, *, independent=False, minimum_m=.002):
        key = (pulse, coast_s, minimum_m)
        if not independent and key in self.completed:
            return self.completed[key]
        prefix_key = (pulse.checkpoint, pulse.preload_nm, pulse.preload_steps, minimum_m)
        self.sim.restore(self.trace.checkpoints[pulse.checkpoint])
        sample = self.sim.sample()
        chunks = [(sample.tcp_m[None], sample.module_bend_deg[None])]
        if independent or prefix_key not in self.prefixes:
            preload, valid = self.segment(pulse.preload_nm, pulse.preload_steps, minimum_m)
            prefix_state = self.sim.checkpoint() if valid else None
            if not independent and pulse.preload_steps:
                self.prefixes[prefix_key] = preload, valid, prefix_state
        else:
            preload, valid, prefix_state = self.prefixes[prefix_key]
            if valid:
                self.sim.restore(prefix_state)
        chunks.extend(preload)
        coast_steps = round(coast_s / self.sim.dt)
        if coast_s == 7 and self.sim.profile is not None:
            coast_steps -= pulse.preload_steps + pulse.steps
        pulse_key = pulse, minimum_m
        if valid:
            if independent or pulse_key not in self.pulses:
                driven, valid = self.segment(pulse.drive_nm, pulse.steps, minimum_m)
                if not independent:
                    self.pulses[pulse_key] = (
                        driven, valid, self.sim.checkpoint() if valid else None)
                    if len(self.pulses) > 24:
                        self.pulses.popitem(last=False)
            else:
                driven, valid, pulse_state = self.pulses[pulse_key]
                self.pulses.move_to_end(pulse_key)
                if valid:
                    self.sim.restore(pulse_state)
            chunks.extend(driven)
        if valid:
            coast, valid = self.segment(self.neutral, coast_steps, minimum_m)
            chunks.extend(coast)
        xyz, bends = map(np.concatenate, zip(*chunks))
        candidate = Candidate(pulse, xyz, bends, valid and terminal_valid(self.sim))
        if not independent:
            self.completed[key] = candidate
        return candidate

    def area(self, reference):
        dt, stride = self.sim.dt, self.sim.control_steps
        centers = area_checkpoints(self.trace.tcp_m, stride, dt * stride)
        preload = tuple(np.full(self.sim.model.nu, .65 * radial_scales(
            np.ones((1, self.sim.model.nu)), self.planes)[0]))
        pulses = (
            Pulse(checkpoint, tuple(self.caps[index]), width * stride,
                  preload if (checkpoint + index + width) % 2 else self.neutral, 5 * stride)
            for checkpoint, index, width in product(centers, range(0, len(self.caps), 3), (4, 12))
        )
        shortlist = []
        for pulse in pulses:
            candidate = self.replay(pulse, .3)
            if candidate.valid:
                shortlist.append((len(occupied(candidate.tcp_m) - reference), pulse))
            self.completed.pop((pulse, .3, .002), None)
        shortlist.sort(key=lambda item: item[0], reverse=True)
        for _, pulse in shortlist[:8] + [(0, Pulse(0, self.neutral, stride, self.neutral, 5 * stride))]:
            candidate = self.replay(pulse, 7)
            if candidate.valid:
                return candidate
        raise RuntimeError("No valid full-length area continuation")
