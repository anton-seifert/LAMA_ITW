"""Generate and validate fresh constrained sweeps with restorable checkpoints."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from robots.conti.sweep_calibration import radial_scales
from robots.conti.workspace_pipeline import raw_plan


@dataclass
class SweepTrace:
    tcp_m: np.ndarray
    angles_deg: np.ndarray
    commands_nm: np.ndarray
    checkpoints: np.ndarray
    requested_nm: np.ndarray

    @property
    def minimum_height_m(self) -> float:
        return float(self.tcp_m[:, 2].min())

    @property
    def maximum_angle_sum_deg(self) -> float:
        return float(self.angles_deg.sum(axis=1).max())


def base_plans(sim):
    plans = raw_plan(sim.control_limit_nm)
    if sim.profile is None:
        return plans
    return [(name, (commands.astype(np.float64) * .425).astype(commands.dtype), metadata)
            for name, commands, metadata in plans]


def _check_block(xyz, angles, flags, minimum_m=.002):
    return not (
        flags.any() or not np.isfinite(angles).all() or not np.isfinite(xyz).all()
        or xyz[:, 2].min() < minimum_m or angles.sum(axis=1).max() >= 180
    )


def terminal_valid(sim):
    sim.scratch.qpos[:] = sim.data.qpos
    sim.scratch.qvel[:] = sim.data.qvel
    sim.scratch.ctrl[:] = sim.data.ctrl
    sim.scratch.qfrc_applied[:] = sim.data.qfrc_applied
    mj.mj_forward(sim.model, sim.scratch)
    return not sim.scratch.warning.number.any() and not sim.floor_contact(sim.scratch)


def adaptive_trace(sim, blocks, commands, hull) -> SweepTrace:
    sim.reset()
    stride = sim.control_steps
    count = len(commands) * stride + 1
    xyz = np.empty((count, 3))
    angles = np.empty((count, len(sim.boundaries) - 1))
    checkpoints = np.empty((len(commands) + 1, sim.state_size))
    applied = np.empty_like(commands, dtype=np.float64)
    sample = sim.sample()
    if not sample.finite or not _check_block(sample.tcp_m[None], sample.module_bend_deg[None],
                                             sim.data.warning.number) or sim.floor_contact(sim.data):
        raise RuntimeError("The initial state violates the sweep constraints")
    xyz[0], angles[0] = sample.tcp_m, sample.module_bend_deg
    totals = np.empty(count)
    totals[0] = angles[0].sum()
    scales = radial_scales(commands, hull)
    previous = np.zeros(sim.model.nu)
    rate_window = round(.05 / sim.dt)
    control_period = stride * sim.dt
    for index, (wanted, scale) in enumerate(zip(commands, scales, strict=True)):
        start = index * stride
        checkpoints[index] = sim.checkpoint()
        past = max(0, start - rate_window)
        rate = max(0, (totals[start] - totals[past]) / ((start - past) * sim.dt)) if start else 0
        feedback = np.clip((165 - (totals[start] + .15 * rate)) / 30, 0, 1)
        if sim.profile is None:
            target = wanted * scale * feedback
        else:
            target = wanted * (scale * feedback)
        slew = np.divide(previous + .25 * control_period, target,
                         out=np.full(sim.model.nu, np.inf), where=target > 0)
        previous = target * min(1, float(slew.min()))
        applied[index] = previous
        points, bends, flags = blocks.advance(previous, stride)
        if len(points) != stride or not _check_block(points, bends, flags):
            raise RuntimeError(f"Sweep constraints violated in control period {index}")
        interval = slice(start + 1, start + stride + 1)
        xyz[interval] = points
        angles[interval] = bends
        totals[interval] = bends.sum(axis=1)
    if not terminal_valid(sim):
        raise RuntimeError("The terminal state violates the sweep constraints")
    checkpoints[-1] = sim.checkpoint()
    return SweepTrace(xyz, angles, applied, checkpoints, commands)
