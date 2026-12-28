"""Measure a parametric arm at every physics step, including load transitions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np

from robots.conti.arm import arm_config, TORQUE_NM
from robots.conti.config_baseline import get_config
from robots.conti.test_set import physics_signature

VERSION = 2


# Each entry contains an end command and the duration of a linear ramp in 10 ms ticks.
def plane(angle):
    """Match pair sums and differential magnitudes across directions, without clipping."""
    x, y = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    direction = np.array([x, y, -x, -y])
    ramps = [(45, np.zeros(4))]
    for preload in (.10, .20, .30, .40, .50, .60, .70, .80, .90):
        amplitude = min(preload, 1 - preload)
        for ticks, fraction in ((35, 0), (90, 1), (35, 1), (180, -1), (35, -1), (90, 0)):
            ramps.append((ticks, preload + fraction * amplitude * direction))
    ramps.append((80, np.zeros(4)))
    return ramps


def single(turn):
    """Sweep one drive fully both ways, including high load on all three peers."""
    ramps = [(45, np.zeros(4))]
    for bias, opposite in ((0, 0), (.25, 0), (.5, .25), (.5, .5), (.75, .5),
                           (.75, .75), (.9, .9), (1, 1), (1, 0), (0, 1)):
        for ticks, m1 in ((50, 0), (125, 1), (45, 1), (125, 0), (45, 0)):
            ramps.append((ticks, np.roll([m1, bias, opposite, bias], turn)))
    ramps.append((80, np.zeros(4)))
    return ramps


def envelope(angle):
    """Use all available differential torque, including the corners on diagonals."""
    radians = np.radians(angle)
    xy = np.array([np.cos(radians), np.sin(radians)])
    xy /= np.max(np.abs(xy))
    positive = np.r_[np.maximum(xy, 0), np.maximum(-xy, 0)]
    ramps = [(45, np.zeros(4))]
    # A common offset on opposite motors changes compression without changing their difference.
    for load in (0., .25, .5, .75, 1.):
        for bias in (np.zeros(2), np.ones(2), np.array([1., 0.]), np.array([0., 1.])):
            target = load * positive + np.tile((1 - load * np.abs(xy)) * bias, 2)
            ramps.extend([(70, target), (30, target)])
    ramps.append((80, np.zeros(4)))
    return ramps


def commands(name, limit=TORQUE_NM):
    if name == "arc":
        # Compare continuously rotating motor differences to a simultaneous fixed-axis run.
        t = np.linspace(0, 1, 1501)
        a = t * np.pi/2
        fixed = np.tile([1., .5, 0., .5], (len(a), 1))
        moving = .5 + .5 * np.stack((np.cos(a), np.sin(a), -np.cos(a), -np.sin(a)), axis=1)
        prefix = np.linspace(np.zeros(4), fixed[0], 101)
        hold = np.repeat(fixed[:1], 120, axis=0)
        return np.vstack((prefix, hold, moving, np.repeat(moving[-1:], 120, axis=0))) * limit
    if name == "reference":
        fixed = commands("arc", limit)
        fixed[221:] = fixed[220]
        return fixed
    if name.startswith("edge"):
        # Saturated neighbouring motors reach beyond the circular differential envelope.
        turn = int(name[4:])
        ramps = [(45, np.zeros(4))]
        for preload in (0., .2, .4, .6, .8):
            for x, y in ((1, 0), (1, 1), (0, 1), (1, 1), (0, 0)):
                ramps.append((110, np.roll([x, y, preload, preload], turn)))
                ramps.append((45, ramps[-1][1]))
    elif name.startswith("full"):
        ramps = envelope(float(name[4:]))
    elif name.startswith("angle"):
        ramps = plane(float(name[5:]))
    elif name.startswith("drive"):
        ramps = single(int(name[5:]) - 1)
    else:
        rng = np.random.default_rng(413 + int(name[3:]))
        values = np.vstack((list(product((0., 1.), repeat=4)), rng.uniform(size=(48, 4))))
        rng.shuffle(values)
        ramps = [(45, np.zeros(4))] + [(55, v) for v in values] + [(80, np.zeros(4))]
    prev = np.zeros(4)
    seq = []
    for steps, target in ramps:
        seq.extend(np.linspace(prev, target, steps + 1)[1:])
        prev = target
    return np.clip(seq, 0, 1) * limit


def measure(job):
    path, name, control_dt = job
    model = mujoco.MjModel.from_xml_path(str(path / "robot.xml"))
    d = mujoco.MjData(model)
    dt = model.opt.timestep
    stride = round(control_dt / dt)
    if not np.isclose(stride * dt, control_dt):
        raise ValueError("Non-integer sweep stride")
    ctrl = commands(name, float(model.actuator_ctrlrange[0, 1]))
    tcp = np.empty((len(ctrl) * stride + 1, 3))
    tip = d.site("tcp").xpos
    qpos = np.empty((len(ctrl)+1, model.nq))
    from robots.conti.bending import _boundary_frames
    _, ids = _boundary_frames(model)
    spine = np.empty((len(ctrl)+1, len(ids), 3))
    for k, u in enumerate(ctrl):
        d.ctrl[:] = u
        qpos[k] = d.qpos
        # implicitfast leaves site positions at the start of the integrated step.
        for j in range(stride):
            mujoco.mj_step(model, d)
            tcp[k * stride + j] = tip
            if j == 0:
                spine[k] = d.site_xpos[ids]
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError(f"{name} step {k}: MuJoCo warning or invalid state")
    mujoco.mj_forward(model, d)
    tcp[-1], spine[-1], qpos[-1] = tip, d.site_xpos[ids], d.qpos
    np.testing.assert_allclose(tcp[::stride], spine[:, -1], atol=1e-10)
    np.savez_compressed(path / f"{name}.npz", tcp=tcp, dt=dt, stride=stride, ctrl=ctrl,
                        qpos=qpos, spine=spine)
    return name, len(tcp)


def rotate(xyz, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def summarize(path, names):
    errors = []
    with np.load(path / "angle0.npz") as f:
        ref = f["tcp"]
    for name in names:
        if name.startswith("angle"):
            angle = float(name[5:])
            with np.load(path / f"{name}.npz") as f:
                actual = f["tcp"]
            error = np.linalg.norm(actual - rotate(ref, angle), axis=1)*1000
            errors.append(dict(degrees=angle, mean_mm=float(error.mean()),
                               p95_mm=float(np.percentile(error, 95)), max_mm=float(error.max())))
    return errors


def trace(folder, name):
    with np.load(folder / f"{name}.npz") as f:
        return f["spine"] * 1000, np.vstack((f["ctrl"][0], f["ctrl"])) * 1000, float(f["dt"] * f["stride"])


def comparison(folder):
    """Compare the rotating command to the matching fixed load at each command tick."""
    spine, commands, dt = trace(folder, "arc")
    reference = trace(folder, "reference")[0]
    direction = np.degrees(np.arctan2(commands[:, 1]-commands[:, 3], commands[:, 0]-commands[:, 2]))
    rotated = np.stack([rotate(xyz, a) for xyz, a in zip(reference, direction, strict=True)])
    error = np.linalg.norm(spine[:, -1]-rotated[:, -1], axis=1)
    return spine, commands, dt, rotated, direction, error


def arc_summary(folder):
    _, _, dt, _, _, error = comparison(folder)
    return dict(sample_interval_s=dt, mean_mm=float(error.mean()), max_mm=float(error.max()),
                p95_mm=float(np.percentile(error, 95)))


def scan(path, workers, config=None):
    """Record an independent copy of the exact arm used for training."""
    from robots.conti.workspace import mechanical_signature

    path.mkdir(parents=True, exist_ok=False)
    if config is None:
        config = arm_config(get_config(), path / "robot.xml")
    else:
        shutil.copyfile(config["robot_model_path"], path / "robot.xml")
    radius = sum(config["arm_parameters"]["lengths_m"])
    if workers < 1:
        raise ValueError("Expected at least one sweep worker.")
    # Dense first quadrant, sparser independent checks elsewhere. Each plane sweeps both ways.
    names = [f"angle{a:g}" for a in [*np.arange(0, 91, 7.5), *range(105, 360, 15)]]
    names += [f"drive{i+1}" for i in range(4)] + [f"mix{i}" for i in range(8)]
    names.extend(["arc", "reference"])
    names.extend(f"edge{i}" for i in range(4))
    names.extend(f"full{a}" for a in range(0, 360, 15))
    jobs = [(path, name, config["control_timestep_s"]) for name in names]
    total = 0
    with ProcessPoolExecutor(workers) as pool:
        for i, (name, count) in enumerate(pool.map(measure, jobs), 1):
            total += count
            print(f"[Sweep {i}/{len(names)}] {name} · {count} TCP samples", flush=True)
    metadata = dict(physics=physics_signature(config), mechanics=mechanical_signature(config),
                    names=names, samples=total,
                    rotation=summarize(path, names), arc=arc_summary(path), radius_m=radius, version=VERSION)
    (path / "sweep.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    print(f"{total} TCP samples → {path}", flush=True)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("logs/conti/arm-v1"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.out.exists() or args.workers < 1:
        p.error("Choose a new output directory and at least one worker.")
    scan(args.out, args.workers)


if __name__ == "__main__":
    cli()
