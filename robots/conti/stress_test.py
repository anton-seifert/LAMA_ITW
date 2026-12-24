"""Reproduce the 10 ms control stress test with no policy or post-step corrections."""
import argparse
from pathlib import Path

import mujoco
import numpy as np


def probe(xml, seed, torque):
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    slides = model.jnt_qposadr[model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE]
    if model.nu != 4 or len(slides) == 0 or not 0 < torque <= min(model.actuator_ctrlrange[:, 1]):
        raise ValueError("This test needs four motors, axial slides and an in-range positive torque.")
    substeps = round(0.01 / model.opt.timestep)
    if substeps < 1 or not np.isclose(substeps * model.opt.timestep, 0.01):
        raise ValueError("The timestep must divide 10 ms into whole physics steps.")
    rng = np.random.default_rng(seed)
    reversals = [[1, 1, 0, 0], [0, 0, 1, 1], [0, 1, 1, 0], [1, 0, 0, 1], [0, 0, 0, 0],
                 [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0], [0, 0, 0, 0]]
    actions = np.vstack((reversals, rng.uniform(0, 1, (50, 4)), np.zeros(4),
                         rng.choice([0., 1.], size=(100, 4))))
    peak = -np.inf
    for control in actions:
        data.ctrl[:] = torque * control
        for _ in range(substeps):
            mujoco.mj_step(model, data)
            if data.warning.number.any() or not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                raise RuntimeError(f"Unstable simulation at {data.time} s")
            peak = max(peak, data.qpos[slides].max())
    print(f"seed {seed}, {torque:g} Nm, {len(actions)} commands, peak slide {peak * 1e6:.3f} µm", flush=True)
    if peak > 1e-5:
        raise RuntimeError("Axial extension exceeds the 10 µm numerical tolerance.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_xml = Path(__file__).resolve().parents[2] / "assets/continuum_parametric.xml"
    parser.add_argument("--xml", type=Path, default=default_xml)
    parser.add_argument("--seed", type=int, nargs="+", default=[786321, 1207, 13211, 2043789])
    parser.add_argument("--torque", type=float, default=4.6)
    args = parser.parse_args()
    for seed in args.seed:
        probe(args.xml, seed, args.torque)
