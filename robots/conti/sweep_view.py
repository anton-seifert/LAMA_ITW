"""Play a recorded sweep in MuJoCo without integrating new dynamics."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from shared.viewer import prefer_x11, require_display


def recording(folder=None):
    from robots.conti.arm_workspace import last_map, recording_for
    if folder is None:
        folder = recording_for(last_map())
    else:
        folder = recording_for(folder / "workspace.json")
    if not (folder / "sweep.json").is_file():
        raise ValueError("No recording for this map. Use train --arm [JSON] --resweep --prepare-only "
                         "or select --folder PATH.")
    meta = json.loads((folder / "sweep.json").read_text())
    print(f"[Sweep] {folder} · {meta['physics']['max_control_torque_nm']:g} N·m per motor", flush=True)
    return folder


def play(folder, name, speed):
    prefer_x11()
    require_display()
    import mujoco
    from mujoco import viewer

    with np.load(folder / f"{name}.npz") as f:
        q, u, dt = f["qpos"], f["ctrl"], float(f["stride"] * f["dt"])
    model = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))
    radius = json.loads((folder / "sweep.json").read_text())["radius_m"]
    model.geom_rgba[model.body("target").geomadr[0], 3] = 0
    data = mujoco.MjData(model)
    with viewer.launch_passive(model, data) as screen:
        with screen.lock():
            screen.cam.lookat[:] = (0, 0, .35 * radius)
            screen.cam.distance = 2.2 * radius
            screen.cam.azimuth = 90
            screen.cam.elevation = -12
        start = time.monotonic()
        while screen.is_running():
            i = min(int((time.monotonic()-start)*speed/dt), len(q)-1)
            with screen.lock():
                data.qpos[:] = q[i]
                data.ctrl[:] = u[max(0, i-1)]
                data.time = i * dt
                mujoco.mj_forward(model, data)
            values = "   ".join(f"M{j+1} {x*1000:.2f}" for j,x in enumerate(data.ctrl))
            screen.set_texts((None, None, f"{name}   {i*dt:.2f} s   {speed:g}x", f"{values}   mNm"))
            screen.sync()
            if i == len(q)-1:
                break
            time.sleep(.005)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", nargs="?", default="drive1")
    p.add_argument("speed", nargs="?", default="05")
    p.add_argument("--folder", type=Path, help="Workspace or recording directory. Defaults to the last measured map.")
    args = p.parse_args()
    from robots.conti.shortcuts import parse_speed
    try:
        folder = recording(args.folder)
        if not args.name.replace(".", "").isalnum() or not (folder / f"{args.name}.npz").is_file():
            raise ValueError(f"No {args.name} recording. Generate a sweep with python -m robots.conti.sweep.")
        play(folder, args.name, parse_speed(args.speed))
    except (ValueError, OSError, argparse.ArgumentTypeError) as error:
        p.error(str(error))


if __name__ == "__main__":
    cli()
