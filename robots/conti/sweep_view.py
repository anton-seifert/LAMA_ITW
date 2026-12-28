"""Resolve, open, or replay a recorded continuum workspace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import tempfile
import time
import webbrowser

from shared.viewer import prefer_x11, require_display


def _legacy_recording_folders():
    from shared.paths import project_path

    project = project_path(".")
    candidates = [project / "logs/conti/arm-v2", project / "logs/conti/arm-v1",
                  *project.glob("logs/conti/workspaces/recordings/*"),
                  *project.glob("logs/conti/workspaces/*/recordings/*"),
                  *project.glob("logs/conti/workspaces/*")]
    result = []
    seen = set()
    for path in candidates:
        if (path not in seen and path.is_dir() and (path / "sweep.json").is_file()
                and (path / "robot.xml").is_file()):
            result.append(path)
            seen.add(path)
    return result


def recording(folder=None, *, trace_name=None):
    """Return a workspace folder that contains a sweep manifest."""
    from robots.conti import workspace_pipeline

    implicit = folder is None
    if folder is None:
        try:
            workspace_path = workspace_pipeline.last_map()
            folder = workspace_path.parent
        except ValueError:
            candidates = _legacy_recording_folders()
            folder = next((path for path in candidates if trace_name is None or
                           (path / f"{trace_name}.npz").is_file()), None)
            if folder is None:
                raise ValueError("Kein letzter Workspace oder Legacy-Sweep unter logs/conti/arm-v2 gefunden.")
    else:
        folder = Path(folder)
        if folder.is_file():
            if folder.name == "workspace.json":
                from robots.conti.arm_workspace import recording_for

                folder = recording_for(folder)
            elif folder.name == "sweep.json":
                folder = folder.parent
        elif not (folder / "sweep.json").is_file() and (folder / "workspace.json").is_file():
            from robots.conti.arm_workspace import recording_for

            folder = recording_for(folder / "workspace.json")
    manifest_path = folder / "sweep.json"
    if not manifest_path.is_file():
        from robots.conti.arm_workspace import recording_for
        workspace_path = folder if folder.name == "workspace.json" else folder / "workspace.json"
        folder = recording_for(workspace_path)
        manifest_path = folder / "sweep.json"
    if not manifest_path.is_file() and implicit:
        candidates = _legacy_recording_folders()
        folder = next((path for path in candidates if trace_name is None or
                       (path / f"{trace_name}.npz").is_file()), None)
        manifest_path = folder / "sweep.json" if folder is not None else manifest_path
    if not manifest_path.is_file():
        raise ValueError("Keine gespeicherten Sweep-Spuren für diesen Workspace.")
    meta = json.loads(manifest_path.read_text())
    print(f"[Sweep] {folder} · {meta.get('physics', {}).get('max_control_torque_nm', '?')} N·m je Motor",
          flush=True)
    return folder


def _trace(folder: Path, name: str, *, allow_legacy_fallback: bool = False):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name) or name in {".", ".."}:
        raise ValueError("Spurnamen dürfen nur Buchstaben, Ziffern, Punkt, Unterstrich und Bindestrich enthalten.")
    meta = json.loads((folder / "sweep.json").read_text())
    local = folder / f"{name}.npz"
    if local.is_file():
        return local, folder / "robot.xml", meta
    for row in meta.get("replay_traces", []):
        if row.get("name") == name:
            trace_path, xml_path = Path(row["trace_path"]), Path(row["robot_xml"])
            if trace_path.is_file() and xml_path.is_file():
                return trace_path, xml_path, meta
    if allow_legacy_fallback and not (folder / f"{name}.npz").is_file():
        candidates = _legacy_recording_folders()
        for candidate in candidates:
            if (candidate.is_dir() and (candidate / "sweep.json").is_file()
                    and (candidate / f"{name}.npz").is_file()
                    and (candidate / "robot.xml").is_file()):
                print(f"[Sweep] Legacy source · {candidate}", flush=True)
                return candidate / f"{name}.npz", candidate / "robot.xml", json.loads(
                    (candidate / "sweep.json").read_text())
    available = [row.get("name") for row in meta.get("replay_traces", [])]
    raise ValueError(f"Keine Spur {name!r}. Verfügbar: {', '.join(available) or 'keine'}.")


def play(folder, name, speed, *, allow_legacy_fallback=False):
    """Replay stored qpos directly or reconstruct a TCP-only trace from its controls."""
    prefer_x11()
    require_display()
    import mujoco
    from mujoco import viewer
    import numpy as np

    trace_path, xml_path, meta = _trace(Path(folder), name,
                                        allow_legacy_fallback=allow_legacy_fallback)
    with np.load(trace_path) as f:
        control = np.asarray(f["ctrl"], dtype=float)
        qpos = np.asarray(f["qpos"], dtype=float) if "qpos" in f.files else None
        physics_dt = float(f["physics_dt"]) if "physics_dt" in f.files else float(f["dt"])
        control_dt = float(f["control_dt"]) if "control_dt" in f.files else (
            float(f["dt"]) * int(f["stride"]) if "stride" in f.files else None)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    if control_dt is None:
        control_dt = model.opt.timestep * 100
    stride = int(round(control_dt / model.opt.timestep))
    if not stride or not np.isclose(stride * model.opt.timestep, control_dt, atol=1e-10):
        raise ValueError("Sweep-Controlperiode ist kein ganzzahliges Vielfaches der Physikperiode.")
    model.geom_rgba[model.body("target").geomadr[0], 3] = 0
    data = mujoco.MjData(model)
    if not np.isclose(physics_dt, model.opt.timestep, atol=1e-12):
        raise ValueError("Sweep-Physikperiode unterscheidet sich vom Replay-Modell.")
    if qpos is not None:
        steps = min(len(qpos), len(control) + 1) - 1
    else:
        steps = len(control)
    if steps < 1:
        raise ValueError("Sweep-Spur enthält keine abspielbaren Kontrollen.")
    with viewer.launch_passive(model, data) as screen:
        with screen.lock():
            screen.cam.lookat[:] = (0, 0, .35 * float(meta["radius_m"]))
            screen.cam.distance = 2.2 * float(meta["radius_m"])
            screen.cam.azimuth = 90
            screen.cam.elevation = -12
        start = time.monotonic()
        last_replayed = -1
        while screen.is_running():
            i = min(int((time.monotonic() - start) * speed / control_dt), steps)
            with screen.lock():
                if qpos is not None:
                    data.qpos[:] = qpos[i]
                    data.ctrl[:] = control[max(0, min(i - 1, len(control) - 1))]
                    data.time = i * control_dt
                    mujoco.mj_forward(model, data)
                else:
                    for tick in range(last_replayed + 1, i):
                        data.ctrl[:] = control[tick]
                        for _ in range(stride):
                            mujoco.mj_step(model, data)
                    last_replayed = i - 1
                values = "   ".join(f"M{j+1} {x*1000:.2f}" for j, x in enumerate(data.ctrl))
            screen.set_texts((None, None, f"{name}   {i*control_dt:.2f} s   {speed:g}x",
                              f"{values}   mNm"))
            screen.sync()
            if i == steps:
                break
            time.sleep(.005)


def _show_map(folder=None):
    from robots.conti import workspace_pipeline

    if folder is None:
        workspace_path = workspace_pipeline.last_map()
        path = workspace_path.with_name("map.html")
    else:
        target = Path(folder)
        path = target if target.suffix.lower() == ".html" else target / "map.html"
    if not path.is_file():
        raise ValueError(f"Keine Workspace-Karte gefunden: {path}")
    print(f"[Workspace] Karte · {path.resolve()}", flush=True)
    webbrowser.open(path.resolve().as_uri())
    return path


def _default_config():
    from robots.conti.arm import arm_config
    from robots.conti.config_baseline import get_config

    temp = tempfile.TemporaryDirectory()
    config = arm_config(get_config(), Path(temp.name) / "robot.xml")
    return temp, config


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", nargs="?", help="Legacy-Spurname; mit speed weiter wie bisher abspielen")
    p.add_argument("speed", nargs="?", help="Legacy-Abspieltempo wie 05")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--force", action="store_true", help="Rohsweep trotz passendem Cache neu aufnehmen")
    actions.add_argument("--view", action="store_true", help="Native MuJoCo-Spur abspielen")
    actions.add_argument("--map", action="store_true", help="Zuletzt gespeicherte interaktive Karte öffnen")
    actions.add_argument("--workspace", type=Path, help="Genau dieses Workspace-Artefakt laden")
    actions.add_argument("--reuse", nargs="?", const="last", help="Letzten Workspace oder expliziten Pfad übernehmen")
    p.add_argument("--folder", type=Path, help="Workspace-/Spurordner für Karte oder Replay")
    p.add_argument("--trace", help="Spurname für --view; Standard slow_shared")
    p.add_argument("--speed", dest="view_speed", help="Abspieltempo für --view, zum Beispiel 05")
    p.add_argument("--edge-mm", type=float, help="Rasterkante; Rohmessungen bleiben bei Regrid erhalten")
    p.add_argument("--workers", type=int, default=1, help="Worker für Raw-Sweep und fehlende Startposen (Standard 1)")
    args = p.parse_args()
    from robots.conti.shortcuts import parse_speed

    try:
        if args.map:
            return _show_map(args.folder)
        if args.view or args.name is not None:
            name = args.trace or args.name or "slow_shared"
            folder = recording(args.folder, trace_name=name)
            speed_text = args.view_speed or args.speed or "05"
            return play(folder, name, parse_speed(speed_text),
                        allow_legacy_fallback=args.folder is None)
        temp, config = _default_config()
        try:
            from robots.conti.workspace_pipeline import resolve

            work = resolve(config, exact=args.workspace, reuse=args.reuse,
                           resweep=args.force, edge_mm=args.edge_mm, workers=args.workers)
            print(f"[Workspace] {len(work['occupancy']['measured_cells'])} direct · "
                  f"{len(work.get('occupancy', {}).get('rotated_cells', []))} rotated · "
                  f"{len(work.get('occupancy', {}).get('hull_cells', []))} hull · "
                  f"{len(work.get('occupancy', {}).get('workspace_cells', work['occupancy']['measured_cells']))} final · "
                  f"{work['grid']['edge_m']*1000:g} mm", flush=True)
            print(f"[Workspace] Artifact {work['workspace_id']}", flush=True)
        finally:
            temp.cleanup()
    except (ValueError, OSError, FloatingPointError, argparse.ArgumentTypeError) as error:
        p.error(str(error))


if __name__ == "__main__":
    cli()
