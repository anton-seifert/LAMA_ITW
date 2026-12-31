"""Inspect a Conti model with interactive MuJoCo controls and no policy."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
import time
import xml.etree.ElementTree as ET

from shared.paths import project_path
from shared.viewer import prefer_x11, require_display


FOUR_LOCAL_AXIAL = "four-local-axial"


@dataclass(frozen=True)
class Choice:
    label: str
    source: str
    path: Path | None = None


def _describe(xml, *, generated_only=False):
    """Read display metadata only. Never unpickle runs while listing models."""
    root = ET.parse(xml).getroot()
    name = root.get("model", xml.stem)
    params = root.find("./custom/text[@name='parameters_json']")
    if generated_only and params is None:
        return None
    if params is not None:
        values = json.loads(params.get("data", "{}"))
        if not isinstance(values, dict):
            raise ValueError(f"Invalid parameter metadata in {xml}")
        elements = values.get("elements_per_segment", [])
        if isinstance(elements, list) and elements and all(isinstance(n, int) for n in elements):
            count = str(elements[0]) if len(set(elements)) == 1 else "/".join(map(str, elements))
            name = f"{len(elements)} Module · {count} Elemente je Modul"
    else:
        balls = len(root.findall(".//joint[@type='ball']"))
        if balls:
            name += f" · {balls} Kugelgelenke"
    option = root.find("option")
    if option is not None and "timestep" in option.attrib:
        name += f" · {float(option.attrib['timestep']) * 1e6:g} µs"
    return name


def _choices(config):
    from robots.conti.arm import PROFILE, TORQUE_NM, trial_parameters

    params = trial_parameters()
    yield Choice(f"train --arm · {PROFILE} · {len(params.lengths_m)} Module · "
                 f"{params.elements_per_segment[0]} Elemente je Modul · {params.timestep_s * 1e6:g} µs · "
                 f"{TORQUE_NM:g} N·m", "arm")
    local = project_path(config["robot_model_path"])
    try:
        detail = _describe(local)
    except (OSError, ValueError, ET.ParseError):
        detail = "XML nicht lesbar"
    yield Choice(f"config.py · {local.name} · {detail}", "local")
    root = project_path(config.get("output_root", "logs/conti"))
    for xml in sorted(root.glob("*/checkpoint/robot.xml"), reverse=True):
        model = xml.with_name("best_model.zip")
        if not all(xml.with_name(f).is_file() for f in ("best_model.zip", "config.pkl", "vec_normalize.pkl")):
            continue
        try:
            yield Choice(f"Run {xml.parents[1].name} · {_describe(xml)}", "run", model)
        except (OSError, ValueError, ET.ParseError):
            continue
    for xml in sorted(project_path("assets").glob("*.xml")):
        try:
            # Generated variants carry the parameters in their XML, regardless of filename.
            detail = _describe(xml, generated_only=True)
            if detail:
                yield Choice(f"XML · {xml.name} · {detail}", "xml", xml)
        except (OSError, ValueError, ET.ParseError):
            continue

    yield Choice(FOUR_LOCAL_AXIAL, FOUR_LOCAL_AXIAL)


def model_cli():
    parser = argparse.ArgumentParser(description="Conti-Modell für den MuJoCo-Viewer auswählen.")
    parser.add_argument("choice", nargs="?", help=f"Nummer, arm, run, local, {FOUR_LOCAL_AXIAL}, XML oder Arm-Parameter als JSON")
    parser.add_argument("-l", "--list", action="store_true", help="Nur die Modelle auflisten.")
    args = parser.parse_args()
    prefer_x11()
    try:
        direct = {"1": "arm", "2": "local", "run": "run", "arm": "arm", "local": "local"}
        direct[FOUR_LOCAL_AXIAL] = FOUR_LOCAL_AXIAL
        if args.choice in direct and not args.list:
            source = direct[args.choice]
            return _launch(Choice(source, source))
        if args.choice and args.choice.lower().endswith(".xml") and not args.list:
            path = Path(args.choice).expanduser().resolve(strict=True)
            return _launch(Choice(f"XML · {path.name} · {_describe(path)}", "xml", path))
        if args.choice and args.choice.lower().endswith(".json") and not args.list:
            path = Path(args.choice).expanduser().resolve(strict=True)
            return _launch(Choice(f"Arm · {path}", "arm", path))

        from robots.conti.settings import get_config

        config = get_config()
        choices = list(_choices(config))
        if args.list or args.choice is None:
            for i, choice in enumerate(choices, 1):
                print(f"{i:2}  {choice.label}")
            if args.list:
                return
        selection = args.choice
        if selection is None:
            try:
                selection = input("Modell [Nummer, Enter zum Abbrechen] › ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if not selection:
                return
        if not selection.isdecimal() or not 1 <= int(selection) <= len(choices):
            parser.error(f"Nummer von 1 bis {len(choices)} wählen oder model -l verwenden.")
        _launch(choices[int(selection) - 1], config)
    except (ValueError, OSError, EOFError, UnpicklingError, ET.ParseError) as error:
        parser.error(str(error))


def _show_four_local_axial(viewer):
    from robots.conti.experimental_profile import make_four_local_axial_model, step_four_local_axial

    model, data, profile = make_four_local_axial_model()
    sync_period = 0.01
    nstep = round(sync_period / model.opt.timestep)
    print(f"{FOUR_LOCAL_AXIAL} · ctrl [0…{profile.operating_limit_nm:g}] N·m", flush=True)
    with viewer.launch_passive(model, data, show_right_ui=True) as screen:
        with screen.lock():
            screen.cam.lookat[:] = (0, 0, 0.18)
            screen.cam.distance = 0.85
        screen.sync()
        while screen.is_running():
            started_at = time.monotonic()
            with screen.lock():
                step_four_local_axial(model, data, profile, nstep=nstep)
            screen.sync()
            remaining = sync_period - (time.monotonic() - started_at)
            if remaining > 0:
                time.sleep(remaining)


def _launch(choice, local_config=None):
    require_display()
    import mujoco
    from mujoco import viewer

    if choice.source == FOUR_LOCAL_AXIAL:
        return _show_four_local_axial(viewer)

    def show(model, data, path):
        limits = ", ".join(f"{lo:g}…{hi:g}" for lo, hi in sorted(set(map(tuple, model.actuator_ctrlrange))))
        detail = f" · {_describe(project_path(path))}" if choice.label == choice.source else ""
        unit = "" if choice.source == "xml" else " N·m"
        print(f"{choice.label}{detail} · ctrl [{limits}]{unit}\n{path}", flush=True)
        viewer.launch(model, data)

    if choice.source == "xml":
        # Standalone MJCFs must keep their own transmission and control ranges.
        model = mujoco.MjModel.from_xml_path(str(choice.path))
        return show(model, mujoco.MjData(model), choice.path)

    from robots.conti.env import RobotWorldEnv

    with TemporaryDirectory() as temp:
        if choice.source == "run":
            from robots.conti.runtime import load_checkpoint_config
            from robots.conti.shortcuts import selected_run

            config = load_checkpoint_config(choice.path or selected_run())
        elif choice.source == "arm":
            from robots.conti.arm import arm_config
            from robots.conti.config_baseline import get_config

            config = arm_config(get_config(), Path(temp) / "arm.xml", parameters=choice.path)
        else:
            from robots.conti.settings import get_config

            config = local_config or get_config()
        # Apply the same transmission overrides and operating-limit checks as training.
        with RobotWorldEnv(config) as robot:
            show(robot.model, robot.data, robot.model_path)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--arm", action="store_true", help="Five-module trial from train --arm.")
    source.add_argument("--run", action="store_true", help="Saved model from rr or the latest complete run.")
    args = parser.parse_args()
    prefer_x11()  # Must precede imports of MuJoCo, including the environment.
    mode = "run" if args.run else "arm" if args.arm else "local"
    try:
        _launch(Choice(mode, mode))
    except (ValueError, OSError, EOFError, UnpicklingError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    cli()
