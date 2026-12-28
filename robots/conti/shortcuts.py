"""Conti commands installed into the project virtual environment."""

import argparse
import json
import math
import os
from pathlib import Path
from pickle import UnpicklingError
import re
import sys
import tempfile
import webbrowser

from shared.models import CONTI_ROOT, model_paths
from shared.paths import project_path
from shared.viewer import prefer_x11


def parse_speed(value):
    """05 and 025 are short for 0.5 and 0.25, ordinary decimals also work."""
    value = value.replace(",", ".")
    if re.fullmatch(r"0[0-9]+", value):
        value = "0." + value[1:]
    try:
        speed = float(value)
    except ValueError:
        speed = 0
    if not math.isfinite(speed) or speed <= 0:
        raise argparse.ArgumentTypeError("Use a positive speed, e.g. 05, 0.25 or 1.")
    return speed


def select_run(timestamp=None):
    """Pin only an intact checkpoint. Use the run timestamp, not report mtimes."""
    from robots.conti.runtime import load_checkpoint_config
    from robots.conti.settings import get_config

    config = get_config()
    if timestamp is not None:
        model, _ = model_paths(config, timestamp=timestamp)
        load_checkpoint_config(model)
        return model

    root = project_path(config.get("output_root", CONTI_ROOT))
    for folder in sorted(root.glob("*"), reverse=True):
        if not re.fullmatch(r"[0-9]{8}-[0-9]{6}(?:-.+)?", folder.name):
            continue
        model = folder / "checkpoint/best_model.zip"
        try:
            load_checkpoint_config(model)
        except (FileNotFoundError, ValueError, EOFError, UnpicklingError) as error:
            print(f"Skipping {folder.name}: {error}", file=sys.stderr)
            continue
        return model
    raise ValueError(f"No complete run in {root}. Use train or rr TIMESTAMP.")


def selected_run():
    """Follow the current session's rr selection, falling back to the latest run."""
    run_file = session_folder() / "run"
    return Path(run_file.read_text()) if run_file.exists() else select_run()


def run_cases(command, model, speed=None, case_id=None):
    from robots.conti.testing import test, select_cases

    print(f"Run: {model}", flush=True)
    if command == "score":
        return test(trained_model_path=model)
    if command == "tests":
        return test(trained_model_path=model, viewer_speed=speed)

    from robots.conti.diagnostics import generate_diagnostics
    from robots.conti.runtime import load_checkpoint_config

    config = load_checkpoint_config(model)
    if config.get("legacy_checkpoint"):
        raise ValueError("The 20 diagnostics require a current Conti checkpoint. Use tests for legacy runs.")
    suite = generate_diagnostics(config)
    if command == "dia":
        from robots.conti.replay import replay
        case = select_cases(suite, case_id=case_id)[0]
        report = replay(model, case=case, mode="timeline", speed=speed)
        if not headless():
            webbrowser.open_new_tab((report / "timeline.html").resolve().as_uri())
        return report

    # Go through the same physics validation and report writer as any saved suite.
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "diagnostics.json"
        path.write_text(json.dumps(suite, allow_nan=False))
        return test(trained_model_path=model, cases_path=path, viewer_speed=speed)


HELP = {
    "rr": "Select the latest complete run or a particular timestamp.",
    "speed": "Show or set the playback speed in this terminal. 05 = 0.5x, 025 = 0.25x.",
    "score": "Evaluate all 500 benchmark cases without a viewer.",
    "tests": "Watch all 500 benchmark cases in one MuJoCo viewer.",
    "diagnostics": "Watch the 20 diagnostic cases in one MuJoCo viewer.",
    "dia": "Open the interactive timeline for one diagnostic case.",
}


def session_folder():
    # Separate terminal sessions without requiring aliases or changing the activation script.
    session = os.getsid(0) if hasattr(os, "getsid") else os.getppid()
    # A Linux session ID may be reused after the shell exits or the machine restarts.
    process = Path(f"/proc/{session}")
    key = f"{session}-{process.stat().st_ctime_ns}" if process.is_dir() else str(session)
    return project_path(CONTI_ROOT) / ".shortcuts" / key


def headless():
    return sys.platform == "linux" and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))


def cli():
    command = Path(sys.argv[0]).stem.lower()
    parser = argparse.ArgumentParser(description=HELP[command])
    if command == "rr":
        parser.add_argument("timestamp", nargs="?")
    if command == "dia":
        parser.add_argument("case_id", type=int, choices=range(1, 21), metavar="1..20")
    if command in ("speed", "tests", "diagnostics", "dia"):
        parser.add_argument("speed", type=parse_speed, nargs="?", help="e.g. 05, 0.25 or 1")
    args = parser.parse_args()
    state = session_folder()
    speed_file, run_file = state / "speed", state / "run"
    speed = getattr(args, "speed", None)
    if command == "speed" and speed is not None:
        state.mkdir(parents=True, exist_ok=True)
        speed_file.write_text(str(speed))
    if command in ("speed", "tests", "diagnostics", "dia") and speed is None:
        speed = float(speed_file.read_text()) if speed_file.exists() else 1.
    if command == "speed":
        print(f"Speed: {speed:g}×")
        return

    prefer_x11()  # Must precede all imports that load MuJoCo.
    if command == "dia" and headless():
        os.environ.setdefault("MUJOCO_GL", "egl")
    if command in ("tests", "diagnostics") and headless():
        parser.error("No graphical display. Use score for a report or dia 12 for an HTML timeline.")
    from robots.conti.env import ResetError
    try:
        if command == "rr":
            model = select_run(args.timestamp)
            state.mkdir(parents=True, exist_ok=True)
            run_file.write_text(str(model))
            print(f"Run: {model}")
            return
        run_cases(command, selected_run(), speed, getattr(args, "case_id", None))
    except (ValueError, FileNotFoundError, ResetError, EOFError, UnpicklingError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
