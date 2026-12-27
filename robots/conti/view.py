"""Inspect the effective Conti model with interactive MuJoCo controls and no policy."""

import argparse
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory

from shared.viewer import prefer_x11, require_display


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--arm", action="store_true", help="Five-module trial from train --arm.")
    source.add_argument("--run", action="store_true", help="Saved model from rr or the latest complete run.")
    args = parser.parse_args()
    prefer_x11()  # Must precede imports of MuJoCo, including the environment.
    try:
        require_display()
        from mujoco import viewer
        from robots.conti.env import RobotWorldEnv

        with TemporaryDirectory() as temp:
            if args.run:
                from robots.conti.runtime import load_checkpoint_config
                from robots.conti.shortcuts import selected_run

                config = load_checkpoint_config(selected_run())
            elif args.arm:
                from robots.conti.arm import arm_config
                from robots.conti.config_baseline import get_config

                config = arm_config(get_config(), Path(temp) / "arm.xml")
            else:
                from robots.conti.settings import get_config

                config = get_config()
            # Apply the same transmission overrides and operating-limit checks as training.
            # Leave the initial pose and all control channels under the viewer's control.
            with RobotWorldEnv(config) as robot:
                print(f"{robot.model_path} · 0–{robot.model.actuator_ctrlrange[0, 1]:g} N·m", flush=True)
                viewer.launch(robot.model, robot.data)
    except (ValueError, FileNotFoundError, EOFError, UnpicklingError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    cli()
