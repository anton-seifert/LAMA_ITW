"""Continuum entry point: python -m robots.conti.run or direct script execution.

Train, save, then evaluate on the fixed continuum test set.
"""

import sys
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory


if __package__ in (None, ""):
    # Direct execution puts robots/conti, rather than the repository root, on sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from robots.conti.settings import get_config
from robots.conti.train import train
from robots.conti.testing import test
from robots.conti.test_set import load_cases


def main(config=None, *, evaluate=True, cases_path=None):
    """Run the continuum pipeline with supplied settings or fresh defaults."""
    config = get_config() if config is None else config
    if evaluate:
        suite = load_cases(cases_path, config=config)
        if not 1 <= config.get("test_cases", 500) <= len(suite["cases"]):
            raise ValueError("test_cases must be between 1 and the size of the fixed suite.")
        def final_evaluation(model_path):
            return test(config, trained_model_path=model_path, cases_path=cases_path,
                        limit=config.get("test_cases", 500))
        return train(config=config, final_evaluation=final_evaluation)
    return train(config=config)


def smoke(config=None):
    """Run two short PPO rollouts on the baseline, without the held-out suite."""
    from robots.conti.config_baseline import get_config as baseline
    from robots.conti.runtime import episode, load_checkpoint_config, open_policy

    config = baseline() if config is None else config
    config.update(timestamp=config["timestamp"] + "-smoke", n_train_envs=2,
                  max_steps=8, timesteps_per_env=12, n_check_envs=2,
                  n_eval_episodes=3, eval_freq=6)
    config["model_kwargs_PPO"].update(n_steps=6, batch_size=6, n_epochs=1)
    path = main(config, evaluate=False)
    with open_policy(path, load_checkpoint_config(path)) as (policy, env):
        steps = sum(1 for _ in episode(policy, env))
    print(f"Smoke check passed. Reloaded {path} and ran {steps} control steps.")


def cli():
    parser = argparse.ArgumentParser(description="Train continuum, then evaluate on 500 fixed cases.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--skip-test", action="store_true", help="Train without running the held-out evaluation.")
    mode.add_argument("--cases", type=Path, help="Separate matching benchmark for another robot model.")
    mode.add_argument("--smoke", action="store_true",
                      help="Check PPO with 24 transitions, no W&B or benchmark.")
    parser.add_argument("--arm", action="store_true", help="Five-module upright trial, separate measured goals.")
    parser.add_argument("--imu-boundary", type=int, choices=range(1, 5),
                        help="Use a second IMU after this module with --arm.")
    mode.add_argument("--pilot", action="store_true", help="Short local --arm PPO run with validation.")
    from robots.conti.randomization import DEFAULT, load_spec
    parser.add_argument("--randomize", nargs="?", const=DEFAULT, type=Path, metavar="JSON",
                        help="Randomize training dynamics and observations only (default: v1).")
    args = parser.parse_args()
    if not args.arm and (args.imu_boundary is not None or args.pilot):
        parser.error("--imu-boundary and --pilot require --arm")
    if args.smoke or args.pilot:
        os.environ["WANDB_MODE"] = "disabled"
    from robots.conti.config_baseline import get_config as baseline
    base = baseline() if args.smoke or args.pilot else get_config()
    if args.randomize:
        try:
            base["randomization"] = load_spec(args.randomize)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        base["timestamp"] += "-dr"
    if args.arm:
        from robots.conti.arm import add_targets, arm_config, pilot_config
        with TemporaryDirectory() as tmp:
            config = arm_config(base, Path(tmp) / "arm.xml", imu_boundary=args.imu_boundary)
            print("Upright trial, 0.010 Nm per motor. Measuring separate training and validation goals.",
                  flush=True)
            add_targets(config)
            if args.smoke:
                return smoke(config)
            if args.pilot:
                pilot_config(config)
            if args.cases is None:
                print("Skipping the nominal six-module benchmark for this arm.", flush=True)
            main(config, evaluate=args.cases is not None, cases_path=args.cases)
            return
    if args.smoke:
        return smoke(base)
    main(base, evaluate=not args.skip_test, cases_path=args.cases)


if __name__ == "__main__":
    cli()
