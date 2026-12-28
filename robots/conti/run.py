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
def main(config=None, *, evaluate=True, cases_path=None):
    """Run the continuum pipeline with supplied settings or fresh defaults."""
    from robots.conti.train import train

    config = get_config() if config is None else config
    if evaluate:
        from robots.conti.testing import test
        from robots.conti.test_set import load_cases

        size = len(load_cases(cases_path, config)["cases"])
        if not 1 <= config.get("test_cases", 500) <= size:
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
    parser.add_argument("--arm", nargs="?", const=True, type=Path, metavar="PARAMETERS.json",
                        help="Use the upright trial or supply parameter overrides for a four-tendon arm.")
    parser.add_argument("--imu-boundary", type=int,
                        help="Use a second IMU after this module with --arm.")
    mode.add_argument("--pilot", action="store_true", help="Short local --arm PPO run with validation.")
    maps = parser.add_mutually_exclusive_group()
    maps.add_argument("--workspace", type=Path, help="Require a specific matching workspace.")
    maps.add_argument("--resweep", action="store_true", help="Repeat the measurement even for a known arm.")
    maps.add_argument("--reuse", nargs="?", const="last", metavar="WORKSPACE.json",
                      help="Reuse the last measured workspace or explicitly transfer a specified map.")
    parser.add_argument("--prepare-only", action="store_true", help="Resolve the workspace and exit before training.")
    parser.add_argument("--edge-mm", type=float, help="Voxel size in mm (default 10).")
    parser.add_argument("--goal-mm", type=float, help="Override the goal radius in mm (arm default 50).")
    parser.add_argument("--sweep-workers", type=int, help="Concurrent sweep workers (default 1).")
    args = parser.parse_args()
    grid_args = args.edge_mm is not None
    workspace_mode = (args.prepare_only or args.workspace is not None or args.reuse is not None
                      or args.resweep or args.edge_mm is not None)
    if args.arm is None and (args.imu_boundary is not None or args.pilot or args.workspace or args.reuse
                         or args.goal_mm is not None
                         or args.resweep or args.prepare_only or grid_args or args.sweep_workers is not None):
        parser.error("Workspace and parametric arm options require --arm.")
    if grid_args and (args.workspace or args.reuse):
        parser.error("Cannot change voxel settings while loading an explicit map.")
    if args.prepare_only and (args.pilot or args.smoke or args.cases):
        parser.error("--prepare-only does not run training or test cases.")
    if args.smoke or args.pilot:
        os.environ["WANDB_MODE"] = "disabled"
    if args.arm:
        from robots.conti.arm import add_targets, arm_config, pilot_config
        from robots.conti.workspace_pipeline import resolve
        from robots.conti.config_baseline import get_config as baseline

        with TemporaryDirectory() as tmp:
            base = baseline() if args.smoke or args.pilot or args.prepare_only else get_config()
            try:
                config = arm_config(base, Path(tmp) / "arm.xml", imu_boundary=args.imu_boundary,
                                    parameters=(Path(__file__).with_name("arm_reference.json")
                                                if args.arm is True and not workspace_mode else
                                                None if args.arm is True else args.arm),
                                    goal_mm=args.goal_mm)
                if not workspace_mode:
                    if args.sweep_workers is not None:
                        parser.error("--sweep-workers requires a workspace preparation or workspace-backed Validation run.")
                    print("Arm trial uses separately measured training and validation goals.", flush=True)
                    add_targets(config)
                    if args.smoke:
                        return smoke(config)
                    if args.pilot:
                        pilot_config(config)
                    if args.cases is None:
                        print("Skipping the nominal six-module benchmark for this arm.", flush=True)
                    return main(config, evaluate=args.cases is not None, cases_path=args.cases)
                if not args.prepare_only:
                    parser.error("Voxel-based workspace training belongs to the Validation branch.")
                if args.pilot or args.smoke:
                    parser.error("--prepare-only does not run PPO.")
                work = resolve(config, exact=args.workspace, resweep=args.resweep, reuse=args.reuse,
                               edge_mm=args.edge_mm,
                               workers=1 if args.sweep_workers is None else args.sweep_workers)
            except (ValueError, OSError, FloatingPointError) as error:
                parser.error(str(error))
            print(f"[Workspace] {len(work['occupancy']['measured_cells'])} measured cells · "
                  f"{len(work.get('occupancy', {}).get('workspace_cells', work['occupancy']['measured_cells']))} final cells · "
                  f"{work['grid']['edge_m']*1000:g} mm grid · "
                  f"{1000 * config['goal_distance']:g} mm goal · "
                  f"{config['max_control_torque_nm']:g} N·m per motor", flush=True)
            print(f"[Workspace] artifact {work['workspace_id']} · no splits or training targets", flush=True)
            return
    if args.smoke:
        return smoke()
    main(evaluate=not args.skip_test, cases_path=args.cases)


if __name__ == "__main__":
    cli()
