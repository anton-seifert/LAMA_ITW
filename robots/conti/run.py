"""Continuum entry point: python -m robots.conti.run or direct script execution."""

import sys
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from robots.conti.settings import get_config


def main(config=None, *, evaluate=True, cases_path=None, workspace=None, split=None):
    """Train the selected policy, optionally on an exact workspace split artifact."""
    from robots.conti.train import train

    config = get_config() if config is None else config
    if evaluate:
        from robots.conti.testing import test
        from robots.conti.test_set import load_cases

        size = 500 if workspace is not None and cases_path is None else len(load_cases(cases_path, config)["cases"])
        if not 1 <= config.get("test_cases", 500) <= size:
            raise ValueError("test_cases must be between 1 and the size of the fixed suite.")

        def final_evaluation(model_path):
            return test(config, trained_model_path=model_path, cases_path=cases_path,
                        limit=config.get("test_cases", 500))

        return train(config=config, final_evaluation=final_evaluation, workspace=workspace, split=split)
    return train(config=config, workspace=workspace, split=split)


def smoke(config=None, workspace=None, split=None):
    """Run two short PPO rollouts on the baseline, without the held-out suite."""
    from robots.conti.config_baseline import get_config as baseline
    from robots.conti.runtime import episode, load_checkpoint_config, open_policy

    config = baseline() if config is None else config
    config.update(timestamp=config["timestamp"] + "-smoke", n_train_envs=2,
                  max_steps=8, timesteps_per_env=12, n_check_envs=2,
                  n_eval_episodes=3, eval_freq=6)
    config["model_kwargs_PPO"].update(n_steps=6, batch_size=6, n_epochs=1)
    if workspace is not None:
        config.update(n_check_envs=1, n_eval_episodes=2, extended_cases=2, eval_freq=4)
    path = main(config, evaluate=False, workspace=workspace, split=split)
    with open_policy(path, load_checkpoint_config(path)) as (policy, env):
        steps = sum(1 for _ in episode(policy, env))
    print(f"Smoke check passed. Reloaded {path} and ran {steps} control steps.")


def cli():
    parser = argparse.ArgumentParser(description="Train continuum, then evaluate on 500 fixed cases.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--skip-test", action="store_true", help="Train without running the held-out evaluation.")
    mode.add_argument("--cases", type=Path, help="Separate matching benchmark for another robot model.")
    mode.add_argument("--smoke", action="store_true", help="Check PPO with 24 transitions, no W&B or benchmark.")
    parser.add_argument("--arm", nargs="?", const=True, type=Path, metavar="PARAMETERS.json",
                        help="Use the upright trial or supply parameter overrides for a four-tendon arm.")
    parser.add_argument("--imu-boundary", type=int, help="Use a second IMU after this module with --arm.")
    mode.add_argument("--pilot", action="store_true", help="Short local --arm PPO run with validation.")
    maps = parser.add_mutually_exclusive_group()
    maps.add_argument("--workspace", type=Path, help="Require a specific matching workspace artifact.")
    maps.add_argument("--resweep", action="store_true", help="Repeat the measurement even for a known arm.")
    maps.add_argument("--reuse", nargs="?", const="last", metavar="WORKSPACE.json",
                      help="Reuse the last measured workspace or explicitly transfer a specified map.")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Resolve and save only a measured workspace; do not generate splits or train.")
    parser.add_argument("--edge-mm", type=float, help="Workspace voxel size in mm (default 10).")
    parser.add_argument("--goal-mm", type=float, help="Override the goal radius in mm (arm default 50).")
    parser.add_argument("--holdout", type=float, help="Combined validation and test share (default 0.25).")
    parser.add_argument("--region-size", type=int, help="Use a fixed connected field size instead of a proportional split.")
    parser.add_argument("--workspace-seed", type=int, help="Deterministic split seed (default 613).")
    parser.add_argument("--sweep-workers", type=int, help="Concurrent sweep workers (default 1).")
    args = parser.parse_args()
    split_args = args.holdout is not None or args.region_size is not None
    grid_args = args.edge_mm is not None
    split_options_explicit = split_args or args.workspace_seed is not None
    workspace_seed = 613 if args.workspace_seed is None else args.workspace_seed
    if args.arm is None and (args.imu_boundary is not None or args.pilot or args.workspace or args.reuse
                             or args.goal_mm is not None or args.resweep or args.prepare_only
                             or grid_args or args.sweep_workers is not None or args.workspace_seed is not None):
        parser.error("Workspace and parametric arm options require --arm.")
    if grid_args and (args.workspace or args.reuse):
        parser.error("Cannot change voxel settings while loading an explicit map.")
    if args.prepare_only and (args.pilot or args.smoke or args.cases or split_options_explicit):
        parser.error("--prepare-only measures a workspace only; it does not generate Validation splits or run training.")
    if args.smoke or args.pilot:
        os.environ["WANDB_MODE"] = "disabled"
    if args.arm:
        from robots.conti.arm import arm_config, pilot_config
        from robots.conti.workspace_pipeline import resolve as resolve_workspace
        from robots.conti.config_baseline import get_config as baseline

        with TemporaryDirectory() as tmp:
            base = baseline() if args.smoke or args.pilot or args.prepare_only else get_config()
            try:
                config = arm_config(base, Path(tmp) / "arm.xml", imu_boundary=args.imu_boundary,
                                    parameters=None if args.arm is True else args.arm, goal_mm=args.goal_mm)
                if args.prepare_only:
                    work = resolve_workspace(config, exact=args.workspace, resweep=args.resweep,
                                             reuse=args.reuse, edge_mm=args.edge_mm,
                                             workers=1 if args.sweep_workers is None else args.sweep_workers)
                    split = None
                else:
                    from robots.conti.workspace_validation import resolve as resolve_validation

                    work, split = resolve_validation(
                        config, exact=args.workspace, resweep=args.resweep, reuse=args.reuse,
                        edge_mm=args.edge_mm, holdout_share=.25 if args.holdout is None else args.holdout,
                        seed=workspace_seed, region_size=args.region_size,
                        split_options_explicit=split_options_explicit,
                        holdout_explicit=args.holdout is not None,
                        seed_explicit=args.workspace_seed is not None,
                        workers=1 if args.sweep_workers is None else args.sweep_workers,
                    )
            except (ValueError, OSError, FloatingPointError) as error:
                parser.error(str(error))
            measured = len(work["occupancy"]["measured_cells"])
            final = len(work.get("occupancy", {}).get("workspace_cells",
                                                      work["occupancy"]["measured_cells"]))
            print(f"[Workspace] {measured} measured cells · {final} final cells · "
                  f"{work['grid']['edge_m']*1000:g} mm grid · "
                  f"{1000 * config['goal_distance']:g} mm goal · "
                  f"{config['max_control_torque_nm']:g} N·m per motor", flush=True)
            if args.prepare_only:
                print(f"[Workspace] artifact {work['workspace_id']} · no splits or training targets", flush=True)
                return
            counts = split["counts"]
            print(f"[Validation] split {split['split_id']} · " + " · ".join(
                f"{key} {counts[key]}" for key in ("train", "fixed", "random", "extended", "test")), flush=True)
            if args.smoke:
                return smoke(config, work, split)
            if args.pilot:
                pilot_config(config)
                config.update(extended_cases=6)
            print(f"[Training] Eval every {config['eval_freq']} vector steps · "
                  f"{config['n_eval_episodes']//2} fixed + {config['n_eval_episodes']//2} rotating · "
                  f"top 3 × {config.get('extended_cases', 100)}", flush=True)
            main(config, evaluate=not (args.skip_test or args.pilot), cases_path=args.cases,
                 workspace=work, split=split)
            return
    if args.smoke:
        return smoke()
    main(evaluate=not args.skip_test, cases_path=args.cases)


if __name__ == "__main__":
    cli()
