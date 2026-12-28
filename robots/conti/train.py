"""Train a continuum policy and save its best checkpoint plus normalization.

Set WANDB_MODE to
'disabled' or 'offline' before launch when cloud tracking is not wanted.
"""

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import cloudpickle

from stable_baselines3.common.callbacks import StopTrainingOnNoModelImprovement
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import wandb
from wandb.integration.sb3 import WandbCallback

from robots.conti.settings import get_config
from robots.conti.env import RobotWorldEnv
from shared.utils import AutoSaveVecNormalize
from shared.models import model_paths, output_path
from robots.conti.runtime import ALGO_MAP, make_envs, record_checkpoint, snapshot_xml
from robots.conti.tracking import ValidationCallback, log_test_summary, publish_robot, wandb_config


N_ENV_MAP = {"An": 26, "Ar": 30, "IT": 11}
TRAIN_METRICS = ("distance", "energy", "reached_target", "truncated_distance")
EVAL_METRICS = (*TRAIN_METRICS, "stayed_in_target", "floor_crash")


class SaveCheckpointStats(AutoSaveVecNormalize):
    """EvalCallback has just saved the policy that belongs to these statistics."""

    def _on_step(self):
        super()._on_step()
        record_checkpoint(Path(self.save_path))
        return True


def _make_envs(config, count, *, training):
    """Build monitored vector environments with the appropriate normalization."""
    phase = "train" if training else "check"
    metrics = TRAIN_METRICS if training else EVAL_METRICS
    if config.get("arm_profile"):
        metrics += ("peak_compression_mm", "peak_bend_deg", "min_tcp_height_m")
        if training:
            metrics += ("is_success", "floor_crash")
    return make_envs(
        config, count, training=training,
        seed=config.get("seed", 42) if training else 1111,
        vector_class=SubprocVecEnv if training else DummyVecEnv,
        monitor_dir=str(output_path(config, "monitor_logs") / phase),
        metrics=metrics,
    )


def _evaluation_callback(eval_env, config, checkpoint_dir, run):
    """Stop after stalled evaluations; save normalization with each best policy."""
    return ValidationCallback(
        eval_env, run=run, monitor_run=checkpoint_dir.parent,
        fixed_seed=1111 if config.get("arm_profile") else None,
        best_model_save_path=str(checkpoint_dir),
        log_path=str(output_path(config, "validation")),
        eval_freq=config.get("eval_freq", 5555),
        n_eval_episodes=config.get("n_eval_episodes", 20),
        deterministic=True,
        render=False,
        callback_after_eval=StopTrainingOnNoModelImprovement(
            max_no_improvement_evals=20, min_evals=5,
        ),
        callback_on_new_best=SaveCheckpointStats(str(checkpoint_dir)),
    )


def train(config=None, *, final_evaluation=None, workspace=None, split=None):
    """Run optional held-out evaluation on the saved pair before finishing W&B."""
    config = get_config() if config is None else deepcopy(config)
    config.setdefault("output_root", "logs/conti")
    config.setdefault("robot", "conti")
    config["checkpoint_checksums"] = True
    algo = config["algo"]
    if algo not in ALGO_MAP:
        raise ValueError(f"Unsupported continuum algorithm {algo!r}; choose PPO or SAC.")
    hyperparams = dict(config[f"model_kwargs_{algo}"])
    hyperparams.setdefault("seed", config.get("seed", 42))
    n_train_envs = config.get("n_train_envs")
    if n_train_envs is None:
        n_train_envs = N_ENV_MAP[config.get("PC", "An")]
    if type(n_train_envs) is not int or n_train_envs < 1:
        raise ValueError("n_train_envs must be a positive integer.")
    config["n_train_envs"] = n_train_envs
    total_timesteps = config.get("timesteps_per_env", 100) * n_train_envs
    checkpoint_dir = model_paths(config)[0].parent
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    tracking_dir = output_path(config, "wandb").parent
    tracking_dir.mkdir(parents=True, exist_ok=True)
    upload_dir = tracking_dir / "wandb_upload"
    upload_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training continuum {algo} with {n_train_envs} workers ({total_timesteps} transitions).")
    print(f"Run {config['timestamp']} → {checkpoint_dir.parent}", flush=True)

    run = None
    train_env = None
    eval_env = None
    exit_code = 1
    try:
        snapshot_xml(config, checkpoint_dir / "robot.xml")
        control_env = RobotWorldEnv(config=config)
        try:
            with (checkpoint_dir / "config.pkl").open("wb") as stream:
                cloudpickle.dump(config, stream)
            (checkpoint_dir / "config.json").write_text(json.dumps(config, indent=2, default=repr) + "\n")
            revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                      text=True, capture_output=True, check=False).stdout.strip()
            dirty = subprocess.run(["git", "status", "--porcelain"], cwd=Path(__file__).parent,
                                   text=True, capture_output=True, check=False).stdout.strip()
            manifest = {"code_revision": revision, "working_tree_dirty": bool(dirty), "algorithm": algo,
                        "snapshot_sha256": config["snapshot_sha256"], "source_xml_sha256": config["source_xml_sha256"],
                        "physics_timestep_s": control_env.model.opt.timestep,
                        "control_timestep_s": control_env.control_timestep,
                        "episode_duration_s": control_env.control_timestep * control_env.max_steps,
                        "python": sys.version, "algorithm_seed": hyperparams["seed"],
                        "environment_seed": config.get("seed", 42), "validation_seed": 1111,
                        "requested_transitions": total_timesteps,
                        "eval_freq_vector_steps": config.get("eval_freq", 5555),
                        "versions": {name: importlib.metadata.version(name) for name in
                                     ("mujoco", "numpy", "torch", "stable_baselines3", "gymnasium")}}
            if workspace is not None:
                if split is None:
                    raise ValueError("Workspace training requires its separate validated split artifact.")
                from robots.conti.workspace_artifact import document as workspace_document
                from robots.conti.workspace_validation import validate as validate_split

                validate_split(split, workspace)
                (checkpoint_dir / "workspace.json").write_text(
                    json.dumps(workspace_document(workspace), indent=2, allow_nan=False) + "\n")
                (checkpoint_dir / "workspace_splits.json").write_text(
                    json.dumps(split, indent=2, allow_nan=False) + "\n")
                manifest.update(workspace_id=workspace["workspace_id"],
                                workspace_split_id=split["split_id"],
                                workspace_seed=split["seed"],
                                training_voxel_count=len(split["splits"]["train"]),
                                validation_episodes=config["n_eval_episodes"],
                                extended_episodes=config.get("extended_cases", 100))
            (checkpoint_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            uploaded_config = wandb_config(config)
            uploaded_config_json = upload_dir / "config.json"
            uploaded_config_json.write_text(json.dumps(uploaded_config, indent=2, default=repr) + "\n")
            uploaded_config_pickle = upload_dir / "config.pkl"
            with uploaded_config_pickle.open("wb") as stream:
                cloudpickle.dump(uploaded_config, stream)
            run = wandb.init(
                project="Bachelor_Robot_RL", config=uploaded_config, sync_tensorboard=True,
                reinit="finish_previous", dir=str(tracking_dir),
            )
            publish_robot(run, checkpoint_dir, config, config_file=uploaded_config_json)
            check_env(control_env)
        finally:
            control_env.close()

        eval_env = _make_envs(config, config.get("n_check_envs", 5), training=False)
        train_env = _make_envs(config, n_train_envs, training=True)
        if workspace is not None:
            from robots.conti.selection import VoxelValidation

            callbacks = [VoxelValidation(eval_env, config, workspace, split, checkpoint_dir, run)]
        else:
            callbacks = [_evaluation_callback(eval_env, config, checkpoint_dir, run)]
        if not run.disabled:
            callbacks.append(WandbCallback(model_save_path=None, model_save_freq=0))
        model = ALGO_MAP[algo](
            "MultiInputPolicy",
            **hyperparams,
            env=train_env,
            device=config.get("device", "cpu"),
            tensorboard_log=str(output_path(config, "tensorboard")),
            verbose=0,
        )
        # SB3 sets the vector seed during model construction. Restore the independent env seed.
        train_env.seed(config.get("seed", 42))
        model.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=True)

        # Even budgets shorter than eval_freq produce a usable checkpoint pair.
        if not (checkpoint_dir / "best_model.zip").is_file():
            model.save(checkpoint_dir / "best_model.zip")
            train_env.save(str(checkpoint_dir / "vec_normalize.pkl"))
            record_checkpoint(checkpoint_dir)

        if workspace is not None:
            from robots.conti.workspace_validation import final_suite

            suite = final_suite(config, workspace, split)
            (checkpoint_dir / "test_cases.json").write_text(json.dumps(suite, indent=2, allow_nan=False) + "\n")

        if not run.disabled:
            if workspace is not None:
                run.save(str(checkpoint_dir / "test_cases.json"), base_path=str(checkpoint_dir))
                run.save(str(checkpoint_dir / "workspace.json"), base_path=str(checkpoint_dir))
                run.save(str(checkpoint_dir / "workspace_splits.json"), base_path=str(checkpoint_dir))
                run.save(str(tracking_dir / "validation/selection.json"), base_path=str(tracking_dir))
            for filename in ("best_model.zip", "vec_normalize.pkl", "robot.xml", "manifest.json"):
                run.save(str(checkpoint_dir / filename), base_path=str(checkpoint_dir))
            checksums = json.loads((checkpoint_dir / "checksums.json").read_text())
            checksums["config.pkl"] = hashlib.sha256(uploaded_config_pickle.read_bytes()).hexdigest()
            uploaded_checksums = upload_dir / "checksums.json"
            uploaded_checksums.write_text(json.dumps(checksums, indent=2) + "\n")
            for path in (uploaded_config_pickle, uploaded_config_json, uploaded_checksums):
                run.save(str(path), base_path=str(upload_dir))
        if final_evaluation is not None:
            print("[Abschlusstest] Ausgewählter Checkpoint · Start", flush=True)
            summary = final_evaluation(checkpoint_dir / "best_model.zip")
            log_test_summary(run, summary)
        exit_code = 0
        return summary if final_evaluation is not None else checkpoint_dir / "best_model.zip"
    except KeyboardInterrupt:
        exit_code = 130
        raise
    finally:
        if train_env is not None:
            train_env.close()
        if eval_env is not None:
            eval_env.close()
        if run is not None:
            run.finish(exit_code=exit_code)


def cli():
    parser = argparse.ArgumentParser(description="Train the continuum robot using robots/conti/config.py.")
    parser.parse_args()
    train()


if __name__ == "__main__":
    cli()
