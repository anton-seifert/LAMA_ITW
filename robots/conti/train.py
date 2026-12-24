"""Train a continuum policy and save its best checkpoint plus normalization.

Set WANDB_MODE to
'disabled' or 'offline' before launch when cloud tracking is not wanted.
"""

import argparse
from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import cloudpickle

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
import wandb
from wandb.integration.sb3 import WandbCallback

from robots.conti.config import get_config
from robots.conti.env import RobotWorldEnv
from shared.utils import AutoSaveVecNormalize
from shared.models import model_paths, output_path
from robots.conti.test_set import physics_signature
from shared.paths import project_path


ALGO_MAP = {"PPO": PPO, "SAC": SAC}
N_ENV_MAP = {"An": 26, "Ar": 30, "IT": 11}
TRAIN_METRICS = ("distance", "energy", "reached_target", "truncated_distance")
EVAL_METRICS = (*TRAIN_METRICS, "stayed_in_target", "floor_crash")


def _make_envs(config, count, *, training):
    """Build monitored vector environments with the appropriate normalization."""
    phase = "train" if training else "check"
    vec_env = make_vec_env(
        RobotWorldEnv,
        seed=config.get("seed", 42) if training else 1111,
        n_envs=count,
        env_kwargs={"config": config},
        vec_env_cls=SubprocVecEnv if training else DummyVecEnv,
        monitor_dir=str(output_path(config, "monitor_logs") / phase),
        monitor_kwargs={"info_keywords": TRAIN_METRICS if training else EVAL_METRICS},
    )
    try:
        return VecNormalize(vec_env, norm_obs=True, norm_reward=training, training=training)
    except Exception:
        vec_env.close()
        raise


def _evaluation_callback(eval_env, config, checkpoint_dir):
    """Stop after stalled evaluations; save normalization with each best policy."""
    return EvalCallback(
        eval_env,
        best_model_save_path=str(checkpoint_dir),
        log_path=str(output_path(config, "evaluations") / "validation"),
        eval_freq=config.get("eval_freq", 5555),
        n_eval_episodes=config.get("n_eval_episodes", 20),
        deterministic=True,
        render=False,
        callback_after_eval=StopTrainingOnNoModelImprovement(
            max_no_improvement_evals=20, min_evals=5,
        ),
        callback_on_new_best=AutoSaveVecNormalize(str(checkpoint_dir)),
    )


def train(config=None):
    """Validate, train, evaluate, and save one PPO or SAC experiment."""
    config = get_config() if config is None else deepcopy(config)
    config.setdefault("output_root", "robots/conti")
    config.setdefault("robot", "conti")
    algo = config["algo"]
    if algo not in ALGO_MAP:
        raise ValueError(f"Unsupported continuum algorithm {algo!r}; choose PPO or SAC.")
    hyperparams = dict(config[f"model_kwargs_{algo}"])
    hyperparams.setdefault("seed", config.get("seed", 42))
    n_train_envs = N_ENV_MAP[config.get("PC", "An")]
    total_timesteps = config.get("timesteps_per_env", 100) * n_train_envs
    checkpoint_dir = model_paths(config)[0].parent
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    tracking_dir = output_path(config, "wandb")
    tracking_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training continuum {algo} with {n_train_envs} workers ({total_timesteps} transitions).")

    run = None
    train_env = None
    eval_env = None
    try:
        run = wandb.init(
            project="Bachelor_Robot_RL",
            config=config,
            sync_tensorboard=True,
            monitor_gym=False,
            reinit=True,
            dir=str(tracking_dir),
        )
        config_path = Path(__file__).with_name("config.py")
        wandb.save(str(config_path), base_path=str(config_path.parent), policy="now")

        control_env = RobotWorldEnv(config=config)
        try:
            check_env(control_env)
            # Save the actual model and settings, including caller overrides.
            snapshot = checkpoint_dir / "robot.xml"
            config["source_xml_sha256"] = physics_signature(config)["xml_sha256"]
            # Re-serializing via mj_saveLastXML rounds joint ranges and changes trajectories.
            snapshot.write_bytes(project_path(config["robot_model_path"]).read_bytes())
            config["snapshot_sha256"] = config["source_xml_sha256"]
            config["robot_model_path"] = str(snapshot)
            with (checkpoint_dir / "config.pkl").open("wb") as stream:
                cloudpickle.dump(config, stream)
            (checkpoint_dir / "config.json").write_text(json.dumps(config, indent=2, default=repr) + "\n")
            revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                      text=True, capture_output=True, check=False).stdout.strip()
            dirty = subprocess.run(["git", "status", "--porcelain"], cwd=Path(__file__).parent,
                                   text=True, capture_output=True, check=False).stdout.strip()
            manifest = {"code_revision": revision, "working_tree_dirty": bool(dirty),
                        "python": sys.version, "algorithm_seed": hyperparams["seed"],
                        "environment_seed": config.get("seed", 42), "validation_seed": 1111,
                        "requested_transitions": total_timesteps,
                        "eval_freq_vector_steps": config.get("eval_freq", 5555),
                        "versions": {name: importlib.metadata.version(name) for name in
                                     ("mujoco", "numpy", "torch", "stable_baselines3", "gymnasium")}}
            (checkpoint_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        finally:
            control_env.close()

        eval_env = _make_envs(config, config.get("n_check_envs", 5), training=False)
        train_env = _make_envs(config, n_train_envs, training=True)
        evaluation = _evaluation_callback(eval_env, config, checkpoint_dir)
        tracking = WandbCallback(verbose=2, model_save_path=None, model_save_freq=0)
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
        model.learn(total_timesteps=total_timesteps, callback=[evaluation, tracking], progress_bar=True)

        # Even budgets shorter than eval_freq produce a usable checkpoint pair.
        if not (checkpoint_dir / "best_model.zip").is_file():
            model.save(checkpoint_dir / "best_model.zip")
            train_env.save(str(checkpoint_dir / "vec_normalize.pkl"))

        for filename in ("best_model.zip", "vec_normalize.pkl", "config.pkl", "config.json", "robot.xml", "manifest.json"):
            wandb.save(str(checkpoint_dir / filename), base_path=str(checkpoint_dir))
    finally:
        if train_env is not None:
            train_env.close()
        if eval_env is not None:
            eval_env.close()
        if run is not None:
            run.finish()
    return checkpoint_dir / "best_model.zip"


def cli():
    parser = argparse.ArgumentParser(description="Train the continuum robot using robots/conti/config.py.")
    parser.parse_args()
    train()


if __name__ == "__main__":
    cli()
