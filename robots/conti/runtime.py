"""One environment and checkpoint contract for Conti training, evaluation and replay."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cloudpickle
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from robots.conti.env import RobotWorldEnv
from shared.paths import project_path

ALGO_MAP = {"PPO": PPO, "SAC": SAC}
PAIR_FILES = ("best_model.zip", "vec_normalize.pkl", "config.pkl", "robot.xml")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record_checkpoint(directory):
    """Only mark the checkpoint ready once SB3 has written both files."""
    digests = {name: _digest(directory / name) for name in PAIR_FILES}
    pending = directory / "checksums.json.tmp"
    pending.write_text(json.dumps(digests, indent=2) + "\n")
    pending.replace(directory / "checksums.json")


def make_envs(config, count=1, *, training=False, seed=None, vector_class=DummyVecEnv,
              monitor_dir=None, metrics=(), stats=None, render_mode=None):
    """Build the same monitored stack. Only training updates the statistics."""
    if stats is not None and training:
        raise ValueError("A checkpoint may only be opened with frozen statistics.")
    if not training and "validation_targets_m" in config:
        config = dict(config, training_targets_m=config["validation_targets_m"],
                      validation_stride=count)
    env_class = RobotWorldEnv
    if training and "randomization" in config:
        from robots.conti.randomization import RandomizedTrainingEnv
        env_class = RandomizedTrainingEnv
    vec = make_vec_env(
        env_class, n_envs=count, seed=seed, vec_env_cls=vector_class,
        env_kwargs={"config": config, "render_mode": render_mode},
        monitor_dir=monitor_dir, monitor_kwargs={"info_keywords": metrics},
    )
    try:
        if stats is None:
            return VecNormalize(vec, norm_obs=True, norm_reward=training, training=training)
        normalized = VecNormalize.load(str(stats), vec)
        normalized.training = False
        normalized.norm_reward = False
        return normalized
    except Exception:
        vec.close()
        raise


def effective_xml(source, config):
    """Apply the same transmission settings for snapshots and test-suite identity."""
    root = ET.fromstring(source)
    motors = root.findall("actuator/motor")
    if len(motors) != 4 or root.find("include") is not None:
        raise ValueError("Conti snapshots require a standalone XML with four tendon motors.")
    for motor in motors:
        motor.attrib.update(
            gear=str(-1.0 / config["pulley_radius_m"]),
            ctrlrange=f'0 {config["max_control_torque_nm"]}', ctrllimited="true",
            forcerange=f'0 {config["max_motor_torque_nm"]}', forcelimited="true",
        )
    return ET.tostring(root, encoding="utf-8") + b"\n"


def snapshot_xml(config, destination):
    """Keep source precision and make the saved MJCF usable outside the environment."""
    source = project_path(config["robot_model_path"]).read_bytes()
    snapshot = effective_xml(source, config)
    destination.write_bytes(snapshot)
    config["source_xml_sha256"] = hashlib.sha256(source).hexdigest()
    config["snapshot_sha256"] = hashlib.sha256(snapshot).hexdigest()
    config["robot_model_path"] = str(destination)


def load_checkpoint_config(model_path):
    """Only open trusted policies and pickles. Always resolve the adjacent XML."""
    path = Path(model_path)
    artifacts = [path, *(path.with_name(name) for name in PAIR_FILES[1:])]
    for artifact in artifacts:
        if not artifact.is_file():
            raise FileNotFoundError(f"Required checkpoint artifact missing: {artifact}")
    checksums = path.with_name("checksums.json")
    if checksums.exists():
        expected = json.loads(checksums.read_text())
        for name, artifact in zip(PAIR_FILES, artifacts, strict=True):
            if expected.get(name) != _digest(artifact):
                raise ValueError(f"Checkpoint checksum mismatch: {artifact}. Restore the matching run files.")
    with path.with_name("config.pkl").open("rb") as stream:
        config = cloudpickle.load(stream)
    if config.get("checkpoint_checksums") and not checksums.is_file():
        raise FileNotFoundError(f"Required checkpoint artifact missing: {checksums}")
    snapshot = path.with_name("robot.xml")
    if "snapshot_sha256" in config:
        if _digest(snapshot) != config["snapshot_sha256"]:
            raise ValueError(f"Checkpoint XML checksum mismatch: {snapshot}")
    else:
        config["legacy_checkpoint"] = True
    config["robot_model_path"] = str(snapshot)
    return config


@contextmanager
def open_policy(model_path, config, render_mode=None):
    """Freeze the saved normalizer and release the viewer even if loading fails."""
    env = make_envs(config, stats=Path(model_path).with_name("vec_normalize.pkl"), render_mode=render_mode)
    try:
        model = ALGO_MAP[config["algo"]].load(model_path, env=env, device="cpu")
        yield model, env
    finally:
        env.close()


def episode(model, env, case=None, *, include_reset=False):
    """Yield each complete control step, including the terminal pose before reset.

    Step the single monitored environment directly to avoid SB3's automatic
    second reset on done. normalize_obs uses the same frozen checkpoint stats.
    """
    raw = env.venv.envs[0]
    obs, initial = raw.reset(seed=case["seed"] if case is not None else None, options=case)
    if include_reset:
        yield 0.0, {
            "steps_passed": 0, "distance": initial["best_distance"],
            "motor_torque_nm": initial["start_torque"],
            "delta_torque_nm": np.zeros_like(initial["start_torque"]),
        }
    while True:
        normalized = env.normalize_obs(obs)
        if not all(np.isfinite(v).all() for v in normalized.values()):
            raise FloatingPointError("Non-finite policy input.")
        action, _ = model.predict(normalized, deterministic=True)
        obs, reward, terminated, truncated, info = raw.step(action)
        if not np.isfinite(reward) or not all(np.isfinite(v).all() for v in obs.values()):
            raise FloatingPointError("Non-finite observation or reward.")
        info["TimeLimit.truncated"] = truncated and not terminated
        yield float(reward), info
        if terminated or truncated:
            break
