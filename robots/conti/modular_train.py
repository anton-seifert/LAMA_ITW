"""Seeded vector PPO trainer for the measured four-module glass trial.

Policy updates use PyTorch. MuJoCo stays on CPU and advances through the
profile's custom per-physics-step force hook. Checkpoints, goal banks, and
evaluation traces use non-pickle NPZ archives.
"""

from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import time

import mujoco
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from robots.conti import experimental_profile
from robots.conti.modular_torch_config import load_config, resolve_profile_path, validate_config
from robots.conti.modular_torch_env import (
    ModularTorchEnv,
    ModularVectorEnv,
    build_goal_bank,
    load_goal_bank,
    save_goal_bank,
)


COMPONENT_NAMES = (
    "distance", "progress", "in_range", "success", "bending", "action_delta",
    "floor_crash", "timeout",
)
METRIC_FIELDS = (
    "transitions", "updates", "elapsed_s", "train_reward_mean", "train_success_rate",
    "train_episode_length_mean", "train_distance_mean_m", "policy_loss", "value_loss",
    "entropy", "validation_success_rate", "validation_floor_failure_rate",
    "validation_timeout_rate", "validation_mean_end_distance_m", "validation_p90_end_distance_m",
)


class RunningNormalizer:
    """Numerically stable online mean/variance for flat actor observations."""

    def __init__(self, size: int):
        self.mean = np.zeros(size, dtype=np.float64)
        self.var = np.ones(size, dtype=np.float64)
        self.count = 1e-4

    def update(self, values) -> None:
        batch = np.asarray(values, dtype=np.float64).reshape(-1, self.mean.size)
        if not len(batch):
            return
        batch_mean = batch.mean(axis=0)
        batch_var = batch.var(axis=0)
        batch_count = float(len(batch))
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total
        self.mean = new_mean
        self.var = np.maximum(m2 / total, 1e-8)
        self.count = total

    def normalize(self, values):
        values = np.asarray(values, dtype=np.float32)
        return np.clip((values - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0).astype(np.float32)

    def state(self) -> dict:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": float(self.count)}

    def load_state(self, state: dict) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64).copy()
        self.var = np.asarray(state["var"], dtype=np.float64).copy()
        self.count = float(state["count"])


def _activation(name: str):
    return {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}[name]


def _make_mlp(input_size: int, hidden_sizes: list[int], activation: str, output_size: int,
              output_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    size = input_size
    for hidden in hidden_sizes:
        linear = nn.Linear(size, hidden)
        nn.init.orthogonal_(linear.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(linear.bias)
        layers.extend((linear, _activation(activation)()))
        size = hidden
    output = nn.Linear(size, output_size)
    nn.init.orthogonal_(output.weight, gain=output_gain)
    nn.init.zeros_(output.bias)
    layers.append(output)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Independent tanh actor and value MLPs with a diagonal Gaussian policy."""

    def __init__(self, observation_size: int, action_size: int, network: dict):
        super().__init__()
        activation = network["activation"]
        self.actor = _make_mlp(observation_size, network["actor_hidden_sizes"],
                               activation, action_size, 0.01)
        self.critic = _make_mlp(observation_size, network["critic_hidden_sizes"],
                                activation, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((action_size,), float(network["initial_log_std"])))

    def distribution(self, observations):
        mean = self.actor(observations)
        log_std = self.log_std.clamp(-5.0, 2.0).expand_as(mean)
        return Normal(mean, log_std.exp())

    @staticmethod
    def log_prob(distribution, raw_actions):
        actions = torch.tanh(raw_actions)
        correction = torch.log(torch.clamp(1.0 - actions.square(), min=1e-6))
        return (distribution.log_prob(raw_actions) - correction).sum(dim=-1)

    def sample(self, observations):
        distribution = self.distribution(observations)
        raw = distribution.sample()
        actions = torch.tanh(raw)
        return actions, raw, self.log_prob(distribution, raw), self.critic(observations).squeeze(-1)

    def deterministic(self, observations):
        return torch.tanh(self.actor(observations))

    def value(self, observations):
        return self.critic(observations).squeeze(-1)


def _write_json(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(values, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for key, value in arrays.items():
        if np.asarray(value).dtype.hasobject:
            raise TypeError(f"Refusing object array {key!r} in a portable NPZ.")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision() -> str | None:
    repo = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                                check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _save_policy(path: Path, model: ActorCritic, normalizer: RunningNormalizer,
                 config: dict, observation_size: int) -> None:
    arrays = {f"state__{name}": tensor.detach().cpu().numpy()
              for name, tensor in model.state_dict().items()}
    metadata = {
        "schema_version": 1,
        "observation_size": int(observation_size),
        "action_size": 4,
        "network": config["network"],
        "observation_mode": "dual_imu" if config["observation"]["dual_imu"] else "single_imu",
        "normalizer_count": normalizer.count,
        "seed": config["seed"],
        "run_id": config["run_id"],
    }
    arrays["normalizer_mean"] = normalizer.mean.copy()
    arrays["normalizer_var"] = normalizer.var.copy()
    arrays["normalizer_count"] = np.asarray(normalizer.count, dtype=np.float64)
    arrays["metadata_json"] = np.asarray(json.dumps(metadata, sort_keys=True), dtype="U")
    _save_npz(path, arrays)


def _load_policy(path: Path, config: dict, observation_size: int, device: torch.device):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"]))
        if int(metadata["observation_size"]) != observation_size or int(metadata["action_size"]) != 4:
            raise ValueError("Checkpoint observation/action layout does not match the current environment.")
        if metadata.get("run_id") != config.get("run_id"):
            raise ValueError("Checkpoint run identity does not match its resolved config.")
        model = ActorCritic(observation_size, 4, metadata["network"]).to(device)
        state = {key.removeprefix("state__"): torch.as_tensor(archive[key].copy(), device=device)
                 for key in archive.files if key.startswith("state__")}
        model.load_state_dict(state, strict=True)
        normalizer = RunningNormalizer(observation_size)
        normalizer.load_state({"mean": archive["normalizer_mean"].copy(),
                               "var": archive["normalizer_var"].copy(),
                               "count": float(archive["normalizer_count"])})
    model.eval()
    return model, normalizer


def _manifest(run_dir: Path, relative_files: list[str], run_id: str, profile_id: str) -> dict:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "profile_id": profile_id,
        "files": {name: _sha256(run_dir / name) for name in sorted(relative_files)
                  if (run_dir / name).is_file()},
    }


def _save_manifests(run_dir: Path, config: dict, *, final: bool) -> None:
    checkpoint_files = ["checkpoint/policy.npz", "checkpoint/robot.xml",
                        "checkpoint/resolved_config.json"]
    checkpoint_manifest = _manifest(run_dir, checkpoint_files,
                                    config["run_id"], config["profile_id"])
    _write_json(run_dir / "checkpoint" / "manifest.json", {
        "schema_version": 1,
        "run_id": config["run_id"],
        "profile_id": config["profile_id"],
        "files": {name.removeprefix("checkpoint/"): digest
                  for name, digest in checkpoint_manifest["files"].items()},
    })
    if final:
        relative = [
            "checkpoint/policy.npz", "checkpoint/robot.xml", "checkpoint/resolved_config.json",
            "results/goal_bank.npz", "results/evaluations.npz", "results/replay.npz",
            "results/final_eval.json", "tracking/metrics.csv", "tracking/run.jsonl",
        ]
        _write_json(run_dir / "run_manifest.json",
                    _manifest(run_dir, relative, config["run_id"], config["profile_id"]))


def _profile_model(config: dict):
    profile_path = resolve_profile_path(config)
    boundary = int(config["observation"]["imu_boundary"]) if config["observation"]["dual_imu"] else None
    model, data, profile = experimental_profile.make_model(profile_path, imu_boundary=boundary)
    ratio = float(config["control_timestep_s"]) / float(model.opt.timestep)
    if ratio < 1 or not np.isclose(ratio, round(ratio), rtol=0.0, atol=1e-10):
        raise ValueError("control_timestep_s must be a positive integer multiple of profile timestep_s.")
    if model.nu != 4:
        raise ValueError(f"The four-module profile requires nu=4, got {model.nu}.")
    return model, data, profile, profile_path, boundary


def _run_directories(config: dict) -> tuple[Path, Path, Path, Path]:
    repo_root = Path(__file__).resolve().parents[2]
    root = Path(config["output_root"])
    if not root.is_absolute():
        root = repo_root / root
    run_dir = root / config["run_id"]
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    checkpoint = run_dir / "checkpoint"
    results = run_dir / "results"
    tracking = run_dir / "tracking"
    for folder in (checkpoint, results, tracking):
        folder.mkdir(parents=True, exist_ok=False)
    return run_dir, checkpoint, results, tracking


def _seed_everything(seed: int, device: str) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("device='cuda' was requested but CUDA is unavailable.")
        torch.cuda.manual_seed_all(seed)


def _policy_value(model: ActorCritic, observations, device: torch.device):
    tensor = torch.as_tensor(observations, dtype=torch.float32, device=device)
    with torch.no_grad():
        return model.value(tensor).detach().cpu().numpy()


def _evaluate(model: ActorCritic, normalizer: RunningNormalizer, physics_model, profile,
              config: dict, bank, split: str, device: torch.device, seed: int,
              *, collect_replay: bool = False) -> tuple[dict, dict | None]:
    env = ModularTorchEnv(physics_model, profile, config, bank, seed=seed, split=split)
    episode_rows = []
    replay_observations = []
    replay_actions = []
    replay_rewards = []
    replay_components = []
    replay_tcp = []
    replay_target = []
    replay_distance = []
    replay_episode = []
    replay_done = []
    offsets = [0]
    target_cells = []
    start_indices = []
    for target_index, goal in enumerate(env._split_poses):
        candidates = env._valid_starts[target_index]
        # A fixed pairing gives the exact same measured starts at every evaluation.
        start_index = int(candidates[(target_index * 17 + seed) % len(candidates)])
        obs, reset_info = env.reset(seed=seed + target_index,
                                    options={"start_index": start_index,
                                             "target_index": target_index})
        total_reward = 0.0
        effort = 0.0
        peak_bend = 0.0
        final_info = None
        steps = 0
        while True:
            normalized = normalizer.normalize(obs)
            tensor = torch.as_tensor(normalized[None, :], dtype=torch.float32, device=device)
            with torch.no_grad():
                action = model.deterministic(tensor).cpu().numpy()[0]
            next_obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            total_reward += reward
            effort += float(info["effort_nm2_step_sum"])
            peak_bend = max(peak_bend, float(np.max(info["module_bend_deg"])))
            if collect_replay:
                replay_observations.append(obs.copy())
                replay_actions.append(action.copy())
                replay_rewards.append(float(reward))
                replay_components.append([float(info["reward_components"][name]) for name in COMPONENT_NAMES])
                replay_tcp.append(info["tcp_m"].copy())
                replay_target.append(info["target_m"].copy())
                replay_distance.append(float(info["distance_m"]))
                replay_episode.append(target_index)
                replay_done.append(bool(terminated or truncated))
            final_info = info
            if terminated or truncated:
                break
            obs = next_obs
        episode_rows.append({
            "target_cell": list(goal.cell),
            "target_m": goal.tcp_m.astype(np.float64).tolist(),
            "start_index": start_index,
            "success": bool(final_info["is_success"]),
            "floor_failure": bool(final_info["floor_crash"]),
            "timeout": bool(not final_info["is_success"] and not final_info["floor_crash"]),
            "end_distance_m": float(final_info["distance_m"]),
            "steps": steps,
            "hold_steps": int(final_info["hold_steps"]),
            "return": total_reward,
            "effort_nm2_step_sum": effort,
            "peak_module_bend_deg": peak_bend,
        })
        offsets.append(len(replay_rewards))
        target_cells.append(goal.cell)
        start_indices.append(start_index)
    successes = np.asarray([row["success"] for row in episode_rows], dtype=np.float64)
    failures = np.asarray([row["floor_failure"] for row in episode_rows], dtype=np.float64)
    timeouts = np.asarray([row["timeout"] for row in episode_rows], dtype=np.float64)
    errors = np.asarray([row["end_distance_m"] for row in episode_rows], dtype=np.float64)
    metrics = {
        "split": split,
        "episodes": len(episode_rows),
        "success_rate": float(successes.mean()),
        "floor_failure_rate": float(failures.mean()),
        "timeout_rate": float(timeouts.mean()),
        "mean_end_distance_m": float(errors.mean()),
        "p90_end_distance_m": float(np.quantile(errors, 0.9)),
        "mean_steps": float(np.mean([row["steps"] for row in episode_rows])),
        "mean_return": float(np.mean([row["return"] for row in episode_rows])),
        "mean_effort_nm2_step_sum": float(np.mean([row["effort_nm2_step_sum"] for row in episode_rows])),
        "mean_peak_module_bend_deg": float(np.mean([row["peak_module_bend_deg"] for row in episode_rows])),
    }
    replay = None
    if collect_replay:
        replay = {
            "episode_offsets": np.asarray(offsets, dtype=np.int64),
            "goal_cell": np.asarray(target_cells, dtype=np.int64),
            "start_index": np.asarray(start_indices, dtype=np.int64),
            "observation": np.asarray(replay_observations, dtype=np.float32),
            "action": np.asarray(replay_actions, dtype=np.float32),
            "reward": np.asarray(replay_rewards, dtype=np.float32),
            "reward_components": np.asarray(replay_components, dtype=np.float32),
            "reward_names": np.asarray(COMPONENT_NAMES, dtype="U32"),
            "tcp_m": np.asarray(replay_tcp, dtype=np.float32),
            "target_m": np.asarray(replay_target, dtype=np.float32),
            "distance_m": np.asarray(replay_distance, dtype=np.float32),
            "episode_index": np.asarray(replay_episode, dtype=np.int64),
            "done": np.asarray(replay_done, dtype=np.bool_),
            "goal_cells_are_disjoint_from_training": np.asarray(split != "train", dtype=np.bool_),
        }
    return {"metrics": metrics, "episodes": episode_rows}, replay


def _ppo_update(model: ActorCritic, optimizer, rollout: dict, config: dict, device: torch.device):
    ppo = config["ppo"]
    observations = torch.as_tensor(rollout["observations"], dtype=torch.float32, device=device)
    raw_actions = torch.as_tensor(rollout["raw_actions"], dtype=torch.float32, device=device)
    old_log_probs = torch.as_tensor(rollout["log_probs"], dtype=torch.float32, device=device)
    returns = torch.as_tensor(rollout["returns"], dtype=torch.float32, device=device)
    advantages = torch.as_tensor(rollout["advantages"], dtype=torch.float32, device=device)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    total = observations.shape[0]
    batch_size = min(int(ppo["batch_size"]), total)
    clip = float(ppo["clip_range"])
    logs = []
    for _epoch in range(int(ppo["n_epochs"])):
        permutation = torch.randperm(total, device=device)
        for start in range(0, total, batch_size):
            indices = permutation[start:start + batch_size]
            dist = model.distribution(observations[indices])
            log_probs = model.log_prob(dist, raw_actions[indices])
            ratio = torch.exp(log_probs - old_log_probs[indices])
            unclipped = ratio * advantages[indices]
            clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages[indices]
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            values = model.value(observations[indices])
            value_loss = torch.square(values - returns[indices]).mean()
            entropy = dist.entropy().sum(dim=-1).mean()
            loss = policy_loss + float(ppo["vf_coef"]) * value_loss - float(ppo["ent_coef"]) * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(ppo["max_grad_norm"]))
            optimizer.step()
            logs.append((float(policy_loss.detach()), float(value_loss.detach()), float(entropy.detach())))
    return np.mean(np.asarray(logs, dtype=np.float64), axis=0).tolist()


def _collect_rollout(model, normalizer, vector_env, config, device, obs):
    count = vector_env.num_envs
    n_steps = int(config["ppo"]["n_steps"])
    obs_size = vector_env.observation_size
    actions_size = vector_env.action_size
    observations = np.empty((n_steps, count, obs_size), dtype=np.float32)
    raw_actions = np.empty((n_steps, count, actions_size), dtype=np.float32)
    log_probs = np.empty((n_steps, count), dtype=np.float32)
    values = np.empty((n_steps, count), dtype=np.float32)
    rewards = np.empty((n_steps, count), dtype=np.float32)
    bootstraps = np.empty((n_steps, count), dtype=np.float32)
    dones = np.empty((n_steps, count), dtype=np.bool_)
    train_rewards = []
    episodes = []
    for t in range(n_steps):
        normalized = normalizer.normalize(obs)
        tensor = torch.as_tensor(normalized, dtype=torch.float32, device=device)
        with torch.no_grad():
            action_tensor, raw_tensor, logp_tensor, value_tensor = model.sample(tensor)
        actions = action_tensor.cpu().numpy()
        raw = raw_tensor.cpu().numpy()
        next_obs, reward, terminated, truncated, infos = vector_env.step(actions)
        normalizer.update(next_obs)
        for index, info in enumerate(infos):
            if terminated[index]:
                bootstrap = 0.0
            elif truncated[index]:
                terminal_obs = np.asarray(info["terminal_observation"], dtype=np.float32)
                bootstrap = float(_policy_value(model, normalizer.normalize(terminal_obs[None, :]), device)[0])
            else:
                bootstrap = float(_policy_value(model, normalizer.normalize(next_obs[index:index + 1]), device)[0])
            bootstraps[t, index] = bootstrap
            if terminated[index] or truncated[index]:
                episodes.append(info)
        observations[t] = normalized
        raw_actions[t] = raw
        log_probs[t] = logp_tensor.cpu().numpy()
        values[t] = value_tensor.cpu().numpy()
        rewards[t] = reward
        dones[t] = terminated | truncated
        train_rewards.extend(reward.tolist())
        obs = next_obs

    advantages = np.zeros_like(rewards)
    gae = np.zeros(count, dtype=np.float32)
    gamma = float(config["ppo"]["gamma"])
    lam = float(config["ppo"]["gae_lambda"])
    for t in range(n_steps - 1, -1, -1):
        delta = rewards[t] + gamma * bootstraps[t] - values[t]
        continuation = 1.0 - dones[t].astype(np.float32)
        gae = delta + gamma * lam * continuation * gae
        advantages[t] = gae
    returns = advantages + values
    rollout = {
        "observations": observations.reshape(-1, obs_size),
        "raw_actions": raw_actions.reshape(-1, actions_size),
        "log_probs": log_probs.reshape(-1),
        "returns": returns.reshape(-1),
        "advantages": advantages.reshape(-1),
    }
    return rollout, obs, {"rewards": train_rewards, "episodes": episodes}


def _write_metrics_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in METRIC_FIELDS})


def _smoke_config(config: dict) -> dict:
    config = deepcopy(config)
    config.update(total_timesteps=128, num_envs=2, max_episode_steps=8,
                  goal_radius_m=0.001, hold_steps=2, smoke=True)
    bank = config["goal_bank"]
    bank.update(torque_levels_nm=[0.0, 0.0005], cell_size_m=0.0005,
                train_cells=7, validation_cells=4, test_cells=4,
                minimum_goal_start_distance_m=0.001)
    ppo = config["ppo"]
    ppo.update(n_steps=16, batch_size=16, n_epochs=1, eval_freq=64, eval_episodes=4)
    validate_config(config)
    return config


def _prepare_run(config: dict, run_dir: Path, checkpoint: Path, results: Path):
    model, data, profile, profile_path, boundary = _profile_model(config)
    xml_text = experimental_profile.generate_profile_xml(profile, imu_boundary=boundary)
    (checkpoint / "robot.xml").write_text(xml_text, encoding="utf-8")
    config["profile_id"] = profile.profile_id
    config["resolved_profile_path"] = str(profile_path)
    config["physics"] = {
        "nq": model.nq,
        "nv": model.nv,
        "nu": model.nu,
        "physics_timestep_s": float(model.opt.timestep),
        "control_timestep_s": float(config["control_timestep_s"]),
        "frame_skip": int(round(config["control_timestep_s"] / model.opt.timestep)),
        "integrator": "implicitfast",
        "operating_limit_nm": float(profile.operating_limit_nm),
        "actuator_force_ceiling_nm": float(profile.max_motor_torque_nm),
        "observation_size": int(21 + (6 if config["observation"]["dual_imu"] else 0)),
    }
    config["action_contract"] = {
        "policy_range": [-1.0, 1.0],
        "motor_torque_range_nm": [0.0, float(profile.operating_limit_nm)],
        "mapping": "linear; action -1 maps to 0 N m and +1 to operating_limit_nm",
        "transmission": "pulling only, 10-mm pulley, actuator gear=-100",
        "actuator_force_ceiling_nm": float(profile.max_motor_torque_nm),
    }
    config["observation_contract"] = {
        "dtype": "float32",
        "order": [
            "motor angles relative to XML home [rad]",
            "motor angular velocities [rad/s]",
            "applied motor commands [N m]",
            "TCP local accelerometer XYZ [m/s^2]",
            "TCP local gyro XYZ [rad/s]",
            *( ["internal-boundary local accelerometer XYZ [m/s^2]",
                "internal-boundary local gyro XYZ [rad/s]"]
               if config["observation"]["dual_imu"] else [] ),
            "world-frame target XYZ [m]",
        ],
        "timing": "read after each 10-ms policy action; MuJoCo sensors refresh at the same state",
    }
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "torch": torch.__version__, "mujoco": mujoco.__version__}
    try:
        versions["gymnasium"] = importlib.metadata.version("gymnasium")
    except importlib.metadata.PackageNotFoundError:
        versions["gymnasium"] = "unknown"
    config["dependency_versions"] = versions
    config["source_profile_sha256"] = _sha256(profile_path)
    config["snapshot_xml_sha256"] = _sha256(checkpoint / "robot.xml")
    config["code_revision"] = _git_revision()
    bank = build_goal_bank(model, profile, config,
                           progress=lambda done, total, unique, rejected: print(
                               f"goal bank {done}/{total}: {unique} stable cells, rejected={rejected}")
                           if done % max(1, total // 10) == 0 or done == total else None)
    config["goal_bank_summary"] = {
        "candidate_count": bank.candidate_count,
        "stable_count": bank.stable_count,
        "unique_cell_count": bank.unique_count,
        "train_cells": len(bank.train),
        "validation_cells": len(bank.validation),
        "test_cells": len(bank.test),
        "rejected": bank.rejected,
        "build_time_s": bank.build_time_s,
        "split_seed": config["goal_bank"]["split_seed"],
        "cell_size_m": config["goal_bank"]["cell_size_m"],
    }
    _write_json(run_dir / "resolved_config.json", config)
    _write_json(checkpoint / "resolved_config.json", config)
    save_goal_bank(results / "goal_bank.npz", bank)
    return model, profile, bank


def train(config: dict, *, bank_only: bool = False) -> Path:
    validate_config(config)
    if config["device"] == "cuda":
        raise NotImplementedError(
            "CUDA training is not available in the CPU milestone. A Warp-batched physics backend "
            "must be selected before this option can be enabled."
        )
    _seed_everything(int(config["seed"]), config["device"])
    torch.set_num_threads(int(config.get("torch_num_threads", 1)))
    device = torch.device(config["device"])
    run_dir, checkpoint_dir, results_dir, tracking_dir = _run_directories(config)
    print(f"Run {config['run_id']} → {run_dir}")
    physics_model, profile, bank = _prepare_run(config, run_dir, checkpoint_dir, results_dir)
    if bank_only:
        _save_manifests(run_dir, config, final=False)
        print(f"Measured target bank written to {results_dir / 'goal_bank.npz'}")
        return run_dir
    if int(config["ppo"]["eval_episodes"]) != len(bank.validation):
        raise ValueError("ppo.eval_episodes must equal the number of measured validation cells.")
    if int(config["num_envs"]) > len(bank.train):
        raise ValueError("num_envs may not exceed the number of measured training start cells.")

    vector_env = ModularVectorEnv(physics_model, profile, config, bank,
                                  count=int(config["num_envs"]), seed=int(config["seed"]))
    obs = vector_env.reset()
    observation_size = vector_env.observation_size
    normalizer = RunningNormalizer(observation_size)
    normalizer.update(obs)
    model = ActorCritic(observation_size, vector_env.action_size, config["network"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["ppo"]["learning_rate"]))

    tracking_path = tracking_dir / "metrics.csv"
    jsonl_path = tracking_dir / "run.jsonl"
    rows = []
    jsonl_records = []
    completed_returns = deque(maxlen=100)
    completed_success = deque(maxlen=100)
    completed_lengths = deque(maxlen=100)
    completed_distances = deque(maxlen=100)
    validation_history = []
    best_key = None
    best_state = None
    best_normalizer = None
    transitions = 0
    update_index = 0
    started = time.perf_counter()
    next_eval = min(int(config["ppo"]["eval_freq"]), int(config["total_timesteps"]))
    while transitions < int(config["total_timesteps"]):
        remaining_steps = (int(config["total_timesteps"]) - transitions) // int(config["num_envs"])
        rollout_steps = min(int(config["ppo"]["n_steps"]), remaining_steps)
        if rollout_steps < 1:
            raise RuntimeError("PPO reached a partial vector step; refusing to exceed the transition budget.")
        config_for_rollout = deepcopy(config)
        config_for_rollout["ppo"]["n_steps"] = rollout_steps
        rollout, obs, stats = _collect_rollout(model, normalizer, vector_env,
                                               config_for_rollout, device, obs)
        transitions += rollout_steps * int(config["num_envs"])
        update_index += 1
        completed_returns.extend(float(info["episode_return"]) for info in stats["episodes"])
        completed_success.extend(bool(info["is_success"]) for info in stats["episodes"])
        completed_lengths.extend(int(info["steps"]) for info in stats["episodes"])
        completed_distances.extend(float(info["distance_m"]) for info in stats["episodes"])
        policy_loss, value_loss, entropy = _ppo_update(model, optimizer, rollout, config, device)
        elapsed = time.perf_counter() - started
        row = {
            "transitions": transitions,
            "updates": update_index,
            "elapsed_s": elapsed,
            "train_reward_mean": float(np.mean(stats["rewards"])) if stats["rewards"] else "",
            "train_success_rate": float(np.mean(completed_success)) if completed_success else "",
            "train_episode_length_mean": float(np.mean(completed_lengths)) if completed_lengths else "",
            "train_distance_mean_m": float(np.mean(completed_distances)) if completed_distances else "",
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
        }
        record = {"kind": "update", **row}
        validation = None
        if transitions >= next_eval or transitions >= int(config["total_timesteps"]):
            validation_result, _ = _evaluate(
                model, normalizer, physics_model, profile, config, bank,
                "validation", device, seed=int(config["seed"]) + 40000 + update_index)
            validation = validation_result["metrics"]
            row.update(
                validation_success_rate=validation["success_rate"],
                validation_floor_failure_rate=validation["floor_failure_rate"],
                validation_timeout_rate=validation["timeout_rate"],
                validation_mean_end_distance_m=validation["mean_end_distance_m"],
                validation_p90_end_distance_m=validation["p90_end_distance_m"],
            )
            record["validation"] = validation
            validation_history.append({"transitions": transitions, **validation})
            key = (validation["success_rate"], -validation["mean_end_distance_m"])
            _save_policy(checkpoint_dir / "latest_policy.npz", model, normalizer,
                         config, observation_size)
            if best_key is None or key > best_key:
                best_key = key
                best_state = {name: tensor.detach().cpu().clone()
                              for name, tensor in model.state_dict().items()}
                best_normalizer = normalizer.state()
                _save_policy(checkpoint_dir / "policy.npz", model, normalizer,
                             config, observation_size)
                _save_manifests(run_dir, config, final=False)
            while next_eval <= transitions:
                next_eval += int(config["ppo"]["eval_freq"])
        rows.append(row)
        jsonl_records.append(record)
        if update_index == 1 or update_index % 10 == 0 or validation is not None:
            rate = transitions / max(elapsed, 1e-9)
            print(f"{transitions:,}/{config['total_timesteps']:,} transitions · "
                  f"{rate:.1f}/s · loss π={policy_loss:.4f} v={value_loss:.4f}"
                  + (f" · val success={validation['success_rate']:.3f} "
                     f"end={validation['mean_end_distance_m']:.3f}m" if validation else ""))
        _write_metrics_csv(tracking_path, rows)
        jsonl_path.write_text("".join(json.dumps(item, allow_nan=False, sort_keys=True) + "\n"
                                                 for item in jsonl_records), encoding="utf-8")

    if best_state is None:
        validation_result, _ = _evaluate(
            model, normalizer, physics_model, profile, config, bank,
            "validation", device, seed=int(config["seed"]) + 49999)
        best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        best_normalizer = normalizer.state()
        _save_policy(checkpoint_dir / "policy.npz", model, normalizer, config, observation_size)
        validation_history.append({"transitions": transitions, **validation_result["metrics"]})
    model.load_state_dict(best_state, strict=True)
    normalizer.load_state(best_normalizer)
    test_result, replay = _evaluate(
        model, normalizer, physics_model, profile, config, bank, "test", device,
        seed=int(config["seed"]) + 90000, collect_replay=True)
    _save_policy(checkpoint_dir / "policy.npz", model, normalizer, config, observation_size)
    validation_steps = np.asarray([item["transitions"] for item in validation_history], dtype=np.int64)
    validation_keys = ("success_rate", "floor_failure_rate", "timeout_rate",
                       "mean_end_distance_m", "p90_end_distance_m", "mean_steps",
                       "mean_return", "mean_effort_nm2_step_sum", "mean_peak_module_bend_deg")
    evaluation_arrays = {"validation_steps": validation_steps}
    for key in validation_keys:
        evaluation_arrays[f"validation_{key}"] = np.asarray([item[key] for item in validation_history], dtype=np.float64)
    evaluation_arrays["test_metrics_json"] = np.asarray(json.dumps(test_result["metrics"], sort_keys=True), dtype="U")
    _save_npz(results_dir / "evaluations.npz", evaluation_arrays)
    _save_npz(results_dir / "replay.npz", replay)
    _write_json(results_dir / "final_eval.json", {
        "run_id": config["run_id"],
        "model_profile": config["profile_id"],
        "training_transitions": transitions,
        "validation_history": validation_history,
        "held_out_test": test_result,
        "limitations": [
            "Targets are measured stable TCP cells from the configured torque bank, not a full workspace scan.",
            "The four-module glass-trial physics remains provisional and is not hardware-calibrated.",
            "Sensor randomization applies to accelerometer/gyro observations; no delay model is included.",
            *( ["Smoke settings use a reduced budget and goal bank; they do not measure policy quality."]
               if config.get("smoke") else [] ),
        ],
    })
    _write_metrics_csv(tracking_path, rows)
    _save_manifests(run_dir, config, final=True)
    print(f"Held-out test: success={test_result['metrics']['success_rate']:.3f}, "
          f"mean end error={test_result['metrics']['mean_end_distance_m']:.4f} m, "
          f"floor failures={test_result['metrics']['floor_failure_rate']:.3f}")
    print(f"Run bundle: {run_dir}")
    return run_dir


def evaluate_checkpoint(path: Path, *, device_override: str | None = None) -> Path:
    checkpoint_path = path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint_dir = checkpoint_path.parent
    run_dir = checkpoint_dir.parent
    config = load_config(checkpoint_dir / "resolved_config.json")
    manifest_path = checkpoint_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Checkpoint manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest.get("files", {}).items():
        artifact = checkpoint_dir / relative
        if not artifact.is_file() or _sha256(artifact) != expected:
            raise ValueError(f"Checkpoint artifact missing or checksum mismatch: {artifact}")
    if checkpoint_path.name != "policy.npz":
        raise ValueError("Evaluation expects the selected checkpoint/policy.npz file.")
    run_manifest_path = run_dir / "run_manifest.json"
    if not run_manifest_path.is_file():
        raise FileNotFoundError(f"Portable run manifest missing: {run_manifest_path}")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    for relative, expected in run_manifest.get("files", {}).items():
        artifact = run_dir / relative
        if not artifact.is_file() or _sha256(artifact) != expected:
            raise ValueError(f"Run artifact missing or checksum mismatch: {artifact}")
    if device_override is not None:
        config["device"] = device_override
    if config["device"] == "cuda":
        raise NotImplementedError(
            "CUDA replay is not available until the checkpoint is paired with the Warp backend."
        )
    _seed_everything(int(config["seed"]), config["device"])
    device = torch.device(config["device"])
    model, _, profile, _profile_path, _boundary = _profile_model(config)
    saved_xml = checkpoint_dir / "robot.xml"
    generated_xml = experimental_profile.generate_profile_xml(
        profile, imu_boundary=int(config["observation"]["imu_boundary"])
        if config["observation"]["dual_imu"] else None)
    if hashlib.sha256(generated_xml.encode()).hexdigest() != _sha256(saved_xml):
        raise ValueError("Generated profile XML does not match checkpoint robot.xml.")
    bank = load_goal_bank(run_dir / "results" / "goal_bank.npz")
    env = ModularTorchEnv(model, profile, config, bank, seed=int(config["seed"]), split="test")
    policy, normalizer = _load_policy(checkpoint_path, config, env.layout.size, device)
    test_result, replay = _evaluate(policy, normalizer, model, profile, config,
                                    bank, "test", device, int(config["seed"]) + 90000,
                                    collect_replay=True)
    _save_npz(run_dir / "results" / "replay.npz", replay)
    _write_json(run_dir / "results" / "final_eval.json", test_result)
    _save_manifests(run_dir, config, final=True)
    return run_dir


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None,
                        help="JSON config (default: robots/conti/modular_torch_config.json).")
    parser.add_argument("--total-timesteps", type=int, help="Exact total transitions across all environments.")
    parser.add_argument("--num-envs", type=int, help="Number of sequential MuJoCo worlds per vector step.")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        help="CPU is available; CUDA requires the pending Warp-batched backend.")
    parser.add_argument("--smoke", action="store_true", help="Short pipeline check with a reduced measured goal bank.")
    parser.add_argument("--bank-only", action="store_true", help="Measure and save a goal bank without PPO training.")
    parser.add_argument("--eval-only", type=Path, help="Evaluate a safe policy.npz against the saved held-out test bank.")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.smoke and args.eval_only:
        parser.error("--smoke and --eval-only cannot be combined.")
    if args.smoke:
        config = _smoke_config(config)
    if args.total_timesteps is not None:
        config["total_timesteps"] = args.total_timesteps
    if args.num_envs is not None:
        config["num_envs"] = args.num_envs
    if args.device is not None:
        config["device"] = args.device
    validate_config(config)
    if args.eval_only:
        run_dir = evaluate_checkpoint(args.eval_only, device_override=args.device)
        print(f"Evaluation written to {run_dir}")
        return 0
    run_dir = train(config, bank_only=args.bank_only)
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())

