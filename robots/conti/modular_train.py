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
import re
import random
import subprocess
import time

import mujoco
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from robots.conti import modular_profile
from robots.conti.modular_torch_config import load_config, resolve_profile_path, validate_config
from robots.conti.modular_torch_env import (
    GoalBank,
    ModularTorchEnv,
    ModularVectorEnv,
    TorchPolicyVectorAdapter,
    WarpTorchVectorEnv,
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


class TorchRunningNormalizer:
    """Welford observation statistics kept on the policy device."""

    def __init__(self, size: int, device: torch.device):
        self.device = torch.device(device)
        self.mean = torch.zeros(size, dtype=torch.float64, device=self.device)
        self.var = torch.ones(size, dtype=torch.float64, device=self.device)
        self.count = 1e-4

    def update(self, values) -> None:
        batch = torch.as_tensor(values, dtype=torch.float64, device=self.device).reshape(-1, self.mean.numel())
        if batch.shape[0] == 0:
            return
        batch_mean = batch.mean(dim=0)
        batch_var = batch.var(dim=0, unbiased=False)
        batch_count = int(batch.shape[0])
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / total)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + torch.square(delta) * self.count * batch_count / total
        self.mean = new_mean
        self.var = torch.clamp(m2 / total, min=1e-8)
        self.count = total

    def normalize(self, values):
        tensor = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        mean = self.mean.to(torch.float32)
        var = self.var.to(torch.float32)
        return torch.clamp((tensor - mean) / torch.sqrt(var + 1e-8), -10.0, 10.0)

    def state(self) -> dict:
        return {"mean": self.mean.detach().cpu().numpy().copy(),
                "var": self.var.detach().cpu().numpy().copy(),
                "count": float(self.count)}

    def load_state(self, state: dict) -> None:
        self.mean = torch.as_tensor(state["mean"], dtype=torch.float64, device=self.device).clone()
        self.var = torch.as_tensor(state["var"], dtype=torch.float64, device=self.device).clone()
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


def _git_revision(override: str | None = None) -> str | None:
    supplied = override or os.environ.get("LAMA_CODE_REVISION")
    if supplied:
        value = supplied.strip()
        if not re.fullmatch(r"[0-9a-fA-F]{7,64}", value):
            raise ValueError("code revision must be a 7–64 character hexadecimal commit id.")
        return value.lower()
    repo = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                                check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _git_dirty() -> bool | None:
    repo = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                cwd=repo, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(result.stdout.strip())


def _source_tree_sha256() -> str:
    """Hash packaged Conti Python, JSON, XML, and MJCF sources in path order."""
    repo = Path(__file__).resolve().parents[2]
    package = repo / "robots" / "conti"
    suffixes = {".py", ".json", ".xml", ".mjcf"}
    paths = sorted(
        path for path in package.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
        and "__pycache__" not in path.parts
    )
    digest = hashlib.sha256()
    for path in paths:
        relative = path.relative_to(repo).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _save_policy(path: Path, model: ActorCritic, normalizer: RunningNormalizer,
                 config: dict, observation_size: int) -> None:
    arrays = {f"state__{name}": tensor.detach().cpu().numpy()
              for name, tensor in model.state_dict().items()}
    normalized_state = normalizer.state()
    metadata = {
        "schema_version": 1,
        "observation_size": int(observation_size),
        "action_size": 4,
        "network": config["network"],
        "observation_mode": "dual_imu" if config["observation"]["dual_imu"] else "single_imu",
        "normalizer_count": float(normalized_state["count"]),
        "seed": config["seed"],
        "run_id": config["run_id"],
    }
    arrays["normalizer_mean"] = np.asarray(normalized_state["mean"], dtype=np.float64).copy()
    arrays["normalizer_var"] = np.asarray(normalized_state["var"], dtype=np.float64).copy()
    arrays["normalizer_count"] = np.asarray(normalized_state["count"], dtype=np.float64)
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
        normalizer = (TorchRunningNormalizer(observation_size, device)
                      if device.type == "cuda" else RunningNormalizer(observation_size))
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
                        "checkpoint/latest_policy.npz", "checkpoint/resolved_config.json"]
    checkpoint_manifest = _manifest(run_dir, checkpoint_files,
                                    config["run_id"], config["profile_id"])
    _write_json(run_dir / "checkpoint" / "manifest.json", {
        "schema_version": 1,
        "run_id": config["run_id"],
        "profile_id": config["profile_id"],
        "files": {name.removeprefix("checkpoint/"): digest
                  for name, digest in checkpoint_manifest["files"].items()},
    })
    relative = [
        "checkpoint/policy.npz", "checkpoint/latest_policy.npz",
        "checkpoint/robot.xml", "checkpoint/resolved_config.json",
        "results/goal_bank.npz", "results/evaluations.npz", "results/replay.npz",
        "results/final_eval.json", "tracking/metrics.csv", "tracking/run.jsonl",
    ]
    run_manifest = _manifest(run_dir, relative, config["run_id"], config["profile_id"])
    run_manifest["complete"] = bool(final)
    run_manifest["state"] = "complete" if final else "running"
    _write_json(run_dir / "run_manifest.json", run_manifest)


def _profile_model(config: dict):
    profile_path = resolve_profile_path(config)
    boundary = int(config["observation"]["imu_boundary"]) if config["observation"]["dual_imu"] else None
    model, data, profile = modular_profile.make_model(profile_path, imu_boundary=boundary)
    ratio = float(config["control_timestep_s"]) / float(model.opt.timestep)
    if ratio < 1 or not np.isclose(ratio, round(ratio), rtol=0.0, atol=1e-10):
        raise ValueError("control_timestep_s must be a positive integer multiple of profile timestep_s.")
    if model.nu != 4:
        raise ValueError(f"The modular profile requires nu=4, got {model.nu}.")
    if float(config["action_limit_nm"]) > float(profile.operating_limit_nm):
        raise ValueError("action_limit_nm exceeds the profile operating limit.")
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
              *, collect_replay: bool = False, env_override=None) -> tuple[dict, dict | None]:
    env = env_override or ModularTorchEnv(physics_model, profile, config, bank,
                                          seed=seed, split=split)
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
            if isinstance(normalized, torch.Tensor):
                tensor = normalized.reshape(1, -1)
            else:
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


class _WarpScalarEvaluationEnv:
    """One-world scalar adapter so CPU and Warp use identical evaluation cases."""

    def __init__(self, vector_env: WarpTorchVectorEnv):
        if vector_env.num_envs != 1:
            raise ValueError("Deterministic Warp evaluation requires exactly one world.")
        self.vector = vector_env
        self._split_poses = vector_env._split_poses
        self._valid_starts = vector_env._valid_starts

    @staticmethod
    def _numpy(value):
        return value[0].detach().cpu().numpy().copy()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if options is None or "start_index" not in options or "target_index" not in options:
            raise ValueError("Warp evaluation reset requires an explicit measured start/goal pair.")
        observation = self.vector.reset_pair(
            int(options["start_index"]), int(options["target_index"]), seed=seed)
        return observation.detach().cpu().numpy().copy(), {}

    def step(self, action):
        actions = torch.as_tensor(np.asarray(action, dtype=np.float32)[None, :],
                                  dtype=torch.float32, device=self.vector.policy_device)
        next_obs, rewards, terminated, truncated, infos, terminal_obs = self.vector.step_torch(actions)
        ended = bool((terminated[0] | truncated[0]).item())
        if ended:
            info = dict(infos[0])
        else:
            last = self.vector.last_step
            info = {
                "tcp_m": self._numpy(last["tcp_m"]),
                "target_m": self._numpy(last["target_m"]),
                "distance_m": float(last["distance_m"][0].item()),
                "module_bend_deg": self._numpy(last["module_bend_deg"]),
                "reward_components": {
                    name: float(value[0].item())
                    for name, value in last["reward_components"].items()
                },
                "is_success": False,
                "floor_crash": False,
                "hold_steps": int(self.vector._hold_steps[0].item()),
            }
        torque = (np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0) + 1.0)
        torque *= 0.5 * self.vector.action_limit_nm
        ctrlrange = np.asarray(self.vector.model.actuator_ctrlrange, dtype=np.float32)
        torque = np.maximum(np.minimum(torque, ctrlrange[:, 1]), ctrlrange[:, 0])
        info["effort_nm2_step_sum"] = float(np.square(torque).sum())
        observation = terminal_obs if ended else next_obs
        return (self._numpy(observation), float(rewards[0].item()),
                bool(terminated[0].item()), bool(truncated[0].item()), info)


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
    if getattr(vector_env, "is_torch", False):
        return _collect_torch_rollout(model, normalizer, vector_env, config, device, obs)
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


def _collect_torch_rollout(model, normalizer, vector_env, config, device, obs):
    """Collect a rollout from a policy-device vector environment."""
    count = vector_env.num_envs
    n_steps = int(config["ppo"]["n_steps"])
    obs_size = vector_env.observation_size
    action_size = vector_env.action_size
    shape = (n_steps, count)
    observations = torch.empty((*shape, obs_size), dtype=torch.float32, device=device)
    raw_actions = torch.empty((*shape, action_size), dtype=torch.float32, device=device)
    log_probs = torch.empty(shape, dtype=torch.float32, device=device)
    values = torch.empty(shape, dtype=torch.float32, device=device)
    rewards = torch.empty(shape, dtype=torch.float32, device=device)
    bootstraps = torch.empty(shape, dtype=torch.float32, device=device)
    dones = torch.empty(shape, dtype=torch.bool, device=device)
    train_rewards = []
    episodes = []
    for t in range(n_steps):
        normalized = normalizer.normalize(obs)
        with torch.no_grad():
            action_tensor, raw_tensor, logp_tensor, value_tensor = model.sample(normalized)
        next_obs, reward, terminated, truncated, infos, terminal_obs = vector_env.step_torch(action_tensor)
        normalizer.update(next_obs)
        with torch.no_grad():
            next_value = model.value(normalizer.normalize(next_obs))
            terminal_value = model.value(normalizer.normalize(terminal_obs))
            bootstrap = torch.where(truncated, terminal_value, next_value)
            bootstrap = torch.where(terminated, torch.zeros_like(bootstrap), bootstrap)
        observations[t] = normalized
        raw_actions[t] = raw_tensor
        log_probs[t] = logp_tensor
        values[t] = value_tensor
        rewards[t] = reward
        bootstraps[t] = bootstrap
        dones[t] = terminated | truncated
        train_rewards.append(float(reward.mean().detach().cpu()))
        episodes.extend(info for info in infos if info)
        obs = next_obs

    advantages = torch.zeros_like(rewards)
    gae = torch.zeros(count, dtype=torch.float32, device=device)
    gamma = float(config["ppo"]["gamma"])
    lam = float(config["ppo"]["gae_lambda"])
    for t in range(n_steps - 1, -1, -1):
        delta = rewards[t] + gamma * bootstraps[t] - values[t]
        continuation = 1.0 - dones[t].float()
        gae = delta + gamma * lam * continuation * gae
        advantages[t] = gae
    returns = advantages + values
    rollout = {
        "observations": observations.reshape(-1, obs_size),
        "raw_actions": raw_actions.reshape(-1, action_size),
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


def _load_reusable_bank(path: Path, config: dict, model) -> object:
    """Load a previously measured bank only with matching, checked model provenance."""
    path = path.resolve()
    if path.name != "goal_bank.npz" or path.parent.name != "results":
        raise ValueError("--reuse-bank expects a run's results/goal_bank.npz path.")
    source_run = path.parent.parent
    source_config_path = source_run / "resolved_config.json"
    source_xml = source_run / "checkpoint" / "robot.xml"
    source_checkpoint_manifest = source_run / "checkpoint" / "manifest.json"
    for required in (source_config_path, source_xml, source_checkpoint_manifest, path):
        if not required.is_file():
            raise FileNotFoundError(f"Reusable bank source artifact is missing: {required}")
    source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
    checkpoint_manifest = json.loads(source_checkpoint_manifest.read_text(encoding="utf-8"))
    for relative, expected in checkpoint_manifest.get("files", {}).items():
        artifact = source_run / "checkpoint" / relative
        if not artifact.is_file() or _sha256(artifact) != expected:
            raise ValueError(f"Reusable bank source checkpoint checksum mismatch: {artifact}")
    expected_bank_hash = source_config.get("goal_bank_artifact_sha256")
    if not expected_bank_hash:
        raise ValueError("Reusable bank source has no recorded goal-bank SHA-256.")
    if _sha256(path) != expected_bank_hash:
        raise ValueError("Reusable goal bank SHA-256 does not match its resolved config.")
    if _sha256(source_xml) != source_config.get("snapshot_xml_sha256"):
        raise ValueError("Reusable bank source XML checksum does not match its resolved config.")
    for key in ("profile_id", "snapshot_xml_sha256", "source_profile_sha256", "goal_bank"):
        if source_config.get(key) != config.get(key):
            raise ValueError(f"Reusable bank source {key} does not match this run.")

    bank = load_goal_bank(path)
    summary = source_config.get("goal_bank_summary", {})
    expected_counts = (int(config["goal_bank"]["train_cells"]),
                       int(config["goal_bank"]["validation_cells"]),
                       int(config["goal_bank"]["test_cells"]))
    if tuple(len(getattr(bank, name)) for name in ("train", "validation", "test")) != expected_counts:
        raise ValueError("Reusable goal-bank split counts do not match this run's config.")
    candidate_count = len(config["goal_bank"]["torque_levels_nm"]) ** int(model.nu)
    if bank.candidate_count != candidate_count:
        raise ValueError("Reusable goal-bank candidate count does not match this run's model/config.")
    for key, actual in (("candidate_count", bank.candidate_count),
                        ("stable_count", bank.stable_count),
                        ("unique_cell_count", bank.unique_count),
                        ("train_cells", len(bank.train)),
                        ("validation_cells", len(bank.validation)),
                        ("test_cells", len(bank.test)),
                        ("split_seed", config["goal_bank"]["split_seed"]),
                        ("cell_size_m", config["goal_bank"]["cell_size_m"])):
        if summary.get(key) != actual:
            raise ValueError(f"Reusable goal-bank {key} summary does not match its saved data.")
    if bank.unique_count < sum(expected_counts):
        raise ValueError("Reusable goal bank does not contain enough unique measured cells.")
    cell_splits = [set(pose.cell for pose in getattr(bank, name))
                   for name in ("train", "validation", "test")]
    if (len(cell_splits[0]) != expected_counts[0] or len(cell_splits[1]) != expected_counts[1]
            or len(cell_splits[2]) != expected_counts[2]
            or cell_splits[0] & cell_splits[1] or cell_splits[0] & cell_splits[2]
            or cell_splits[1] & cell_splits[2]):
        raise ValueError("Reusable goal-bank target cells are duplicated or overlap across splits.")
    for split in (bank.train, bank.validation, bank.test):
        for pose in split:
            if (pose.qpos.shape != (model.nq,) or pose.qvel.shape != (model.nv,)
                    or pose.ctrl.shape != (model.nu,) or pose.tcp_m.shape != (3,)
                    or np.any(pose.ctrl < 0.0) or np.any(pose.ctrl > float(config["action_limit_nm"]))
                    or not all(np.isfinite(value).all()
                               for value in (pose.qpos, pose.qvel, pose.ctrl, pose.tcp_m))):
                raise ValueError("Reusable goal bank contains an invalid measured pose.")
    return bank


def _prepare_run(config: dict, run_dir: Path, checkpoint: Path, results: Path,
                 reuse_goal_bank_path: Path | None = None):
    model, data, profile, profile_path, boundary = _profile_model(config)
    xml_text = modular_profile.generate_profile_xml(profile)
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
        "policy_action_limit_nm": float(config["action_limit_nm"]),
        "actuator_force_ceiling_nm": float(profile.max_motor_torque_nm),
        "observation_size": int(21 + (6 if config["observation"]["dual_imu"] else 0)),
    }
    config["action_contract"] = {
        "policy_range": [-1.0, 1.0],
        "motor_torque_range_nm": [0.0, float(config["action_limit_nm"])],
        "mapping": "linear; action -1 maps to 0 N m and +1 to action_limit_nm",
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
    config["code_revision"] = _git_revision(config.get("code_revision_override"))
    config["code_dirty"] = _git_dirty()
    config["source_tree_sha256"] = _source_tree_sha256()
    if reuse_goal_bank_path is None:
        bank = build_goal_bank(model, profile, config,
                               progress=lambda done, total, unique, rejected: print(
                                   f"goal bank {done}/{total}: {unique} stable cells, rejected={rejected}")
                               if done % max(1, total // 10) == 0 or done == total else None)
    else:
        bank = _load_reusable_bank(reuse_goal_bank_path, config, model)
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
    save_goal_bank(results / "goal_bank.npz", bank)
    config["goal_bank_artifact_sha256"] = _sha256(results / "goal_bank.npz")
    _write_json(run_dir / "resolved_config.json", config)
    _write_json(checkpoint / "resolved_config.json", config)
    return model, profile, bank


def _resolve_backend_devices(config: dict) -> tuple[str, torch.device, torch.device]:
    """Resolve policy and physics selections while preserving legacy auto behavior."""
    policy_device = torch.device(config["device"])
    requested_backend = config.get("physics_backend", "auto")
    requested_device = config.get("physics_device", "auto")
    if requested_backend == "auto":
        use_warp = (policy_device.type == "cuda" or requested_device == "cuda")
        requested_backend = "warp" if use_warp else "mujoco-cpu"
    if requested_backend not in ("mujoco-cpu", "warp"):
        raise ValueError("physics_backend must resolve to 'mujoco-cpu' or 'warp'.")

    if requested_device == "auto":
        physics_device = (policy_device if requested_backend == "warp"
                          else torch.device("cpu"))
    elif requested_device == "cpu":
        physics_device = torch.device("cpu")
    else:
        physics_device = torch.device(
            f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cuda")

    if requested_backend == "mujoco-cpu" and physics_device.type != "cpu":
        raise ValueError("The MuJoCo CPU backend requires physics_device='cpu'.")
    if requested_backend == "warp" and physics_device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("physics_device='cuda' was requested but CUDA is unavailable to PyTorch.")
        if physics_device.index is None:
            physics_device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if policy_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("device='cuda' was requested but CUDA is unavailable to PyTorch.")
    return requested_backend, policy_device, physics_device


def train(config: dict, *, bank_only: bool = False,
          reuse_goal_bank_path: Path | None = None) -> Path:
    validate_config(config)
    if _git_revision(config.get("code_revision_override")) is None:
        raise ValueError(
            "Training needs a recorded code revision; use a git worktree or pass --code-revision."
        )
    _seed_everything(int(config["seed"]), config["device"])
    torch.set_num_threads(int(config.get("torch_num_threads", 1)))
    requested_physics_backend, device, physics_device = _resolve_backend_devices(config)
    run_dir, checkpoint_dir, results_dir, tracking_dir = _run_directories(config)
    print(f"Run {config['run_id']} → {run_dir}")
    physics_model, profile, bank = _prepare_run(
        config, run_dir, checkpoint_dir, results_dir,
        reuse_goal_bank_path=reuse_goal_bank_path)
    if bank_only:
        _save_manifests(run_dir, config, final=False)
        print(f"Measured target bank written to {results_dir / 'goal_bank.npz'}")
        return run_dir
    if int(config["ppo"]["eval_episodes"]) != len(bank.validation):
        raise ValueError("ppo.eval_episodes must equal the number of measured validation cells.")

    warp_backend = None
    if requested_physics_backend == "warp":
        from robots.conti.warp_backend_contract import create_modular_backends

        profile_path = resolve_profile_path(config)
        boundary = int(config["observation"]["imu_boundary"])
        warp_device = str(physics_device)
        _cpu_backend, warp_backend = create_modular_backends(
            profile_path,
            worlds=int(config["num_envs"]),
            warp_device=warp_device,
            cuda_graph=physics_device.type == "cuda",
            policy_period_s=float(config["control_timestep_s"]),
            imu_boundary=boundary if config["observation"]["dual_imu"] else None,
        )
        if warp_backend.identity.xml_sha256 != config["snapshot_xml_sha256"]:
            raise ValueError("Warp backend XML identity does not match the saved run XML.")
        config["simulation_backend"] = {
            "name": warp_backend.backend_name,
            "physics_device": str(warp_backend.device),
            "policy_device": str(device),
            "worlds": int(warp_backend.worlds),
            "cuda_graph": bool(warp_backend.cuda_graph),
            "policy_period_s": float(config["control_timestep_s"]),
            "physics_substeps_per_action": int(warp_backend.substeps),
            "identity_sha256": warp_backend.identity.xml_sha256,
        }
        for destination in (run_dir / "resolved_config.json",
                            checkpoint_dir / "resolved_config.json"):
            _write_json(destination, config)
        vector_env = WarpTorchVectorEnv(
            warp_backend, warp_backend.model, warp_backend.profile, config, bank,
            count=int(config["num_envs"]), seed=int(config["seed"]), split="train",
            policy_device=device)
        obs = vector_env.reset()
        normalizer = TorchRunningNormalizer(vector_env.observation_size, device)
    else:
        config["simulation_backend"] = {
            "name": "mujoco-cpu-profile-step",
            "physics_device": str(physics_device),
            "policy_device": str(device),
            "worlds": int(config["num_envs"]),
            "cuda_graph": False,
        }
        for destination in (run_dir / "resolved_config.json",
                            checkpoint_dir / "resolved_config.json"):
            _write_json(destination, config)
        cpu_vector_env = ModularVectorEnv(
            physics_model, profile, config, bank,
            count=int(config["num_envs"]), seed=int(config["seed"]))
        vector_env = TorchPolicyVectorAdapter(cpu_vector_env, device)
        obs = vector_env.reset()
        normalizer = TorchRunningNormalizer(vector_env.observation_size, device)
    observation_size = vector_env.observation_size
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
    _save_policy(checkpoint_dir / "latest_policy.npz", model, normalizer,
                 config, observation_size)
    _write_metrics_csv(tracking_path, rows)
    jsonl_path.write_text("", encoding="utf-8")
    _save_manifests(run_dir, config, final=False)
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
        _save_policy(checkpoint_dir / "latest_policy.npz", model, normalizer,
                     config, observation_size)
        if transitions >= next_eval or transitions >= int(config["total_timesteps"]):
            validation_result, _ = _evaluate(
                model, normalizer, physics_model, profile, config, bank,
                "validation", device, seed=int(config["seed"]) + 40000)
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
            if best_key is None or key > best_key:
                best_key = key
                best_state = {name: tensor.detach().cpu().clone()
                              for name, tensor in model.state_dict().items()}
                best_normalizer = normalizer.state()
                _save_policy(checkpoint_dir / "policy.npz", model, normalizer,
                             config, observation_size)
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
        _save_manifests(run_dir, config, final=False)

    if best_state is None:
        validation_result, _ = _evaluate(
            model, normalizer, physics_model, profile, config, bank,
            "validation", device, seed=int(config["seed"]) + 40000)
        best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        best_normalizer = normalizer.state()
        _save_policy(checkpoint_dir / "policy.npz", model, normalizer, config, observation_size)
        validation_history.append({"transitions": transitions, **validation_result["metrics"]})
    model.load_state_dict(best_state, strict=True)
    normalizer.load_state(best_normalizer)
    test_result, replay = _evaluate(
        model, normalizer, physics_model, profile, config, bank, "test", device,
        seed=int(config["seed"]) + 90000, collect_replay=True)
    test_result["evaluation_backend"] = {
        "physics": "mujoco-cpu",
        "device": str(device),
        "purpose": "portable held-out reference evaluation",
    }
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
        "training_simulation_backend": config.get("simulation_backend"),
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


def evaluate_checkpoint(path: Path, *, device_override: str | None = None,
                        physics_backend_override: str | None = None,
                        physics_device_override: str | None = None,
                        output_dir: Path | None = None,
                        test_episode_limit: int | None = None) -> Path:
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
    if physics_backend_override is not None:
        config["physics_backend"] = physics_backend_override
    if physics_device_override is not None:
        config["physics_device"] = physics_device_override
    requested_physics_backend, device, physics_device = _resolve_backend_devices(config)
    _seed_everything(int(config["seed"]), config["device"])
    model, _, profile, profile_path, boundary = _profile_model(config)
    saved_xml = checkpoint_dir / "robot.xml"
    generated_xml = modular_profile.generate_profile_xml(profile)
    if hashlib.sha256(generated_xml.encode()).hexdigest() != _sha256(saved_xml):
        raise ValueError("Generated profile XML does not match checkpoint robot.xml.")
    bank = load_goal_bank(run_dir / "results" / "goal_bank.npz")
    if test_episode_limit is not None:
        if (type(test_episode_limit) is not int or test_episode_limit < 1
                or test_episode_limit > len(bank.test)):
            raise ValueError(f"test_episode_limit must be between 1 and {len(bank.test)}.")
        bank = GoalBank(
            train=bank.train,
            validation=bank.validation,
            test=bank.test[:test_episode_limit],
            candidate_count=bank.candidate_count,
            stable_count=bank.stable_count,
            unique_count=bank.unique_count,
            rejected=bank.rejected,
            build_time_s=bank.build_time_s,
        )
    env_override = None
    if requested_physics_backend == "warp":
        from robots.conti.warp_backend_contract import create_modular_backends

        _cpu_backend, backend = create_modular_backends(
            profile_path,
            worlds=1,
            warp_device=str(physics_device),
            cuda_graph=physics_device.type == "cuda",
            policy_period_s=float(config["control_timestep_s"]),
            imu_boundary=boundary if config["observation"]["dual_imu"] else None,
        )
        if backend.identity.xml_sha256 != _sha256(saved_xml):
            raise ValueError("Warp evaluation XML does not match the saved checkpoint XML.")
        vector_env = WarpTorchVectorEnv(
            backend, backend.model, backend.profile, config, bank,
            count=1, seed=int(config["seed"]), split="test", policy_device=device)
        env_override = _WarpScalarEvaluationEnv(vector_env)
        observation_size = vector_env.observation_size
    else:
        env = ModularTorchEnv(model, profile, config, bank,
                              seed=int(config["seed"]), split="test")
        observation_size = env.layout.size
    policy, normalizer = _load_policy(checkpoint_path, config, observation_size, device)
    test_result, replay = _evaluate(policy, normalizer, model, profile, config,
                                    bank, "test", device, int(config["seed"]) + 90000,
                                    collect_replay=True, env_override=env_override)
    test_result["evaluation_backend"] = {
        "physics": requested_physics_backend,
        "physics_device": str(physics_device),
        "policy_device": str(device),
        "device": str(device),
    }
    test_result["evaluation_test_episodes"] = len(bank.test)
    target_dir = (run_dir / "results") if output_dir is None else Path(output_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    _save_npz(target_dir / "replay.npz", replay)
    _write_json(target_dir / "final_eval.json", test_result)
    if output_dir is None:
        _save_manifests(run_dir, config, final=True)
    return target_dir


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None,
                        help="JSON config (default: robots/conti/modular_torch_config.json).")
    parser.add_argument("--total-timesteps", type=int, help="Exact total transitions across all environments.")
    parser.add_argument("--num-envs", type=int, help="Number of vectorized simulation worlds.")
    parser.add_argument("--n-steps", type=int, help="PPO rollout length per world.")
    parser.add_argument("--batch-size", type=int, help="PPO optimizer minibatch size.")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        help="Torch policy and optimizer device.")
    parser.add_argument("--physics-backend", choices=("auto", "mujoco-cpu", "warp"),
                        help="Select the physics backend independently of the policy device.")
    parser.add_argument("--physics-device", choices=("auto", "cpu", "cuda"),
                        help="Select the physics device independently of the policy device.")
    parser.add_argument("--code-revision",
                        help="Commit id to record when the remote source bundle has no .git metadata.")
    parser.add_argument("--smoke", action="store_true", help="Short pipeline check with a reduced measured goal bank.")
    parser.add_argument("--bank-only", action="store_true", help="Measure and save a goal bank without PPO training.")
    parser.add_argument("--reuse-bank", type=Path,
                        help="Reuse a checksum-bound results/goal_bank.npz from the same model/config.")
    parser.add_argument("--eval-only", type=Path, help="Evaluate a safe policy.npz against the saved held-out test bank.")
    parser.add_argument("--eval-output-dir", type=Path,
                        help="Write eval-only results here without changing the saved training run.")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.smoke and args.eval_only:
        parser.error("--smoke and --eval-only cannot be combined.")
    if args.eval_output_dir is not None and args.eval_only is None:
        parser.error("--eval-output-dir requires --eval-only.")
    if args.reuse_bank and (args.bank_only or args.smoke or args.eval_only):
        parser.error("--reuse-bank cannot be combined with --bank-only, --smoke, or --eval-only.")
    if args.smoke:
        config = _smoke_config(config)
    if (args.device == "cuda" and args.config is None and not args.smoke
            and not args.bank_only):
        # 1600 × 25 is 40,000 transitions per rollout and divides 10M exactly.
        config["num_envs"] = 1600
        config["ppo"].update(n_steps=25, batch_size=2000)
    if args.total_timesteps is not None:
        config["total_timesteps"] = args.total_timesteps
    if args.num_envs is not None:
        config["num_envs"] = args.num_envs
    if args.n_steps is not None:
        config["ppo"]["n_steps"] = args.n_steps
    if args.batch_size is not None:
        config["ppo"]["batch_size"] = args.batch_size
    if args.device is not None:
        config["device"] = args.device
    if args.physics_backend is not None:
        config["physics_backend"] = args.physics_backend
    if args.physics_device is not None:
        config["physics_device"] = args.physics_device
    if args.code_revision is not None:
        config["code_revision_override"] = _git_revision(args.code_revision)
    validate_config(config)
    if args.eval_only:
        results_dir = evaluate_checkpoint(
            args.eval_only, device_override=args.device,
            physics_backend_override=args.physics_backend,
            physics_device_override=args.physics_device,
            output_dir=args.eval_output_dir)
        print(f"Evaluation written to {results_dir}")
        return 0
    run_dir = train(config, bank_only=args.bank_only,
                    reuse_goal_bank_path=args.reuse_bank)
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
