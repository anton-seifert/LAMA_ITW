"""Measured-goal Gym environment and deterministic vector adapter for Torch PPO.

Every start and goal comes from a settled state of the same four-module model.
The actor sees motor-side signals, instrumented IMUs, and a world-frame target;
MuJoCo generalized coordinates and tendon state remain simulator-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
import time

import gymnasium as gym
import mujoco
import numpy as np

from robots.conti import modular_profile


@dataclass(frozen=True)
class MeasuredPose:
    """One stable, measured endpoint and its matching simulator state."""

    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    tcp_m: np.ndarray
    cell: tuple[int, int, int]


@dataclass(frozen=True)
class GoalBank:
    """Nonoverlapping measured target-cell splits with train starts."""

    train: tuple[MeasuredPose, ...]
    validation: tuple[MeasuredPose, ...]
    test: tuple[MeasuredPose, ...]
    candidate_count: int
    stable_count: int
    unique_count: int
    rejected: dict[str, int]
    build_time_s: float

    @property
    def starts(self) -> tuple[MeasuredPose, ...]:
        # Evaluation deliberately uses the same measured start distribution.
        return self.train


def _floor_contact(model, data, floor_id: int) -> bool:
    return any(contact.geom1 == floor_id or contact.geom2 == floor_id
               for contact in data.contact)


def bending_excess_radians(module_bend_deg, threshold_deg):
    """Return per-module bend above threshold in radians for CPU or Torch arrays."""
    try:
        import torch
    except ImportError:  # pragma: no cover - Torch is a project dependency
        torch = None
    if torch is not None and isinstance(module_bend_deg, torch.Tensor):
        threshold = torch.as_tensor(threshold_deg, dtype=module_bend_deg.dtype,
                                    device=module_bend_deg.device)
        return torch.relu(torch.deg2rad(module_bend_deg) - torch.deg2rad(threshold))
    return np.maximum(np.deg2rad(np.asarray(module_bend_deg, dtype=np.float64))
                      - np.deg2rad(np.asarray(threshold_deg, dtype=np.float64)), 0.0)


def action_to_motor_torque(actions, action_limit_nm: float, ctrlrange):
    """Apply the shared [-1, 1] policy-to-motor contract in N·m."""
    try:
        import torch
    except ImportError:  # pragma: no cover - Torch is a project dependency
        torch = None
    if torch is not None and isinstance(actions, torch.Tensor):
        if actions.dtype != torch.float32 or actions.ndim not in (1, 2):
            raise ValueError("Policy actions must be float32 vectors or batches.")
        limits = torch.as_tensor(ctrlrange, dtype=actions.dtype, device=actions.device)
        if actions.shape[-1] != limits.shape[0] or tuple(limits.shape[1:]) != (2,):
            raise ValueError("Policy actions and actuator limits have incompatible shapes.")
        if not bool(torch.isfinite(actions).all().item()):
            raise ValueError("Policy actions must be finite.")
        bounded = actions.clamp(-1.0, 1.0)
        torque = (bounded + 1.0) * (0.5 * float(action_limit_nm))
        return torch.maximum(torch.minimum(torque, limits[:, 1]), limits[:, 0]).contiguous()

    values = np.asarray(actions, dtype=np.float64)
    limits = np.asarray(ctrlrange, dtype=np.float64)
    if values.ndim not in (1, 2) or values.shape[-1] != limits.shape[0] or limits.shape[1:] != (2,):
        raise ValueError("Policy actions and actuator limits have incompatible shapes.")
    if not np.isfinite(values).all():
        raise ValueError("Policy actions must be finite.")
    torque = (np.clip(values, -1.0, 1.0) + 1.0) * (0.5 * float(action_limit_nm))
    return np.clip(torque, limits[:, 0], limits[:, 1])


def task_status(distance, previous_hold_steps, step_count, floor_crash, *,
                goal_radius_m: float, hold_steps_required: int,
                max_episode_steps: int):
    """Return shared reached/hold/success/timeout/termination signals."""
    try:
        import torch
    except ImportError:  # pragma: no cover - Torch is a project dependency
        torch = None
    if torch is not None and isinstance(distance, torch.Tensor):
        reached = distance <= float(goal_radius_m)
        hold_steps = torch.where(reached, previous_hold_steps + 1,
                                 torch.zeros_like(previous_hold_steps))
        success = (hold_steps >= int(hold_steps_required)) & ~floor_crash
        timeout = step_count >= int(max_episode_steps)
        terminated = success | floor_crash
        truncated = timeout & ~terminated
        return reached, hold_steps, success, timeout, terminated, truncated

    reached = np.asarray(distance) <= float(goal_radius_m)
    hold_steps = np.where(reached, np.asarray(previous_hold_steps) + 1, 0)
    success = (hold_steps >= int(hold_steps_required)) & ~np.asarray(floor_crash, dtype=bool)
    timeout = np.asarray(step_count) >= int(max_episode_steps)
    terminated = success | np.asarray(floor_crash, dtype=bool)
    truncated = timeout & ~terminated
    if np.ndim(distance) == 0:
        return (bool(reached), int(hold_steps), bool(success), bool(timeout),
                bool(terminated), bool(truncated))
    return reached, hold_steps, success, timeout, terminated, truncated


def reward_components(distance, previous_distance, reached, success, floor_crash,
                      truncated, module_bend_deg, torque, last_torque,
                      bend_threshold_deg, reward_config: dict):
    """Compute the shared named reward terms for NumPy or Torch task states."""
    try:
        import torch
    except ImportError:  # pragma: no cover - Torch is a project dependency
        torch = None
    if torch is not None and isinstance(distance, torch.Tensor):
        excess = bending_excess_radians(module_bend_deg, bend_threshold_deg)
        action_delta = torque - last_torque
        return {
            "distance": -float(reward_config["distance_weight"]) * distance,
            "progress": float(reward_config["progress_weight"]) * (previous_distance - distance),
            "in_range": float(reward_config["in_range_weight"]) * reached.float(),
            "success": float(reward_config["success_bonus"]) * success.float(),
            "bending": -float(reward_config["bending_weight"]) * torch.square(excess).sum(dim=-1),
            "action_delta": -float(reward_config["action_delta_weight"])
            * torch.square(action_delta).sum(dim=-1),
            "floor_crash": -float(reward_config["floor_crash_penalty"]) * floor_crash.float(),
            "timeout": -float(reward_config["timeout_penalty"]) * truncated.float(),
        }

    distance = float(distance)
    previous_distance = float(previous_distance)
    reached = bool(reached)
    success = bool(success)
    floor_crash = bool(floor_crash)
    truncated = bool(truncated)
    excess = bending_excess_radians(module_bend_deg, bend_threshold_deg)
    action_delta = np.asarray(torque, dtype=np.float64) - np.asarray(last_torque, dtype=np.float64)
    return {
        "distance": -float(reward_config["distance_weight"]) * distance,
        "progress": float(reward_config["progress_weight"]) * (previous_distance - distance),
        "in_range": float(reward_config["in_range_weight"]) if reached else 0.0,
        "success": float(reward_config["success_bonus"]) if success else 0.0,
        "bending": -float(reward_config["bending_weight"]) * float(excess @ excess),
        "action_delta": -float(reward_config["action_delta_weight"])
        * float(action_delta @ action_delta),
        "floor_crash": -float(reward_config["floor_crash_penalty"]) if floor_crash else 0.0,
        "timeout": -float(reward_config["timeout_penalty"]) if truncated else 0.0,
    }


def compose_actor_observation(motor_angle_relative, motor_velocity, motor_torque,
                              imu_sensors, target_world):
    """Join the shared motor, IMU, target observation fields in contract order."""
    fields = (motor_angle_relative, motor_velocity, motor_torque, imu_sensors, target_world)
    try:
        import torch
    except ImportError:  # pragma: no cover - Torch is a project dependency
        torch = None
    if torch is not None and any(isinstance(field, torch.Tensor) for field in fields):
        reference = next(field for field in fields if isinstance(field, torch.Tensor))
        tensors = [field if isinstance(field, torch.Tensor) else
                   torch.as_tensor(field, dtype=reference.dtype, device=reference.device)
                   for field in fields]
        if any(field.device != reference.device for field in tensors):
            raise ValueError("Actor observation fields must be on the same device.")
        return torch.cat(tensors, dim=-1)
    return np.concatenate([np.asarray(field) for field in fields], axis=-1)


def _settled_pose(model, data, profile, torque, bank_config) -> tuple[MeasuredPose | None, str]:
    """Settle one constant-torque pose and enforce the 100-ms quiet window."""
    dt = float(model.opt.timestep)
    timeout_steps = math.ceil(float(bank_config["settle_timeout_s"]) / dt)
    quiet_steps = math.ceil(float(bank_config["settle_window_s"]) / dt)
    tcp_speed_limit = float(bank_config["tcp_speed_limit_m_s"])
    hinge_limit = float(bank_config["hinge_speed_limit_rad_s"])
    slide_limit = float(bank_config["slide_speed_limit_m_s"])
    slides = model.jnt_type[model.dof_jntid] == mujoco.mjtJoint.mjJNT_SLIDE
    velocity_limits = np.where(slides, slide_limit, hinge_limit)
    tcp_id = model.site("tcp").id
    floor_id = model.geom("floor").id
    velocity = np.empty(6, dtype=np.float64)
    quiet_since = None
    for step_index in range(timeout_steps):
        modular_profile.step(model, data, profile, control=torque)
        modular_profile.apply_profile_forces(model, data, profile)
        mujoco.mj_forward(model, data)
        if data.warning.number.any() or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            return None, "warning_or_nonfinite"
        if _floor_contact(model, data, floor_id):
            return None, "floor_contact"
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE,
                                 tcp_id, velocity, 0)
        quiet = (np.linalg.norm(velocity[3:]) < tcp_speed_limit
                 and np.all(np.abs(data.qvel) < velocity_limits))
        if quiet:
            if quiet_since is None:
                quiet_since = step_index
            if step_index - quiet_since >= quiet_steps:
                tcp = np.asarray(data.site_xpos[tcp_id], dtype=np.float64).copy()
                return MeasuredPose(
                    np.asarray(data.qpos, dtype=np.float64).copy(),
                    np.asarray(data.qvel, dtype=np.float64).copy(),
                    np.asarray(torque, dtype=np.float64).copy(), tcp,
                    (0, 0, 0),
                ), "settled"
        else:
            quiet_since = None
    return None, "settle_timeout"


def build_goal_bank(model, profile, config: dict, *, progress=None) -> GoalBank:
    """Measure steady TCP endpoints, quantize cells, and split goals before PPO.

    Candidate torques are the Cartesian product of the configured values. A
    candidate is admitted only after the same TCP/per-DOF velocity window used
    by normal reset checks. Duplicate target cells are deduplicated before the
    seeded train/validation/test split.
    """
    bank_config = config["goal_bank"]
    levels = np.asarray(bank_config["torque_levels_nm"], dtype=np.float64)
    action_limit = float(config["action_limit_nm"])
    if np.any(levels > action_limit):
        raise ValueError("goal-bank torque levels exceed action_limit_nm.")
    if len(levels) != len(np.unique(levels)):
        raise ValueError("goal-bank torque levels must be unique.")
    cell_size = float(bank_config["cell_size_m"])
    requested = (int(bank_config["train_cells"]),
                 int(bank_config["validation_cells"]), int(bank_config["test_cells"]))
    candidates = list(product(levels.tolist(), repeat=model.nu))
    if not candidates:
        raise ValueError("The goal-bank candidate set is empty.")
    data = mujoco.MjData(model)
    unique: dict[tuple[int, int, int], MeasuredPose] = {}
    rejected: dict[str, int] = {}
    stable_count = 0
    started = time.perf_counter()
    for index, torque in enumerate(candidates):
        mujoco.mj_resetData(model, data)
        torque_array = np.asarray(torque, dtype=np.float64)
        data.ctrl[:] = torque_array
        pose, reason = _settled_pose(model, data, profile, torque_array, bank_config)
        if pose is None:
            rejected[reason] = rejected.get(reason, 0) + 1
        else:
            stable_count += 1
            cell = tuple(np.floor(pose.tcp_m / cell_size + 0.5).astype(np.int64).tolist())
            if cell not in unique:
                unique[cell] = MeasuredPose(pose.qpos, pose.qvel, pose.ctrl, pose.tcp_m, cell)
        if progress is not None:
            progress(index + 1, len(candidates), len(unique), rejected.copy())

    if len(unique) < sum(requested):
        raise RuntimeError(
            "Insufficient stable, unique measured goal cells: "
            f"requested train/validation/test={requested}, available={len(unique)}, "
            f"stable_candidates={stable_count}; "
            f"rejected={rejected}. Increase candidate levels or adjust the measured-cell size."
        )
    all_cells = list(unique)
    rng = np.random.default_rng(int(bank_config["split_seed"]))
    order = rng.permutation(len(all_cells))
    train_count, validation_count, test_count = requested
    train_cells = [all_cells[index] for index in order[:train_count]]
    validation_cells = [all_cells[index] for index in order[train_count:train_count + validation_count]]
    test_cells = [all_cells[index] for index in order[train_count + validation_count:
                                                     train_count + validation_count + test_count]]
    train = tuple(unique[cell] for cell in train_cells)
    validation = tuple(unique[cell] for cell in validation_cells)
    test = tuple(unique[cell] for cell in test_cells)
    sets = [set(train_cells), set(validation_cells), set(test_cells)]
    if (sets[0] & sets[1]) or (sets[0] & sets[2]) or (sets[1] & sets[2]):
        raise RuntimeError("Measured target-cell split contains a duplicate cell.")
    return GoalBank(train, validation, test, len(candidates),
                    stable_count, len(unique), rejected,
                    time.perf_counter() - started)


def save_goal_bank(path, bank: GoalBank) -> None:
    """Write portable numeric arrays only; loading never enables pickle."""
    values = {
        "candidate_count": np.asarray(bank.candidate_count, dtype=np.int64),
        "stable_count": np.asarray(bank.stable_count, dtype=np.int64),
        "unique_count": np.asarray(bank.unique_count, dtype=np.int64),
        "build_time_s": np.asarray(bank.build_time_s, dtype=np.float64),
        "rejected_names": np.asarray(sorted(bank.rejected), dtype="U32"),
        "rejected_counts": np.asarray([bank.rejected[key] for key in sorted(bank.rejected)], dtype=np.int64),
    }
    for split_name in ("train", "validation", "test"):
        poses = getattr(bank, split_name)
        values[f"{split_name}_qpos"] = np.stack([pose.qpos for pose in poses]).astype(np.float64)
        values[f"{split_name}_qvel"] = np.stack([pose.qvel for pose in poses]).astype(np.float64)
        values[f"{split_name}_ctrl"] = np.stack([pose.ctrl for pose in poses]).astype(np.float64)
        values[f"{split_name}_tcp_m"] = np.stack([pose.tcp_m for pose in poses]).astype(np.float64)
        values[f"{split_name}_cell"] = np.asarray([pose.cell for pose in poses], dtype=np.int64)
    _write_safe_npz(path, values)


def load_goal_bank(path) -> GoalBank:
    """Load a previously measured, non-pickle target bank."""
    with np.load(path, allow_pickle=False) as archive:
        def poses_for(name):
            return tuple(MeasuredPose(q.copy(), v.copy(), c.copy(), tcp.copy(), tuple(cell.tolist()))
                         for q, v, c, tcp, cell in zip(
                             archive[f"{name}_qpos"], archive[f"{name}_qvel"],
                             archive[f"{name}_ctrl"], archive[f"{name}_tcp_m"],
                             archive[f"{name}_cell"], strict=True))

        rejected = dict(zip(archive["rejected_names"].tolist(),
                            archive["rejected_counts"].tolist(), strict=True))
        return GoalBank(poses_for("train"), poses_for("validation"), poses_for("test"),
                        int(archive["candidate_count"]), int(archive["stable_count"]),
                        int(archive["unique_count"]), rejected, float(archive["build_time_s"]))


def _write_safe_npz(path, arrays: dict[str, np.ndarray]) -> None:
    path = str(path)
    for key, value in arrays.items():
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise TypeError(f"Refusing object array {key!r} in a portable NPZ.")
    with open(path, "wb") as stream:
        np.savez_compressed(stream, **arrays)


class ObservationLayout:
    """Flat float32 actor layout, refreshed after the 10-ms control period.

    Channel order is four motor-side actuator angles relative to the XML home
    pose [rad], four actuator velocities [rad/s], four applied motor torques
    [N m], then local TCP accelerometer XYZ [m/s²] and gyro XYZ [rad/s]. Dual
    IMU appends the same six local channels from the configured internal module
    boundary. The last three values are target XYZ in the world frame [m].
    Simulator qpos/qvel, tendon state, and TCP truth never enter actor inputs.
    """

    def __init__(self, model, dual_imu: bool):
        by_site: dict[int, dict[int, int]] = {}
        kinds = (mujoco.mjtSensor.mjSENS_ACCELEROMETER, mujoco.mjtSensor.mjSENS_GYRO)
        for sensor_id, kind in enumerate(model.sensor_type):
            if kind in kinds:
                site_id = int(model.sensor_objid[sensor_id])
                channels = by_site.setdefault(site_id, {})
                if kind in channels:
                    raise ValueError(f"Duplicate IMU channel at site {model.site(site_id).name!r}.")
                channels[kind] = int(model.sensor_adr[sensor_id])
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        if len(by_site.get(tcp_id, {})) != 2:
            raise ValueError("The TCP site requires an accelerometer and gyro.")
        sites = [tcp_id]
        if dual_imu:
            extra = [site for site, channels in by_site.items() if site != tcp_id and len(channels) == 2]
            if len(extra) != 1:
                raise ValueError("Dual IMU requires exactly one additional accelerometer/gyro site.")
            sites.append(extra[0])
        self.sensor_indices = np.asarray([
            by_site[site][kind] + axis for site in sites for kind in kinds for axis in range(3)
        ], dtype=np.int64)
        self.sensor_types = np.asarray([
            "accel" if kind == mujoco.mjtSensor.mjSENS_ACCELEROMETER else "gyro"
            for site in sites for kind in kinds for _axis in range(3)
        ], dtype="U5")
        reference = mujoco.MjData(model)
        mujoco.mj_forward(model, reference)
        self.home_angles_rad = np.asarray(reference.actuator_length, dtype=np.float64).copy()
        if model.nu != 4:
            raise ValueError(f"Modular actor requires 4 motors; model has {model.nu}.")
        self.size = 3 * model.nu + len(self.sensor_indices) + 3

    def read(self, data, target_m, action, rng, sensor_dr, sensor_bias, sensor_gain):
        motor_angle_relative = data.actuator_length - self.home_angles_rad
        motor_velocity = data.actuator_velocity
        motor_torque = data.ctrl
        sensors = np.asarray(data.sensordata[self.sensor_indices], dtype=np.float64).copy()
        for kind in ("accel", "gyro"):
            mask = self.sensor_types == kind
            noise = float(sensor_dr.get(f"{kind}_noise_std", 0.0))
            sensors[mask] = (sensors[mask] * sensor_gain[mask] + sensor_bias[mask]
                             + rng.normal(0.0, noise, size=int(mask.sum())))
        obs = compose_actor_observation(
            motor_angle_relative, motor_velocity, motor_torque, sensors,
            np.asarray(target_m, dtype=np.float64),
        ).astype(np.float64, copy=False)
        if obs.shape != (self.size,) or not np.isfinite(obs).all():
            raise FloatingPointError("The modular actor observation is non-finite or has the wrong shape.")
        return obs.astype(np.float32)


class ModularTorchEnv(gym.Env):
    """One settled-start goal-reaching episode using the glass profile."""

    metadata = {"render_modes": []}

    def __init__(self, model, profile, config: dict, bank: GoalBank, *, seed: int, split="train"):
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation, or test.")
        self.model = model
        self.profile = profile
        self.config = config
        self.bank = bank
        self.split = split
        self.rng = np.random.default_rng(seed)
        self.data = mujoco.MjData(model)
        self.layout = ObservationLayout(model, bool(config["observation"]["dual_imu"]))
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(model.nu,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(self.layout.size,), dtype=np.float32)
        self.max_steps = int(config["max_episode_steps"])
        self.goal_radius_m = float(config["goal_radius_m"])
        self.hold_steps_required = int(config["hold_steps"])
        self.action_limit_nm = float(config["action_limit_nm"])
        if self.action_limit_nm > float(profile.operating_limit_nm):
            raise ValueError("action_limit_nm exceeds the profile operating limit.")
        self.floor_id = model.geom("floor").id
        self.tcp_id = model.site("tcp").id
        self._split_poses = getattr(bank, split)
        self._starts = bank.starts
        minimum_distance = float(config["goal_bank"]["minimum_goal_start_distance_m"])
        self._valid_starts = []
        for goal in self._split_poses:
            indices = [index for index, start in enumerate(self._starts)
                       if np.linalg.norm(goal.tcp_m - start.tcp_m) >= minimum_distance]
            if not indices:
                raise ValueError(
                    f"Measured {split} goal cell {goal.cell} has no matched start at least "
                    f"{minimum_distance:g} m away. Adjust the bank or minimum distance."
                )
            self._valid_starts.append(np.asarray(indices, dtype=np.int64))
        self._steps = 0
        self._hold_steps = 0
        self._return = 0.0
        self._last_action = np.zeros(model.nu, dtype=np.float32)
        self._previous_distance = 0.0
        self._sensor_bias = np.zeros(len(self.layout.sensor_indices), dtype=np.float64)
        self._sensor_gain = np.ones(len(self.layout.sensor_indices), dtype=np.float64)
        self.target_m = np.zeros(3, dtype=np.float64)
        self.start_index = 0
        self.target_index = 0

    def _select_indices(self, options):
        if options is not None and ("start_index" in options or "target_index" in options):
            goal_index = int(options.get("target_index", 0))
            start_index = int(options.get("start_index", 0))
            if not 0 <= goal_index < len(self._split_poses):
                raise ValueError("target_index is outside the configured goal split.")
            if start_index not in self._valid_starts[goal_index].tolist():
                raise ValueError("start_index is not a valid matched start for target_index.")
            return start_index, goal_index
        goal_index = int(self.rng.integers(len(self._split_poses)))
        starts = self._valid_starts[goal_index]
        return int(starts[self.rng.integers(len(starts))]), goal_index

    def _move_target_marker(self):
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
        if body_id >= 0:
            mocap_id = int(self.model.body_mocapid[body_id])
            if mocap_id >= 0:
                self.data.mocap_pos[mocap_id] = self.target_m

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.start_index, self.target_index = self._select_indices(options)
        start = self._starts[self.start_index]
        goal = self._split_poses[self.target_index]
        self.target_m = goal.tcp_m.copy()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = start.qpos
        self.data.qvel[:] = start.qvel
        self.data.ctrl[:] = start.ctrl
        self.data.time = 0.0
        self.data.qfrc_applied[:] = 0.0
        self._move_target_marker()
        modular_profile.apply_profile_forces(self.model, self.data, self.profile)
        mujoco.mj_forward(self.model, self.data)
        self._steps = 0
        self._hold_steps = 0
        self._return = 0.0
        self._last_action = np.zeros(self.model.nu, dtype=np.float32)
        self._previous_distance = float(np.linalg.norm(self.data.site_xpos[self.tcp_id] - self.target_m))
        sensor_dr = self.config["observation"]["sensor_dr"]
        bias = np.zeros(len(self.layout.sensor_indices), dtype=np.float64)
        gain = np.ones(len(self.layout.sensor_indices), dtype=np.float64)
        accel_mask = self.layout.sensor_types == "accel"
        gyro_mask = self.layout.sensor_types == "gyro"
        bias[accel_mask] = self.rng.normal(
            0, float(sensor_dr.get("accelerometer_bias_std", 0)), int(accel_mask.sum()))
        bias[gyro_mask] = self.rng.normal(
            0, float(sensor_dr.get("gyro_bias_std", 0)), int(gyro_mask.sum()))
        gain[:] = self.rng.normal(1, float(sensor_dr.get("gain_std", 0)), len(gain))
        self._sensor_bias = bias
        self._sensor_gain = gain
        self._last_torque = start.ctrl.copy()
        obs = self.layout.read(self.data, self.target_m, self._last_action,
                               self.rng, sensor_dr, self._sensor_bias, self._sensor_gain)
        info = {
            "split": self.split,
            "start_index": self.start_index,
            "target_index": self.target_index,
            "start_cell": list(start.cell),
            "target_cell": list(goal.cell),
            "start_tcp_m": start.tcp_m.copy(),
            "target_m": self.target_m.copy(),
            "start_torque_nm": start.ctrl.copy(),
            "initial_distance_m": self._previous_distance,
            "reset_is_measured_settled_state": True,
        }
        return obs, info

    def _observe(self):
        sensor_dr = self.config["observation"]["sensor_dr"]
        return self.layout.read(self.data, self.target_m, self._last_action,
                                self.rng, sensor_dr, self._sensor_bias, self._sensor_gain)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.model.nu,) or not np.isfinite(action).all():
            raise ValueError("Action must be four finite values in [-1, 1].")
        action = np.clip(action, -1.0, 1.0)
        torque = action_to_motor_torque(
            action, self.action_limit_nm, self.model.actuator_ctrlrange)
        self._steps += 1
        modular_profile.step(
            self.model, self.data, self.profile, nstep=self.frame_skip, control=torque)
        modular_profile.apply_profile_forces(self.model, self.data, self.profile)
        mujoco.mj_forward(self.model, self.data)
        if self.data.warning.number.any() or not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError(f"MuJoCo warning or nonfinite state at control step {self._steps}.")
        tcp = np.asarray(self.data.site_xpos[self.tcp_id], dtype=np.float64).copy()
        distance = float(np.linalg.norm(tcp - self.target_m))
        floor_crash = _floor_contact(self.model, self.data, self.floor_id)
        reached, self._hold_steps, success, timeout, terminated, truncated = task_status(
            distance, self._hold_steps, self._steps, floor_crash,
            goal_radius_m=self.goal_radius_m,
            hold_steps_required=self.hold_steps_required,
            max_episode_steps=self.max_steps,
        )
        angles_deg = np.asarray(
            modular_profile.snapshot(self.model, self.data, self.profile)["module_bend_deg"],
            dtype=float)
        thresholds = self.profile.module_values("bend_reward_threshold_deg")
        components = reward_components(
            distance, self._previous_distance, reached, success, floor_crash,
            truncated, angles_deg, torque, self._last_torque, thresholds,
            self.config["reward"],
        )
        reward = float(sum(components.values()))
        self._previous_distance = distance
        self._last_torque = torque.copy()
        self._last_action = action.copy()
        self._return += reward
        terminated = bool(terminated)
        truncated = bool(truncated)
        info = {
            "split": self.split,
            "start_index": self.start_index,
            "target_index": self.target_index,
            "start_cell": list(self._starts[self.start_index].cell),
            "target_cell": list(self._split_poses[self.target_index].cell),
            "target_m": self.target_m.copy(),
            "tcp_m": tcp,
            "distance_m": distance,
            "module_bend_deg": angles_deg,
            "floor_crash": bool(floor_crash),
            "is_success": bool(success),
            "hold_steps": int(self._hold_steps),
            "steps": int(self._steps),
            "motor_torque_nm": np.asarray(torque, dtype=np.float64).copy(),
            "effort_nm2_step_sum": float(np.sum(np.square(torque))),
            "reward_components": components.copy(),
            "episode_return": float(self._return),
        }
        obs = self._observe()
        if not np.isfinite(reward) or not np.isfinite(obs).all():
            raise FloatingPointError("The modular environment returned a nonfinite reward or observation.")
        return obs, reward, terminated, truncated, info

    @property
    def frame_skip(self) -> int:
        return modular_profile.control_substeps(
            self.model, float(self.config["control_timestep_s"]))


class ModularVectorEnv:
    """Small deterministic vector adapter with terminal snapshots before auto-reset."""

    def __init__(self, model, profile, config: dict, bank: GoalBank, *, count: int, seed: int):
        if type(count) is not int or count < 1:
            raise ValueError("Vector environment count must be a positive integer.")
        child_seeds = np.random.SeedSequence(seed).spawn(count)
        self.envs = [ModularTorchEnv(model, profile, config, bank,
                                     seed=int(child.generate_state(1, dtype=np.uint32)[0]))
                     for child in child_seeds]
        self.num_envs = count
        self.observation_size = self.envs[0].layout.size
        self.action_size = model.nu

    def reset(self):
        rows = [env.reset()[0] for env in self.envs]
        return np.stack(rows).astype(np.float32)

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.num_envs, self.action_size):
            raise ValueError("Vector action batch has the wrong shape.")
        observations = []
        rewards = np.empty(self.num_envs, dtype=np.float32)
        terminated = np.zeros(self.num_envs, dtype=np.bool_)
        truncated = np.zeros(self.num_envs, dtype=np.bool_)
        infos = []
        for index, env in enumerate(self.envs):
            obs, reward, done, timeout, info = env.step(actions[index])
            rewards[index] = reward
            terminated[index] = done
            truncated[index] = timeout
            if done or timeout:
                info["terminal_observation"] = obs.copy()
                info["terminal_terminated"] = bool(done)
                info["terminal_truncated"] = bool(timeout)
                obs, reset_info = env.reset()
                info["reset_info"] = reset_info
            observations.append(obs)
            infos.append(info)
        return (np.stack(observations).astype(np.float32), rewards,
                terminated, truncated, infos)


class TorchPolicyVectorAdapter:
    """Expose the CPU reference vector task through the Torch rollout contract."""

    is_torch = True

    def __init__(self, vector_env: ModularVectorEnv, policy_device):
        import torch

        self.vector_env = vector_env
        self.device = torch.device(policy_device)
        self.num_envs = vector_env.num_envs
        self.observation_size = vector_env.observation_size
        self.action_size = vector_env.action_size

    def _tensor(self, values):
        import torch

        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    def reset(self):
        return self._tensor(self.vector_env.reset())

    def step_torch(self, actions):
        import torch

        if (not isinstance(actions, torch.Tensor) or actions.dtype != torch.float32
                or tuple(actions.shape) != (self.num_envs, self.action_size)
                or actions.device != self.device):
            raise ValueError("CPU vector actions must be float32 on the policy device with the configured batch shape.")
        if not bool(torch.isfinite(actions).all().item()):
            raise ValueError("CPU vector actions must be finite.")
        next_obs, rewards, terminated, truncated, infos = self.vector_env.step(
            actions.detach().cpu().numpy())
        terminal_obs = np.stack([
            np.asarray(info.get("terminal_observation", observation), dtype=np.float32)
            for info, observation in zip(infos, next_obs, strict=True)
        ])
        return (
            self._tensor(next_obs), self._tensor(rewards),
            torch.as_tensor(terminated, dtype=torch.bool, device=self.device),
            torch.as_tensor(truncated, dtype=torch.bool, device=self.device),
            infos, self._tensor(terminal_obs),
        )


class WarpTorchVectorEnv:
    """Torch-resident vector task adapter around the batched MuJoCo-Warp backend.

    Physics and task state stay on the backend device. Rollout-facing tensors
    are returned on the independent policy device. Only sparse completed-
    episode records are copied to the host for human-readable metrics.
    """

    is_torch = True

    def __init__(self, backend, model, profile, config: dict, bank: GoalBank,
                 *, count: int, seed: int, split: str = "train",
                 policy_device=None):
        import torch

        if split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation, or test.")
        if type(count) is not int or count < 1 or count != backend.worlds:
            raise ValueError("Warp vector count must equal the backend world count.")
        self.backend = backend
        self.model = model
        self.profile = profile
        self.config = config
        self.bank = bank
        self.split = split
        self.num_envs = count
        self.device = torch.device(backend.device)
        selected_policy_device = torch.device(policy_device or config.get("device", "cpu"))
        if selected_policy_device.type == "cuda" and selected_policy_device.index is None:
            selected_policy_device = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.policy_device = selected_policy_device
        self.layout = ObservationLayout(model, bool(config["observation"]["dual_imu"]))
        self.observation_size = self.layout.size
        self.action_size = int(model.nu)
        self.max_steps = int(config["max_episode_steps"])
        self.hold_steps_required = int(config["hold_steps"])
        self.goal_radius_m = float(config["goal_radius_m"])
        self.action_limit_nm = float(config["action_limit_nm"])
        if self.action_limit_nm > float(profile.operating_limit_nm):
            raise ValueError("action_limit_nm exceeds the profile operating limit.")
        self.tcp_id = model.site("tcp").id
        self.floor_id = model.geom("floor").id
        self._split_poses = getattr(bank, split)
        self._starts = bank.starts
        if not self._split_poses or not self._starts:
            raise ValueError("The selected measured goal split and start bank must be nonempty.")

        minimum_distance = float(config["goal_bank"]["minimum_goal_start_distance_m"])
        self._valid_starts = []
        for goal in self._split_poses:
            valid = [index for index, start in enumerate(self._starts)
                     if np.linalg.norm(goal.tcp_m - start.tcp_m) >= minimum_distance]
            if not valid:
                raise ValueError(
                    f"Measured {split} goal cell {goal.cell} has no matched start at least "
                    f"{minimum_distance:g} m away. Adjust the bank or minimum distance."
                )
            self._valid_starts.append(np.asarray(valid, dtype=np.int64))

        child_seeds = np.random.SeedSequence(seed).spawn(count)
        self._rngs = [np.random.default_rng(child) for child in child_seeds]
        self._noise_rng = torch.Generator(device=self.device)
        self._noise_rng.manual_seed(int(seed) ^ 0x5EED5EED)
        self.views = backend.torch_state_views()
        self._home = torch.as_tensor(self.layout.home_angles_rad, dtype=torch.float32,
                                     device=self.device)
        self._sensor_indices = torch.as_tensor(self.layout.sensor_indices, dtype=torch.long,
                                               device=self.device)
        sensor_dr = config["observation"]["sensor_dr"]
        noise = [float(sensor_dr.get("accelerometer_noise_std", 0.0))] * 3
        noise += [float(sensor_dr.get("gyro_noise_std", 0.0))] * 3
        if config["observation"]["dual_imu"]:
            noise += [float(sensor_dr.get("accelerometer_noise_std", 0.0))] * 3
            noise += [float(sensor_dr.get("gyro_noise_std", 0.0))] * 3
        self._sensor_noise_std = torch.as_tensor(noise, dtype=torch.float32, device=self.device)
        sensor_count = len(self.layout.sensor_indices)
        self._sensor_bias = torch.zeros((count, sensor_count), dtype=torch.float32, device=self.device)
        self._sensor_gain = torch.ones((count, sensor_count), dtype=torch.float32, device=self.device)
        self._steps = torch.zeros(count, dtype=torch.int64, device=self.device)
        self._hold_steps = torch.zeros_like(self._steps)
        self._episode_return = torch.zeros(count, dtype=torch.float32, device=self.device)
        self._previous_distance = torch.zeros(count, dtype=torch.float32, device=self.device)
        self._last_torque = self.views["ctrl"].clone()
        self._start_indices = np.zeros(count, dtype=np.int64)
        self._target_indices = np.zeros(count, dtype=np.int64)
        self._target_cells = [None] * count
        self._start_cells = [None] * count
        self._reset_indices(np.arange(count, dtype=np.int64))

    def _select_pair(self, world: int) -> tuple[int, int]:
        rng = self._rngs[world]
        target_index = int(rng.integers(len(self._split_poses)))
        choices = self._valid_starts[target_index]
        start_index = int(choices[int(rng.integers(len(choices)))])
        return start_index, target_index

    def _reset_indices(self, indices: np.ndarray,
                       pair_indices: dict[int, tuple[int, int]] | None = None) -> None:
        import torch

        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        if not len(indices):
            return
        if np.any(indices < 0) or np.any(indices >= self.num_envs):
            raise IndexError("Warp vector reset index is out of range.")
        qpos = torch.zeros((self.num_envs, self.model.nq), dtype=torch.float32,
                           device=self.device)
        qvel = torch.zeros((self.num_envs, self.model.nv), dtype=torch.float32,
                           device=self.device)
        ctrl = torch.zeros((self.num_envs, self.model.nu), dtype=torch.float32,
                          device=self.device)
        target = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        starts = []
        goals = []
        for world in indices.tolist():
            if pair_indices is not None and world in pair_indices:
                start_index, target_index = pair_indices[world]
                if (type(start_index) is not int or type(target_index) is not int
                        or not 0 <= target_index < len(self._split_poses)
                        or start_index not in self._valid_starts[target_index]):
                    raise ValueError("The requested Warp reset pair is not valid for this split.")
            else:
                start_index, target_index = self._select_pair(world)
            start = self._starts[start_index]
            goal = self._split_poses[target_index]
            starts.append(start)
            goals.append(goal)
            self._start_indices[world] = start_index
            self._target_indices[world] = target_index
            self._start_cells[world] = start.cell
            self._target_cells[world] = goal.cell
        qpos[indices] = torch.as_tensor(np.stack([pose.qpos for pose in starts]),
                                        dtype=torch.float32, device=self.device)
        qvel[indices] = torch.as_tensor(np.stack([pose.qvel for pose in starts]),
                                        dtype=torch.float32, device=self.device)
        ctrl[indices] = torch.as_tensor(np.stack([pose.ctrl for pose in starts]),
                                        dtype=torch.float32, device=self.device)
        target[indices] = torch.as_tensor(np.stack([pose.tcp_m for pose in goals]),
                                          dtype=torch.float32, device=self.device)
        mask[indices] = True
        self.views = self.backend.set_world_states(mask, qpos, qvel, ctrl, target)
        self._steps[indices] = 0
        self._hold_steps[indices] = 0
        self._episode_return[indices] = 0.0
        self._last_torque[indices] = ctrl[indices]
        tcp = self.views["site_xpos"][:, self.tcp_id, :]
        self._previous_distance[indices] = torch.linalg.vector_norm(
            tcp[indices] - self.views["target_xyz"][indices], dim=1)

        dr = self.config["observation"]["sensor_dr"]
        bias_mask = self.layout.sensor_types
        bias = np.zeros((len(indices), len(self.layout.sensor_indices)), dtype=np.float32)
        gain = np.ones_like(bias)
        for row, world in enumerate(indices.tolist()):
            rng = self._rngs[world]
            for kind, field in (("accel", "accelerometer_bias_std"), ("gyro", "gyro_bias_std")):
                selected = bias_mask == kind
                bias[row, selected] = rng.normal(0.0, float(dr.get(field, 0.0)), int(selected.sum()))
            gain[row] = rng.normal(1.0, float(dr.get("gain_std", 0.0)), gain.shape[1])
        self._sensor_bias[indices] = torch.as_tensor(bias, dtype=torch.float32, device=self.device)
        self._sensor_gain[indices] = torch.as_tensor(gain, dtype=torch.float32, device=self.device)

    def reset(self):
        """Return current actor observations; constructor already reset all worlds."""
        return self._observe()

    def reset_pair(self, start_index: int, target_index: int, *,
                   world: int = 0, seed: int | None = None):
        """Reset one world to a measured start/goal pair for deterministic evaluation."""
        if type(world) is not int or not 0 <= world < self.num_envs:
            raise IndexError("Warp vector reset world is out of range.")
        if seed is not None:
            if type(seed) is not int or seed < 0:
                raise ValueError("Warp reset seed must be a non-negative integer.")
            self._rngs[world] = np.random.default_rng(seed)
            if self.num_envs == 1:
                self._noise_rng.manual_seed(int(seed) ^ 0x5EED5EED)
        self._reset_indices(np.asarray([world], dtype=np.int64),
                            pair_indices={world: (start_index, target_index)})
        return self._observe()[world]

    def _observe(self):
        import torch

        sensors = self.views["sensordata"].index_select(1, self._sensor_indices)
        sensors = sensors * self._sensor_gain + self._sensor_bias
        if bool(torch.any(self._sensor_noise_std != 0.0)):
            noise = torch.randn(sensors.shape, dtype=torch.float32, device=self.device,
                                generator=self._noise_rng)
            sensors = sensors + noise * self._sensor_noise_std
        obs = compose_actor_observation(
            self.views["actuator_length"] - self._home,
            self.views["actuator_velocity"], self.views["ctrl"],
            sensors, self.views["target_xyz"],
        )
        if tuple(obs.shape) != (self.num_envs, self.observation_size):
            raise RuntimeError("Warp actor observation layout has the wrong shape.")
        return obs if obs.device == self.policy_device else obs.to(self.policy_device)

    def step_torch(self, actions):
        """Apply one 10-ms vector action and auto-reset completed worlds."""
        import torch

        if not isinstance(actions, torch.Tensor) or actions.dtype != torch.float32:
            raise TypeError("Warp vector actions must be float32 Torch tensors.")
        if (tuple(actions.shape) != (self.num_envs, self.action_size)
                or actions.device != self.policy_device):
            raise ValueError("Warp vector actions have the wrong shape or policy device.")
        if not bool(torch.isfinite(actions).all().item()):
            raise ValueError("Warp vector actions must be finite.")
        physics_actions = actions.to(self.device)
        torque = action_to_motor_torque(
            physics_actions, self.action_limit_nm, self.model.actuator_ctrlrange)
        last_torque = self._last_torque.clone()
        self.views = self.backend.step_policy_torch(torque)
        self._steps += 1

        tcp = self.views["site_xpos"][:, self.tcp_id, :]
        target = self.views["target_xyz"]
        distance = torch.linalg.vector_norm(tcp - target, dim=1)
        floor = self.backend.floor_contact_mask(self.floor_id)
        reached, self._hold_steps, success, timeout, terminated, truncated = task_status(
            distance, self._hold_steps, self._steps, floor,
            goal_radius_m=self.goal_radius_m,
            hold_steps_required=self.hold_steps_required,
            max_episode_steps=self.max_steps,
        )

        site_matrices = self.views["site_xmat"].reshape(
            self.num_envs, self.model.nsite, 3, 3)
        boundary_ids = tuple(self.profile._boundary_sites)
        z_axes = site_matrices[:, boundary_ids, :, 2]
        cosine = torch.sum(z_axes[:, :-1] * z_axes[:, 1:], dim=-1).clamp(-1.0, 1.0)
        bend_deg = torch.acos(cosine) * (180.0 / math.pi)
        thresholds = getattr(self.profile, "module_values", None)
        if thresholds is not None:
            bend_threshold = torch.as_tensor(
                self.profile.module_values("bend_reward_threshold_deg"),
                dtype=torch.float32, device=self.device)
        else:
            bend_threshold = torch.full((bend_deg.shape[1],),
                                        float(self.profile.bend_reward_threshold_deg),
                                        dtype=torch.float32, device=self.device)
        components = reward_components(
            distance, self._previous_distance, reached, success, floor, truncated,
            bend_deg, torque, last_torque, bend_threshold, self.config["reward"],
        )
        reward = torch.stack(tuple(components.values()), dim=0).sum(dim=0)
        self._episode_return += reward
        self._previous_distance = distance
        self._last_torque = torque
        self.last_step = {
            "distance_m": distance,
            "tcp_m": tcp,
            "target_m": target,
            "module_bend_deg": bend_deg,
            "motor_torque_nm": torque,
            "reward_components": components,
        }
        terminal_observations = self._observe()

        infos = [{} for _ in range(self.num_envs)]
        done_indices = torch.nonzero(terminated | truncated, as_tuple=False).reshape(-1)
        if done_indices.numel():
            ids = done_indices.detach().cpu().tolist()
            metric_matrix = torch.stack((distance, self._episode_return,
                                         torch.sum(torch.square(torque), dim=1),
                                         bend_deg.max(dim=1).values,
                                         self._hold_steps.float(), self._steps.float()), dim=1)
            metric_rows = metric_matrix[done_indices].detach().cpu().numpy()
            component_rows = torch.stack(tuple(components.values()), dim=1)[done_indices].detach().cpu().numpy()
            for row, world in enumerate(ids):
                infos[world] = {
                    "split": self.split,
                    "start_index": int(self._start_indices[world]),
                    "target_index": int(self._target_indices[world]),
                    "start_cell": list(self._start_cells[world]),
                    "target_cell": list(self._target_cells[world]),
                    "target_m": target[world].detach().cpu().numpy().copy(),
                    "tcp_m": tcp[world].detach().cpu().numpy().copy(),
                    "distance_m": float(metric_rows[row, 0]),
                    "module_bend_deg": bend_deg[world].detach().cpu().numpy().copy(),
                    "floor_crash": bool(floor[world].item()),
                    "is_success": bool(success[world].item()),
                    "hold_steps": int(metric_rows[row, 4]),
                    "steps": int(metric_rows[row, 5]),
                    "motor_torque_nm": torque[world].detach().cpu().numpy().copy(),
                    "effort_nm2_step_sum": float(metric_rows[row, 2]),
                    "reward_components": {
                        name: float(component_rows[row, index])
                        for index, name in enumerate(components)
                    },
                    "episode_return": float(metric_rows[row, 1]),
                }
            self._reset_indices(np.asarray(ids, dtype=np.int64))

        next_observations = self._observe()
        return (next_observations, reward.to(self.policy_device),
                terminated.to(self.policy_device), truncated.to(self.policy_device),
                infos, terminal_observations)

    def step(self, actions):
        """Gym-style five-value adapter; PPO uses ``step_torch`` for terminal tensors."""
        result = self.step_torch(actions)
        return result[:5]
