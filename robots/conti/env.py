"""Gymnasium environment for the four-tendon continuum robot.

The XML defines physics and sensor ordering. This module owns episode setup,
policy observations, task progress, reward components, and optional rendering.
"""

from copy import copy, deepcopy

import gymnasium as gym
import mujoco
from mujoco import viewer
import numpy as np

from robots.conti.bending import ModuleBending
from robots.conti.observations import ObservationLayout
from shared.paths import project_path
from shared.viewer import require_display


TRAIN_RADIUS_M = (0.2, 0.55)
TRAIN_POLAR_RAD = (0.07, np.pi / 2)
TRAIN_MIN_DISTANCE_M = 0.5


def target_in_training_sector(target):
    """Geometric coverage only. Start separation is a separate sampling condition."""
    radius = np.linalg.norm(target)
    theta = np.arctan2(np.linalg.norm(target[:2]), target[2])
    return bool(TRAIN_RADIUS_M[0] <= radius <= TRAIN_RADIUS_M[1]
                and TRAIN_POLAR_RAD[0] <= theta <= TRAIN_POLAR_RAD[1])


class ResetError(RuntimeError):
    """A fixed start failed, or all bounded random reset attempts failed."""


class RobotWorldEnv(gym.Env):
    """Reach a world-frame target and remain within its goal radius.

    Observation layout for new policies:
      agent: home-relative angle, angular speed and applied command (3 * nu, float32).
      sensors: local accelerometer then gyro XYZ per IMU, TCP first (float32).
      target: world-frame position in metres (3, float64).

    For the default XML, nu=4, nq=24 and nv=18. Ball-joint coordinates are
    quaternions; they are deliberately absent from the actor's observations.
    With gear=-1/pulley_radius, actuator length/velocity are signed motor-side
    radians/radians per second, and actuator force is ideal motor torque in N m.

    One action advances 0.01 s (ten 0.001 s physics steps by default).
    Actions -1, 0, +1 request 0%, 50%, 100% of the operating torque.
    Only legacy checkpoints use the original negative-action dead zone.
    """

    def __init__(self, config: dict, render_mode: str | None = None):
        self.model_path = config["robot_model_path"]
        self.model = mujoco.MjModel.from_xml_path(str(project_path(self.model_path)))
        if "max_motor_torque_nm" in config or "pulley_radius_m" in config:
            torque = float(config["max_motor_torque_nm"])
            radius = float(config["pulley_radius_m"])
            if not np.isfinite([torque, radius]).all() or torque <= 0 or radius <= 0:
                raise ValueError("Motor torque and pulley radius must be finite and positive.")
            control = float(config.get("max_control_torque_nm", torque))
            if not 0 < control <= torque:
                raise ValueError("max_control_torque_nm must be positive and <= max_motor_torque_nm.")
            # A local six-ball config must never silently raise the arm trial's control range.
            guard = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, "operating_limit_nm")
            if guard >= 0 and control > self.model.numeric(guard).data[0]:
                raise ValueError("Control exceeds XML operating_limit_nm. Use the matching arm profile.")
            self.model.actuator_gear[:, 0] = -1.0 / radius
            self.model.actuator_ctrlrange[:] = [0, control]
            self.model.actuator_ctrllimited[:] = True
            self.model.actuator_forcerange[:] = [0, torque]
            self.model.actuator_forcelimited[:] = True
        self.reset_torque_fraction = config.get("reset_torque_fraction", 0.25)
        if not 0 <= self.reset_torque_fraction <= 1:
            raise ValueError("reset_torque_fraction must lie in [0, 1].")
        self.control_timestep = config.get("control_timestep_s", self.model.opt.timestep)
        ratio = self.control_timestep / self.model.opt.timestep
        if not np.isfinite(ratio) or ratio < 1 or not np.isclose(ratio, round(ratio)):
            raise ValueError("control_timestep_s must be a positive integer multiple of the physics timestep.")
        self.frame_skip = round(ratio)
        # Older policies were trained on sensors from the start of the final substep.
        self.legacy_checkpoint = config.get("legacy_checkpoint", False)
        self.data = mujoco.MjData(self.model)
        self.floor_id = self.model.geom("floor").id
        self.tcp_id = self.model.site("tcp").id
        self.floor_level = self.model.geom_pos[self.floor_id][2]
        self.reset_attempts = config.get("reset_attempts", 8)
        if not isinstance(self.reset_attempts, int) or self.reset_attempts < 1:
            raise ValueError("reset_attempts must be a positive integer.")
        self.settle_timeout = config.get("settling_timeout_s", 7.0)
        self.settle_window = config.get("settling_window_s", 0.1)
        self.tcp_limit = config.get("settling_tcp_m_s", 0.004)
        angular = config.get("settling_angular_rad_s", 0.05)
        axial = config.get("settling_axial_m_s", 0.001)
        limits = np.array([self.settle_window, self.settle_timeout, self.tcp_limit, angular, axial])
        if not np.isfinite(limits).all() or np.any(limits <= 0) or self.settle_window > self.settle_timeout:
            raise ValueError("Settling limits must be finite and positive, with window <= timeout.")
        # A ball joint has three angular velocities but four quaternion coordinates.
        slides = self.model.jnt_type[self.model.dof_jntid] == mujoco.mjtJoint.mjJNT_SLIDE
        self.velocity_limits = np.where(slides, axial, angular)
        self._tcp_velocity = np.empty(6)

        self.goal_distance = config.get("goal_distance", 0.1)
        self.targets = None
        self.voxels = config.get("training_voxels")
        self.voxel_edge = config.get("voxel_edge_m")
        self.voxel_radius = config.get("voxel_radius_m")
        self.start_bank = config.get("voxel_starts")
        self._voxel_order = []
        self.validation_stride = config.get("validation_stride")
        self._goal_index = 0
        if "training_targets_m" in config:
            self.targets = np.array(config["training_targets_m"], dtype=float, copy=True)
            if (self.targets.ndim != 2 or self.targets.shape[1] != 3 or not len(self.targets)
                    or not np.isfinite(self.targets).all()):
                raise ValueError("training_targets_m must contain finite XYZ triples.")
        self.max_steps = config.get("max_steps", 1_000)
        self.truncated_distance_steps = config["truncated_distance_steps"]
        self.duration_in_target = config["duration_in_target"]
        self.distance_reward_factor = config.get("distance_reward", 20)
        self.energy_reward_factor = config.get("energy_reward", 0.2)
        self.goal_reward_factor = config.get("goal_reward", 50)
        self.truncated_distance_reward_factor = config["truncated_distance_reward"]
        self.steps_in_range_reward = config["in_range_reward"]
        self.singularity_reward_factor = config["singularity_reward_factor"]
        self.crash_reward_factor = config["crash_reward"]
        self.floor_distance_reward_factor = config["floor_distance_reward"]

        self.bending = ModuleBending(self.model, config.get("bending_limit_deg", 45),
                                     config.get("bending_reward_weight", 0))
        self.module_slides = None
        if config.get("arm_profile"):
            indices = self.model.jnt_qposadr[self.model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE]
            counts = config.get("arm_parameters", {}).get("elements_per_segment")
            if counts is None:  # Older five-module checkpoints.
                counts = [len(indices) // 5] * 5
            if not counts or min(counts) < 1 or sum(counts) != len(indices):
                raise ValueError("Compression slides do not match the arm discretization.")
            self.module_slides = indices
            self.slide_offsets = np.cumsum([0, *counts[:-1]])
        self.options = None
        self.target_pos = np.array([])
        self.steps_passed = 0
        self.steps_passed_in_goal_range_total = 0
        self.total_distance = 0
        self.last_action = np.zeros(self.model.nu, dtype=np.float32)
        self.info = {}
        self.rewards = {}
        self.viewer = None
        self.render_mode = render_mode

        self.layout = ObservationLayout(self.model, config)
        self.observation_space = gym.spaces.Dict({
            "agent": gym.spaces.Box(-np.inf, np.inf, shape=(self.layout.agent_size,), dtype=np.float32),
            "sensors": gym.spaces.Box(-np.inf, np.inf, shape=(self.layout.sensor_size,), dtype=np.float32),
            "target": gym.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float64),
        })
        self.action_space = gym.spaces.Box(-1, 1, shape=(self.model.nu,), dtype=np.float32)

    def _get_obs(self):
        # Read after the physics step; the action history includes that step's action.
        agent, sensors = self.layout.read(self.data, self.last_action)
        return {"agent": agent, "sensors": sensors, "target": self.target_pos.copy()}

    def _get_info(self):
        return deepcopy(self.info)

    def reset(self, seed: int | None = None, options: dict | None = None):
        """Settle the robot and display its target. Voxel profiles draw the goal before settling.

        Explicit Gymnasium options apply to this reset; set_reset_options()
        supplies persistent replay defaults.
        """
        super().reset(seed=seed)
        if self.validation_stride and seed is not None:
            self._goal_index = seed % self.validation_stride
        mujoco.mj_resetData(self.model, self.data)
        self._episode_options = deepcopy(self.options if options is None else options)
        self.info = {}
        self.rewards = {}
        self.steps_passed = 0
        self.steps_passed_in_goal_range_total = 0
        if self.voxels and self._episode_options is None:
            from robots.conti.workspace_validation import point

            # Validation owns the target cycle; every stored cell is visited once per permutation.
            if seed is not None or not self._voxel_order:
                self._voxel_order = self.np_random.permutation(len(self.voxels)).tolist()
            cell = self.voxels[self._voxel_order.pop()]
            self.target_pos = point(cell, self.voxel_edge, self.voxel_radius, self.np_random)
        self._reset_robot()
        # Include the torque actually applied during settling in the first action delta.
        self.last_action = (np.zeros(self.model.nu, dtype=np.float32) if self.legacy_checkpoint
                            else (2 * self.data.ctrl / self.model.actuator_ctrlrange[:, 1] - 1).astype(np.float32))
        mujoco.mj_forward(self.model, self.data)
        self._reset_target()
        self._update_target_marker()
        mujoco.mj_forward(self.model, self.data)

        self.entry_in_goal_space_step = 0
        self.total_distance = 0
        self.info.update({
            "best_distance_step": 0,
            "reached_target": False,
            "start_pos": self.data.qpos.tolist(),
            "start_vel": self.data.qvel.tolist(),
            "start_torque": self.data.ctrl.copy(),
            "settling_time_s": float(self.data.time),
            "target": self.target_pos,
            "best_distance": np.linalg.norm(self.data.site("tcp").xpos - self.target_pos),
        })
        return self._get_obs(), self._get_info()

    def _reset_robot(self):
        fixed = self._episode_options is not None
        if fixed:
            controls = np.asarray(self._episode_options["start_torque"], dtype=float)
            if (controls.shape != (self.model.nu,) or not np.isfinite(controls).all()
                    or np.any(controls < self.model.actuator_ctrlrange[:, 0])
                    or np.any(controls > self.model.actuator_ctrlrange[:, 1])):
                raise ValueError("start_torque must contain one in-range control per motor.")
        attempts = 1 if fixed else (100 if self.legacy_checkpoint else self.reset_attempts)
        for attempt in range(1, attempts + 1):
            mujoco.mj_resetData(self.model, self.data)
            if not fixed:
                controls = (self.np_random.uniform(0, 1, size=self.model.nu)
                            * self.model.actuator_ctrlrange[:, 1] * self.reset_torque_fraction)
                if self.voxels and self.start_bank and attempt == attempts:
                    far = [s for s in self.start_bank if np.linalg.norm(
                        self.target_pos - s["start_tcp_m"]) > self.goal_distance + .005]
                    if far:
                        controls = far[self.np_random.integers(len(far))]["start_torque"]
            self.data.ctrl[:] = controls
            if self._settle_robot() and ((self.legacy_checkpoint and fixed) or not self.check_floor_collision()):
                if self.voxels and not fixed and np.linalg.norm(
                        self.target_pos - self.data.site("tcp").xpos) <= self.goal_distance + .005:
                    self._reset_failure = "start too close to the selected voxel target"
                    continue
                if self.validation_stride and not fixed:
                    goal = self.targets[self._goal_index % len(self.targets)]
                    if np.linalg.norm(goal - self.data.site("tcp").xpos) <= self.goal_distance + .005:
                        self._reset_failure = "validation start too close to the selected goal"
                        continue
                self.info["reset_attempts"] = attempt
                return
        raise ResetError(f"No stable, collision-free start after {attempts} attempt(s): {self._reset_failure}")

    def _settle_robot(self):
        """Find a quiet interval under constant torque without zeroing velocities."""
        self._reset_failure = "floor contact"
        if self.legacy_checkpoint:
            for _ in range(50):
                mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
                if 0.5 * np.sum(self.data.qvel**2) < 0.5:
                    break
            return True

        dt = self.model.opt.timestep
        deadline = int(np.floor(self.settle_timeout / dt + 1e-9))
        window = int(np.ceil(self.settle_window / dt - 1e-9))
        elapsed = 0
        # If the first coarse sample would leave too little time, check from rest.
        quiet_since = 0 if deadline - window < self.frame_skip else None
        while elapsed < deadline:
            # Scan at control rate, then verify every physics step to reject oscillations.
            n = 1 if quiet_since is not None else min(self.frame_skip, deadline - elapsed)
            mujoco.mj_step(self.model, self.data, nstep=n)
            elapsed += n
            mujoco.mj_forward(self.model, self.data)
            if self.data.warning.number.any() or not np.isfinite(self.data.qpos).all():
                self._reset_failure = "MuJoCo warning or non-finite state"
                return False
            if self.check_floor_collision():
                return False
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE,
                                     self.tcp_id, self._tcp_velocity, 0)
            if (np.linalg.norm(self._tcp_velocity[3:]) < self.tcp_limit
                    and np.all(np.abs(self.data.qvel) < self.velocity_limits)):
                if quiet_since is None:
                    quiet_since = elapsed
                if elapsed - quiet_since >= window:
                    return True
            else:
                quiet_since = None
        self._reset_failure = f"settling timeout ({self.settle_timeout:g} s)"
        return False

    def _reset_target(self):
        if self._episode_options is not None:
            self.target_pos = np.array(self._episode_options["target_pos"], dtype=np.float64, copy=True)
            if self.target_pos.shape != (3,) or not np.isfinite(self.target_pos).all():
                raise ValueError("target_pos must contain three finite coordinates in metres.")
            return

        if self.voxels:
            return
        tcp_pos = self.data.site("tcp").xpos
        if self.validation_stride:
            self.target_pos = self.targets[self._goal_index % len(self.targets)].copy()
            self._goal_index += self.validation_stride
            return
        if self.targets is not None:
            distances = np.linalg.norm(self.targets - tcp_pos, axis=1)
            candidates = np.flatnonzero(distances > self.goal_distance + .005)
            if not candidates.size:
                raise ResetError("No measured target outside the starting goal radius plus 5 mm.")
            self.target_pos = self.targets[self.np_random.choice(candidates)].copy()
            return
        for _ in range(1000):
            self.target_pos = self.calculate_target_for_sphere()
            if np.linalg.norm(tcp_pos - self.target_pos) > TRAIN_MIN_DISTANCE_M:
                return
        raise RuntimeError("Could not sample a target more than 0.5 m away in 1000 attempts.")

    def _update_target_marker(self):
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
        if body_id != -1:
            mocap_id = self.model.body_mocapid[body_id]
            if mocap_id != -1:
                self.data.mocap_pos[mocap_id] = self.target_pos

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Action must contain one finite value per motor.")
        self.steps_passed += 1
        action = np.clip(action, -1, 1)
        fraction = np.maximum(action, 0) if self.legacy_checkpoint else (action + 1.0) / 2.0
        previous_torque = self.data.ctrl.copy()
        self.data.ctrl[:] = fraction * self.model.actuator_ctrlrange[:, 1]
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        if not self.legacy_checkpoint:
            # mj_step integrates qpos/qvel last. Refresh sites, contacts and IMU at that same time.
            mujoco.mj_forward(self.model, self.data)
            # MuJoCo can auto-reset after divergence and leave a finite but invalid pose.
            if self.data.warning.number.any() or not np.isfinite(self.data.qpos).all():
                raise FloatingPointError(f"MuJoCo warning or non-finite state at step {self.steps_passed}.")

        tcp_pos = self.data.site_xpos[self.tcp_id]
        distance = np.linalg.norm(tcp_pos - self.target_pos)
        self.total_distance += distance
        floor_crash = self.check_floor_collision()
        reached_target, stayed_in_target, truncated_distance = self._update_progress(distance)
        stayed_in_target = stayed_in_target and not floor_crash

        # Keep the historical diagnostic/reward key "energy" for saved runs.
        action_change = np.sum(np.square(self.last_action - action))
        self.last_action = action.copy()
        self.info.update({
            "tcp": tcp_pos.copy(),
            "distance": distance,
            "total_distance": self.total_distance,
            "energy": action_change,
            "motor_torque_nm": self.data.ctrl.copy(),
            "delta_torque_nm": self.data.ctrl - previous_torque,
            "steps_passed": self.steps_passed,
            "floor_crash": floor_crash,
            "reached_target": reached_target,
            "truncated_distance": truncated_distance,
            "stayed_in_target": stayed_in_target,
            "total_steps_passed_in_goal_range": self.steps_passed_in_goal_range_total,
        })
        reward = self.calculate_reward(self.info)
        if self.module_slides is not None:
            # Simulation diagnostics only. Never feed unmeasured compression to the actor.
            self.info["module_compression_m"] = -np.add.reduceat(
                self.data.qpos[self.module_slides], self.slide_offsets)
            self.info["peak_compression_mm"] = max(self.info.get("peak_compression_mm", 0.),
                                                   1000 * self.info["module_compression_m"].max())
            self.info["peak_bend_deg"] = max(self.info.get("peak_bend_deg", 0.),
                                             self.info["module_angles_deg"].max())
            self.info["min_tcp_height_m"] = min(self.info.get("min_tcp_height_m", np.inf), tcp_pos[2])
        # Vector environments reset immediately on done, before callers can query get_rewards().
        self.info["rewards"] = self.rewards.copy()
        self.info["is_success"] = bool(stayed_in_target)
        terminated = floor_crash or stayed_in_target
        truncated = not terminated and (self.steps_passed >= self.max_steps or truncated_distance)
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _update_progress(self, distance):
        reached_target = bool(distance < self.goal_distance)
        if reached_target:
            self.steps_passed_in_goal_range_total += 1
            if not self.info["reached_target"]:
                self.entry_in_goal_space_step = self.steps_passed

        stayed_in_target = (
            self.steps_passed - self.entry_in_goal_space_step >= self.duration_in_target
            and reached_target
        )
        if distance < self.info["best_distance"]:
            self.info["best_distance"] = distance
            self.info["best_distance_step"] = self.steps_passed

        truncated_distance = (
            self.steps_passed - self.info["best_distance_step"] >= self.truncated_distance_steps
            and not reached_target
        )
        return reached_target, stayed_in_target, truncated_distance

    def calculate_reward(self, measurements: dict):
        """Calculate the existing reward, retaining component names and order.

        "energy" measures squared action changes; "singularity" penalizes
        generalized velocity. Neither is a physical energy/singularity measure.
        """
        distance = max(float(measurements["distance"]), np.finfo(float).eps)
        action_change = measurements["energy"]
        angles, penalty = self.bending.measure(self.data)
        self.info["module_angles_deg"] = angles
        self.rewards = {
            "bending_reward": penalty,
            "distance_reward": -self.distance_reward_factor * np.log(distance),
            "floor_crash_reward": -self.crash_reward_factor if self.info["floor_crash"] else 0,
            "floor_distance": np.sum(
                -self.floor_distance_reward_factor * np.exp(-self.calculate_floor_distance())
            ),
            "energy_reward": (
                -self.energy_reward_factor * action_change * 10 * np.exp(-distance)
                - action_change * self.energy_reward_factor
            ),
            "singularity_reward": -np.sum(np.square(self.data.qvel)) * self.singularity_reward_factor,
            "truncated_distance": (
                -self.truncated_distance_reward_factor if self.info["truncated_distance"] else 0
            ),
            "in_range_reward": self.steps_in_range_reward if distance < self.goal_distance else 0,
            "goal_reward": self.goal_reward_factor if measurements["stayed_in_target"] else 0,
        }
        return sum(self.rewards.values())

    def check_floor_collision(self):
        return any(
            contact.geom1 == self.floor_id or contact.geom2 == self.floor_id
            for contact in self.data.contact
        )

    def calculate_floor_distance(self):
        """TCP-to-floor height only; this does not measure clearance of every link."""
        return np.array([np.abs(self.floor_level - self.data.site_xpos[self.tcp_id][2])])

    def calculate_target_for_sphere(self):
        """Sample the existing spherical sector, without a reachability test."""
        phi = self.np_random.uniform(0, 2 * np.pi)
        theta = self.np_random.uniform(*TRAIN_POLAR_RAD)
        radius = self.np_random.uniform(*TRAIN_RADIUS_M)
        return np.array([
            radius * np.sin(theta) * np.cos(phi),
            radius * np.sin(theta) * np.sin(phi),
            radius * np.cos(theta),
        ])

    def set_reset_options(self, options: dict | None):
        """Set persistent start_torque/target_pos replay values; None clears them."""
        self.options = deepcopy(options)

    def get_rewards(self):
        return self.rewards

    def render(self):
        if self.render_mode == "rgb_array":
            return self._get_rgb_array()
        if self.render_mode == "human":
            if self.viewer is None:
                require_display()
                # GUI controls can write to both MjModel and MjData during sync.
                self._display_model = copy(self.model)
                self._display_data = mujoco.MjData(self._display_model)
                spec = mujoco.mjtState.mjSTATE_INTEGRATION
                self._display_state = np.empty(mujoco.mj_stateSize(self.model, spec))
                self._copy_display_state()
                self.viewer = viewer.launch_passive(self._display_model, self._display_data)
            else:
                with self.viewer.lock():
                    self._copy_display_state()
            self.viewer.sync()

    def _copy_display_state(self):
        # A one-way copy includes the target marker, controls and forces at the same instant.
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        mujoco.mj_getState(self.model, self.data, self._display_state, spec)
        mujoco.mj_setState(self._display_model, self._display_data, self._display_state, spec)
        mujoco.mj_forward(self._display_model, self._display_data)

    def _get_rgb_array(self):
        if not hasattr(self, "renderer"):
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.renderer.update_scene(self.data)
        return self.renderer.render()

    def close(self):
        if hasattr(self, "renderer"):
            self.renderer.close()
            del self.renderer
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
            del self._display_model, self._display_data, self._display_state
        super().close()
