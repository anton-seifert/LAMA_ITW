"""Opt-in domain randomization for the training workers only."""

import json
from pathlib import Path

import mujoco
import numpy as np

from robots.conti.env import RobotWorldEnv


DEFAULT = Path(__file__).with_name("randomization_v1.json")
SCALES = ("mass_scale", "bending_scale", "axial_scale", "motor_gain", "payload_kg")
NOISE = ("encoder_std_rad", "velocity_std_rad_s", "accel_std_m_s2", "gyro_std_rad_s",
         "accel_bias_m_s2", "gyro_bias_rad_s")
METRICS = tuple("domain_" + key for key in SCALES)


def _number(value):
    return type(value) in (float, int) and np.isfinite(value)


def validate(spec):
    """Reject missing units, unbounded gains and unknown fields before creating a run."""
    if (not isinstance(spec, dict) or set(spec) != {"version", *SCALES, *NOISE}
            or type(spec["version"]) is not int or spec["version"] != 1):
        raise ValueError(f"Expected the exact version 1 fields from {DEFAULT.name}.")
    for key in SCALES:
        pair = spec[key]
        if (not isinstance(pair, list) or len(pair) != 2 or not all(map(_number, pair))
                or pair[0] > pair[1] or pair[0] < 0 or (key != "payload_kg" and pair[0] == 0)):
            raise ValueError(f"{key} must be an ordered pair of finite positive factors or nonnegative kg.")
    if spec["motor_gain"][1] > 1:
        raise ValueError("motor_gain cannot exceed 1. Preserve the operating torque limit.")
    for key in NOISE:
        if not _number(spec[key]) or spec[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative.")
    return spec


def load_spec(path=DEFAULT):
    return validate(json.loads(Path(path).read_text(encoding="utf-8")))


class RandomizedTrainingEnv(RobotWorldEnv):
    """Draw dynamics from the original XML on reset. Never perturb targets or commands."""

    def __init__(self, config, render_mode=None):
        self.specification = validate(config["randomization"])
        super().__init__(config, render_mode)
        m = self.model
        if self.layout.mode not in ("single_imu", "dual_imu") or self.legacy_checkpoint:
            raise ValueError("Randomization requires current motor and IMU observations.")
        if np.any(m.actuator_gaintype != mujoco.mjtGain.mjGAIN_FIXED):
            raise ValueError("Motor randomization needs fixed-gain tendon drives.")
        self._moving = m.body_dofnum > 0
        self._slides = m.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE
        self._mass = m.body_mass.copy()
        self._inertia = m.body_inertia.copy()
        self._stiffness = m.jnt_stiffness.copy()
        self._gain = m.actuator_gainprm[:, 0].copy()
        self._tip = m.site("tcp").bodyid[0]
        if self.specification["payload_kg"][1] and (
                not self._moving[self._tip] or not np.allclose(m.site("tcp").pos, m.body_ipos[self._tip])):
            raise ValueError("A point payload requires a moving body with its centre of mass at the TCP.")
        self._episodes = None

    def reset(self, seed=None, options=None):
        # Spawn independent streams. Episode duration must not affect the next draw.
        if seed is not None or self._episodes is None:
            self._episodes = np.random.SeedSequence(seed, spawn_key=(6041,))
        physics, sensors = self._episodes.spawn(2)
        rng = np.random.default_rng(physics)
        self._sensor_rng = np.random.default_rng(sensors)
        spec = self.specification
        sample = {key: float(rng.uniform(*spec[key])) for key in SCALES if key != "motor_gain"}
        gains = rng.uniform(*spec["motor_gain"], size=self.model.nu)
        sample["motor_gain"] = gains.tolist()
        m = self.model
        moving = self._moving
        m.body_mass[moving] = self._mass[moving] * sample["mass_scale"]
        m.body_inertia[moving] = self._inertia[moving] * sample["mass_scale"]
        # A point at the distal COM has no extra rotational inertia about that COM.
        m.body_mass[self._tip] += sample["payload_kg"]
        m.jnt_stiffness[:] = self._stiffness * np.where(
            self._slides, sample["axial_scale"], sample["bending_scale"])
        m.actuator_gainprm[:, 0] = self._gain * gains
        mujoco.mj_resetData(m, self.data)
        mujoco.mj_setConst(m, self.data)
        count = self.layout.sensor_size // 6
        bias = np.tile([spec["accel_bias_m_s2"]] * 3 + [spec["gyro_bias_rad_s"]] * 3, count)
        self._imu_bias = self._sensor_rng.uniform(-bias, bias)
        self._imu_std = np.tile([spec["accel_std_m_s2"]] * 3 + [spec["gyro_std_rad_s"]] * 3, count)
        self._motor_std = [spec["encoder_std_rad"]] * m.nu + [spec["velocity_std_rad_s"]] * m.nu
        obs, _ = super().reset(seed=seed, options=options)
        self.info.update({"domain_" + key: value for key, value in sample.items()})
        return obs, self._get_info()

    def _get_obs(self):
        obs = super()._get_obs()
        obs["agent"][:2 * self.model.nu] += self._sensor_rng.normal(scale=self._motor_std)
        obs["sensors"] += self._imu_bias + self._sensor_rng.normal(scale=self._imu_std)
        return obs
