"""Select motor and IMU observations from the same MuJoCo control instant."""

import mujoco
import numpy as np


def _imu_channels(model, dual):
    """Resolve local XYZ acceleration and gyro by type and site, independent of XML order."""
    kinds = (mujoco.mjtSensor.mjSENS_ACCELEROMETER, mujoco.mjtSensor.mjSENS_GYRO)
    by_site = {}
    for i, kind in enumerate(model.sensor_type):
        if kind in kinds:
            site = model.sensor_objid[i]
            channels = by_site.setdefault(site, {})
            if kind in channels:
                raise ValueError(f"Duplicate IMU channel at site {model.site(site).name!r}.")
            channels[kind] = model.sensor_adr[i]

    tcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    if len(by_site.get(tcp, {})) != 2:
        raise ValueError("The tcp site requires both an accelerometer and a gyro.")
    sites = [tcp]
    if dual:
        extra = [site for site, channels in by_site.items() if site != tcp and len(channels) == 2]
        if len(extra) != 1:
            raise ValueError("dual_imu requires exactly one additional XML site with an accelerometer and a gyro.")
        sites.extend(extra)
    return np.array([by_site[site][kind] + axis for site in sites for kind in kinds for axis in range(3)])


class ObservationLayout:
    """The target XYZ (metres, world frame) is supplied separately by the environment.

    Legacy checkpoints retain the original absolute lengths, speeds, actuator forces,
    normalized actions and raw XML sensor order. The new modes return signed motor
    angles relative to home (rad), speeds (rad/s), applied torque commands (N m),
    then each IMU's local accelerometer (m/s²) and gyro (rad/s), TCP first.
    """

    def __init__(self, model, config):
        self.mode = config.get("observation_mode", "legacy")
        if self.mode == "legacy":
            self.agent_size = 4 * model.nu
            self.sensor_size = model.nsensordata
            return
        if self.mode not in ("single_imu", "dual_imu"):
            raise ValueError("observation_mode must be legacy, single_imu or dual_imu.")
        if model.nu != 4:
            raise ValueError("Conti motor observations require four actuators.")
        self.agent_size = 3 * model.nu
        self._indices = _imu_channels(model, self.mode == "dual_imu")
        self.sensor_size = len(self._indices)
        home = config.get("home_angles_rad")
        if home is None:
            # Use the XML reference pose, never an episode's settled start pose.
            reference = mujoco.MjData(model)
            mujoco.mj_forward(model, reference)
            home = reference.actuator_length
        self.home_angles_rad = np.array(home, dtype=float, copy=True)
        if self.home_angles_rad.shape != (4,) or not np.isfinite(self.home_angles_rad).all():
            raise ValueError("home_angles_rad must contain four finite motor angles.")

    def read(self, data, last_action):
        """Return independent float32 arrays after the environment has refreshed sensors."""
        if self.mode == "legacy":
            fields = (data.actuator_length, data.actuator_velocity, data.actuator_force, last_action)
            sensors = data.sensordata
        else:
            # The signed pulley gear is already included in length and velocity.
            fields = (data.actuator_length - self.home_angles_rad, data.actuator_velocity, data.ctrl)
            sensors = data.sensordata[self._indices]
        return np.concatenate(fields).astype(np.float32), sensors.astype(np.float32)
