"""Opt-in JSON-driven module-chain mechanics for the Conti experiment.

This profile models only the known continuum module primitive. ``segments``
are organizational groups of serial modules: the existing four tendons still
run through the entire chain. It does not add inter-segment hardware, extra
actuators, or an S-curve transmission.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from robots.conti.model_generator import RobotParameters, generate_xml


DEFAULT_PROFILE = Path(__file__).with_name("profiles") / "four_module_glass_trial.json"
MODULE_FIELDS = (
    "module_length_m", "module_mass_kg", "elements_per_module",
    "axial_linear_stiffness_n_per_m", "axial_cubic_stiffness_n_per_m3",
    "axial_knee_m", "axial_damping_n_s_per_m", "bending_k0_nm_per_rad",
    "bending_kinf_nm_per_rad", "bending_theta0_rad",
    "bending_damping_nm_s_per_rad", "bend_reward_threshold_deg",
    "bend_reward_weight",
)
POSITIVE_FIELDS = {
    "module_length_m", "module_mass_kg", "elements_per_module",
    "axial_linear_stiffness_n_per_m", "axial_cubic_stiffness_n_per_m3",
    "axial_knee_m", "bending_k0_nm_per_rad", "bending_kinf_nm_per_rad",
    "bending_theta0_rad", "bend_reward_threshold_deg",
}
NONNEGATIVE_FIELDS = {"axial_damping_n_s_per_m", "bending_damping_nm_s_per_rad",
                      "bend_reward_weight"}


@dataclass
class ModularProfile:
    profile_id: str
    description: str
    module_count: int
    module_length_m: float
    module_mass_kg: float
    elements_per_module: int
    gravity_m_s2: tuple[float, float, float]
    timestep_s: float
    routing_radius_m: float
    backbone_radius_m: float
    pulley_radius_m: float
    max_motor_torque_nm: float
    operating_limit_nm: float
    axial_linear_stiffness_n_per_m: float
    axial_cubic_stiffness_n_per_m3: float
    axial_knee_m: float
    axial_damping_n_s_per_m: float
    axial_limits_enabled: bool
    estimated_minimum_length_m: float
    bending_k0_nm_per_rad: float
    bending_kinf_nm_per_rad: float
    bending_theta0_rad: float
    bending_damping_nm_s_per_rad: float
    bend_reward_threshold_deg: float
    bend_reward_weight: float
    bend_threshold_is_hard_stop: bool
    modules: tuple[dict, ...] = field(default=(), repr=False, compare=False)
    segments: tuple[dict, ...] = field(default=(), repr=False, compare=False)
    imu_boundary: int | None = None
    _slide_coordinates: tuple = field(default=(), repr=False, compare=False)
    _bend_coordinates: tuple = field(default=(), repr=False, compare=False)
    _boundary_sites: tuple = field(default=(), repr=False, compare=False)
    _module_segment_ids: tuple = field(default=(), repr=False, compare=False)

    def module_value(self, name: str, index: int):
        if name not in MODULE_FIELDS or not 0 <= index < self.module_count:
            raise IndexError(f"unknown module parameter {name!r} or module {index}")
        override = self.modules[index] if self.modules else {}
        return override.get(name, getattr(self, name))

    def module_values(self, name: str) -> tuple:
        return tuple(self.module_value(name, index) for index in range(self.module_count))

    @property
    def module_segment_ids(self) -> tuple[str, ...]:
        return self._module_segment_ids

    def validate(self) -> None:
        if isinstance(self.module_count, bool) or not isinstance(self.module_count, int) or self.module_count < 1:
            raise ValueError("module_count must be a positive integer")
        if self.modules and len(self.modules) != self.module_count:
            raise ValueError("modules must contain exactly module_count entries")
        if self.segments:
            flattened = sum(len(item.get("modules", ())) for item in self.segments)
            if flattened != self.module_count:
                raise ValueError("segments must contain exactly module_count modules in total")
        for index in range(self.module_count):
            for name in MODULE_FIELDS:
                value = self.module_value(name, index)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"module {index} {name} must be finite numeric")
                if name == "elements_per_module" and (not isinstance(value, int) or value < 1):
                    raise ValueError(f"module {index} elements_per_module must be a positive integer")
                if name in POSITIVE_FIELDS and name != "elements_per_module" and value <= 0:
                    raise ValueError(f"module {index} {name} must be positive")
                if name in NONNEGATIVE_FIELDS and value < 0:
                    raise ValueError(f"module {index} {name} must be nonnegative")
            if self.module_value("bending_k0_nm_per_rad", index) <= self.module_value(
                    "bending_kinf_nm_per_rad", index):
                raise ValueError(f"module {index} requires bending k0 > kinf")
        positive_shared = (self.timestep_s, self.routing_radius_m, self.backbone_radius_m,
                           self.pulley_radius_m, self.max_motor_torque_nm, self.operating_limit_nm)
        if any(not math.isfinite(v) or v <= 0 for v in positive_shared):
            raise ValueError("shared timestep, radii, and motor limits must be finite and positive")
        if self.operating_limit_nm > self.max_motor_torque_nm:
            raise ValueError("operating_limit_nm exceeds the motor ceiling")
        if not isinstance(self.gravity_m_s2, (tuple, list)) or len(self.gravity_m_s2) != 3 or \
                not all(math.isfinite(value) for value in self.gravity_m_s2):
            raise ValueError("gravity_m_s2 must contain three finite values")
        if self.axial_limits_enabled or self.bend_threshold_is_hard_stop:
            raise ValueError("this profile keeps axial limits and bend threshold as non-stop metadata")
        if self.imu_boundary is not None and (isinstance(self.imu_boundary, bool) or
                not isinstance(self.imu_boundary, int) or not 0 < self.imu_boundary < self.module_count):
            raise ValueError("imu_boundary must identify an internal module boundary")


def _expand_segments(payload: dict) -> tuple[int, tuple[dict, ...], tuple[dict, ...], tuple[str, ...]]:
    segments = payload.get("segments")
    direct_modules = payload.get("modules")
    if segments is not None and direct_modules is not None:
        raise ValueError("use either segments or modules, not both")
    allowed_profile = {
        "profile_id", "description", "module_count", "module_length_m", "module_mass_kg",
        "elements_per_module", "gravity_m_s2", "timestep_s", "routing_radius_m",
        "backbone_radius_m", "pulley_radius_m", "max_motor_torque_nm", "operating_limit_nm",
        "axial_linear_stiffness_n_per_m", "axial_cubic_stiffness_n_per_m3", "axial_knee_m",
        "axial_damping_n_s_per_m", "axial_limits_enabled", "estimated_minimum_length_m",
        "bending_k0_nm_per_rad", "bending_kinf_nm_per_rad", "bending_theta0_rad",
        "bending_damping_nm_s_per_rad", "bend_reward_threshold_deg", "bend_reward_weight",
        "bend_threshold_is_hard_stop", "modules", "segments", "imu_boundary",
    }
    unknown_profile = set(payload) - allowed_profile
    if unknown_profile:
        raise ValueError(f"unknown profile fields: {sorted(unknown_profile)}")
    if segments is None:
        if direct_modules is not None and not isinstance(direct_modules, list):
            raise ValueError("modules must be an array")
        modules = tuple(dict(module) for module in (direct_modules or ()))
        raw_count = payload.get("module_count", len(modules))
        if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count < 1:
            raise ValueError("module_count must be a positive integer")
        count = raw_count
        if modules and len(modules) != count:
            raise ValueError("modules must contain exactly module_count entries")
        _validate_module_keys(modules)
        ids = tuple(str(module.get("segment_id", "segment_1")) for module in modules)
        return count, modules, (), ids
    if not isinstance(segments, list) or not segments:
        raise ValueError("segments must be a nonempty array")
    modules, segment_ids = [], []
    normalized = []
    for group_index, group in enumerate(segments):
        if not isinstance(group, dict) or not isinstance(group.get("modules"), list) or not group["modules"]:
            raise ValueError("each segment must contain a nonempty modules array")
        unknown = set(group) - {"id", "modules"}
        if unknown:
            raise ValueError(f"unknown segment fields: {sorted(unknown)}")
        segment_id = str(group.get("id", f"segment_{group_index + 1}"))
        if not segment_id:
            raise ValueError("segment id must be nonempty")
        normalized.append({"id": segment_id, "modules": [dict(item) for item in group["modules"]]})
        for item in group["modules"]:
            modules.append(dict(item))
            segment_ids.append(segment_id)
    _validate_module_keys(tuple(modules))
    raw_count = payload.get("module_count", len(modules))
    if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count < 1:
        raise ValueError("module_count must be a positive integer")
    count = raw_count
    if count != len(modules):
        raise ValueError("module_count does not match flattened segment module count")
    return count, tuple(modules), tuple(normalized), tuple(segment_ids)


def _validate_module_keys(modules: tuple[dict, ...]) -> None:
    allowed = set(MODULE_FIELDS) | {"segment_id"}
    for index, module in enumerate(modules):
        if not isinstance(module, dict):
            raise ValueError(f"module {index} must be an object")
        unknown = set(module) - allowed
        if unknown:
            raise ValueError(f"unknown module {index} fields: {sorted(unknown)}")


def load_profile(path: str | Path | None = None, *,
                 imu_boundary: int | None = None) -> ModularProfile:
    source = Path(path) if path is not None else DEFAULT_PROFILE
    payload = json.loads(source.read_text(encoding="utf-8"))
    if imu_boundary is not None:
        payload["imu_boundary"] = imu_boundary
    count, modules, segments, segment_ids = _expand_segments(payload)
    values = {key: value for key, value in payload.items()
              if key not in {"modules", "segments", "module_count"}}
    values["module_count"] = count
    values["gravity_m_s2"] = tuple(values["gravity_m_s2"])
    values["modules"] = modules
    values["segments"] = segments
    profile = ModularProfile(**values)
    profile._module_segment_ids = segment_ids or tuple("segment_1" for _ in range(count))
    profile.validate()
    return profile


def axial_nonlinear_restoring_force(extension_m: float, profile: ModularProfile,
                                    module_index: int = 0) -> float:
    over = max(abs(extension_m) - profile.module_value("axial_knee_m", module_index), 0.0)
    if not over:
        return 0.0
    return -math.copysign(profile.module_value("axial_cubic_stiffness_n_per_m3", module_index) * over**3,
                          extension_m)


def bending_nonlinear_moment(theta_rad: float, profile: ModularProfile,
                             module_index: int = 0) -> float:
    k0 = profile.module_value("bending_k0_nm_per_rad", module_index)
    kinf = profile.module_value("bending_kinf_nm_per_rad", module_index)
    theta0 = profile.module_value("bending_theta0_rad", module_index)
    return -(k0 - kinf) * theta0 * math.tanh(theta_rad / theta0)


def generate_profile_xml(profile: ModularProfile | None = None) -> str:
    profile = profile or load_profile()
    profile.validate()
    n = profile.module_count
    lengths = profile.module_values("module_length_m")
    elements = profile.module_values("elements_per_module")
    generated = RobotParameters(
        lengths_m=list(lengths), masses_kg=list(profile.module_values("module_mass_kg")),
        elements_per_segment=list(elements),
        bending_stiffness_nm_per_rad=list(profile.module_values("bending_kinf_nm_per_rad")),
        axial_stiffness_n_per_m=list(profile.module_values("axial_linear_stiffness_n_per_m")),
        bending_damping_nm_s_per_rad=list(profile.module_values("bending_damping_nm_s_per_rad")),
        axial_damping_n_s_per_m=list(profile.module_values("axial_damping_n_s_per_m")),
        max_compression_m=[0.02] * n,
        routing_radii_m=[profile.routing_radius_m] * (n + 1),
        backbone_radius_m=profile.backbone_radius_m,
        pulley_radius_m=profile.pulley_radius_m,
        max_motor_torque_nm=profile.max_motor_torque_nm,
        timestep_s=profile.timestep_s,
        axial_stop_margin_m=0.0006,
        gravity_m_s2=list(profile.gravity_m_s2),
    )
    root = ET.fromstring(generate_xml(generated, operating_limit_nm=profile.operating_limit_nm,
                                      imu_boundary=profile.imu_boundary))
    for module in range(1, n + 1):
        e = int(elements[module - 1])
        h = lengths[module - 1] / e
        for element in range(1, e + 1):
            prefix = f"seg{module}_elem{element}"
            endpoint = root.find(f".//body[@name='{prefix}_end']")
            slide = root.find(f".//joint[@name='{prefix}_compression']")
            if endpoint is None or slide is None:
                raise RuntimeError(f"generated MJCF is missing {prefix} slide")
            endpoint.set("pos", f"0 0 {h:.12g}")
            slide.set("limited", "false")
            slide.set("ref", "0")
            slide.set("springref", "0")
            slide.set("margin", "0")
            slide.attrib.pop("range", None)
    custom = root.find("custom")
    if custom is None:
        custom = ET.SubElement(root, "custom")
    generated_parameters = custom.find("text[@name='parameters_json']")
    if generated_parameters is not None:
        custom.remove(generated_parameters)
    # Preserve the existing four-module XML identity for its original JSON.
    profile_values = {
        "profile_id": profile.profile_id, "description": profile.description,
        "module_count": n,
        "module_length_m": profile.module_length_m,
        "module_mass_kg": profile.module_mass_kg,
        "elements_per_module": profile.elements_per_module,
        "gravity_m_s2": list(profile.gravity_m_s2), "timestep_s": profile.timestep_s,
        "routing_radius_m": profile.routing_radius_m,
        "backbone_radius_m": profile.backbone_radius_m,
        "pulley_radius_m": profile.pulley_radius_m,
        "max_motor_torque_nm": profile.max_motor_torque_nm,
        "operating_limit_nm": profile.operating_limit_nm,
        "axial_linear_stiffness_n_per_m": profile.axial_linear_stiffness_n_per_m,
        "axial_cubic_stiffness_n_per_m3": profile.axial_cubic_stiffness_n_per_m3,
        "axial_knee_m": profile.axial_knee_m,
        "axial_damping_n_s_per_m": profile.axial_damping_n_s_per_m,
        "axial_limits_enabled": profile.axial_limits_enabled,
        "estimated_minimum_length_m": profile.estimated_minimum_length_m,
        "bending_k0_nm_per_rad": profile.bending_k0_nm_per_rad,
        "bending_kinf_nm_per_rad": profile.bending_kinf_nm_per_rad,
        "bending_theta0_rad": profile.bending_theta0_rad,
        "bending_damping_nm_s_per_rad": profile.bending_damping_nm_s_per_rad,
        "bend_reward_threshold_deg": profile.bend_reward_threshold_deg,
        "bend_reward_weight": profile.bend_reward_weight,
        "bend_threshold_is_hard_stop": profile.bend_threshold_is_hard_stop,
    }
    if profile.modules:
        profile_values["modules"] = [dict(module) for module in profile.modules]
    if profile.segments:
        profile_values["segments"] = list(profile.segments)
    ET.SubElement(custom, "text", {
        "name": "experimental_profile_json",
        "data": json.dumps(profile_values, sort_keys=True, separators=(",", ":")),
    })
    runtime_api = (
        "robots.conti.experimental_profile.step"
        if (profile.profile_id == "four_module_glass_trial" and n == 4
            and not profile.modules and not profile.segments)
        else "robots.conti.modular_profile.step"
    )
    ET.SubElement(custom, "text", {
        "name": "experimental_runtime",
        "data": ("Nonlinear axial and degressive bending corrections are applied by "
                 f"{runtime_api}; direct mj_step omits them."),
    })
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def mechanics_xml_without_optional_imu(profile: ModularProfile) -> str:
    """Normalize only the added boundary accelerometer/gyro out of the XML."""
    root = ET.fromstring(generate_profile_xml(profile))
    if profile.imu_boundary is None:
        return ET.tostring(root, encoding="unicode") + "\n"
    sensor = root.find("sensor")
    expected = {"accel_arm", "gyro_arm"}
    if sensor is None:
        raise ValueError("dual-IMU profile has no sensor block")
    found = {item.get("name") for item in sensor if item.get("name") in expected}
    if found != expected:
        raise ValueError("dual-IMU profile must add exactly the boundary accelerometer and gyro")
    for item in list(sensor):
        if item.get("name") in expected:
            sensor.remove(item)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def force_parameter_identity(profile: ModularProfile) -> dict:
    """Return mechanics/control fields unaffected by sensor instrumentation."""
    return {
        "module_count": profile.module_count,
        "module_length_m": profile.module_values("module_length_m"),
        "module_mass_kg": profile.module_values("module_mass_kg"),
        "elements_per_module": profile.module_values("elements_per_module"),
        "axial_linear_stiffness_n_per_m": profile.module_values("axial_linear_stiffness_n_per_m"),
        "axial_cubic_stiffness_n_per_m3": profile.module_values("axial_cubic_stiffness_n_per_m3"),
        "axial_knee_m": profile.module_values("axial_knee_m"),
        "axial_damping_n_s_per_m": profile.module_values("axial_damping_n_s_per_m"),
        "bending_k0_nm_per_rad": profile.module_values("bending_k0_nm_per_rad"),
        "bending_kinf_nm_per_rad": profile.module_values("bending_kinf_nm_per_rad"),
        "bending_theta0_rad": profile.module_values("bending_theta0_rad"),
        "bending_damping_nm_s_per_rad": profile.module_values("bending_damping_nm_s_per_rad"),
        "timestep_s": profile.timestep_s,
        "gravity_m_s2": tuple(profile.gravity_m_s2),
        "routing_radius_m": profile.routing_radius_m,
        "pulley_radius_m": profile.pulley_radius_m,
        "max_motor_torque_nm": profile.max_motor_torque_nm,
        "operating_limit_nm": profile.operating_limit_nm,
    }


def _bind_coordinates(model: mujoco.MjModel, profile: ModularProfile) -> None:
    slides: list[list[tuple[int, int]]] = [[] for _ in range(profile.module_count)]
    bends: list[list[tuple[int, int, str]]] = [[] for _ in range(profile.module_count)]
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
        if not name.startswith("seg"):
            continue
        module = int(name.split("_")[0][3:]) - 1
        if name.endswith("_compression"):
            slides[module].append((int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id])))
        elif "_bend_" in name:
            bends[module].append((int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id]),
                                  name.rsplit("_", 1)[-1]))
    expected_elements = profile.module_values("elements_per_module")
    for index, count in enumerate(expected_elements):
        if len(slides[index]) != count or len(bends[index]) != 2 * count:
            raise RuntimeError(f"module {index} has unexpected joint dimensions")
    profile._slide_coordinates = tuple(tuple(group) for group in slides)
    profile._bend_coordinates = tuple(tuple(group) for group in bends)
    profile._boundary_sites = tuple(model.site(f"boundary_{index}_center").id
                                    for index in range(profile.module_count + 1))


def make_model(profile_path: str | Path | None = None, *,
               imu_boundary: int | None = None):
    profile = load_profile(profile_path, imu_boundary=imu_boundary)
    model = mujoco.MjModel.from_xml_string(generate_profile_xml(profile))
    data = mujoco.MjData(model)
    _bind_coordinates(model, profile)
    mujoco.mj_forward(model, data)
    expected = np.asarray(profile.module_values("module_length_m"), dtype=np.float64)
    points = np.asarray([data.site_xpos[site] for site in profile._boundary_sites])
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if not np.allclose(lengths, expected, rtol=0.0, atol=1e-10):
        raise RuntimeError("initial module lengths do not match configured values")
    return model, data, profile


def apply_profile_forces(model: mujoco.MjModel, data: mujoco.MjData,
                         profile: ModularProfile) -> None:
    if not profile._slide_coordinates:
        _bind_coordinates(model, profile)
    data.qfrc_applied[:] = 0.0
    for index, slides in enumerate(profile._slide_coordinates):
        extension = sum(float(data.qpos[q] - model.qpos0[q]) for q, _ in slides)
        correction = axial_nonlinear_restoring_force(extension, profile, index)
        if correction:
            for _, dof in slides:
                data.qfrc_applied[dof] += correction
        elements = int(profile.module_value("elements_per_module", index))
        for qpos, dof, _axis in profile._bend_coordinates[index]:
            theta = elements * float(data.qpos[qpos] - model.qpos0[qpos])
            data.qfrc_applied[dof] += bending_nonlinear_moment(theta, profile, index)


def step(model: mujoco.MjModel, data: mujoco.MjData, profile: ModularProfile, *,
         nstep: int = 1, control=None) -> None:
    if isinstance(nstep, bool) or not isinstance(nstep, int) or nstep < 1:
        raise ValueError("nstep must be a positive integer")
    if control is not None:
        values = np.asarray(control, dtype=np.float64)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError("control must contain four finite motor torques")
        if np.any(values < model.actuator_ctrlrange[:, 0]) or np.any(values > model.actuator_ctrlrange[:, 1]):
            raise ValueError("control is outside actuator_ctrlrange")
        data.ctrl[:] = values
    for _ in range(nstep):
        apply_profile_forces(model, data, profile)
        mujoco.mj_step(model, data)


def control_substeps(model, policy_period_s: float) -> int:
    """Return the exact physics-step count for one policy interval."""
    if not math.isfinite(policy_period_s) or policy_period_s <= 0:
        raise ValueError("policy period must be finite and positive")
    value = float(policy_period_s) / float(model.opt.timestep)
    count = int(round(value))
    if count < 1 or not math.isclose(value, count, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("policy period must be an integer number of model timesteps")
    return count


def module_extension_m(data: mujoco.MjData, model: mujoco.MjModel,
                       profile: ModularProfile) -> list[float]:
    if not profile._slide_coordinates:
        _bind_coordinates(model, profile)
    return [sum(float(data.qpos[q] - model.qpos0[q]) for q, _ in slides)
            for slides in profile._slide_coordinates]


def snapshot(model: mujoco.MjModel, data: mujoco.MjData,
             profile: ModularProfile) -> dict:
    """Return per-module geometry and bend diagnostics for any profile size."""
    if not profile._boundary_sites:
        _bind_coordinates(model, profile)
    boundaries = [data.site_xpos[site].copy() for site in profile._boundary_sites]
    angles = []
    for index in range(profile.module_count):
        z0 = data.site_xmat[profile._boundary_sites[index]].reshape(3, 3)[:, 2]
        z1 = data.site_xmat[profile._boundary_sites[index + 1]].reshape(3, 3)[:, 2]
        cosine = float(np.clip(np.dot(z0, z1), -1.0, 1.0))
        angles.append(math.degrees(math.acos(cosine)))
    thresholds = np.asarray(profile.module_values("bend_reward_threshold_deg"), dtype=np.float64)
    weights = np.asarray(profile.module_values("bend_reward_weight"), dtype=np.float64)
    excess = np.maximum(np.deg2rad(np.asarray(angles)) - np.deg2rad(thresholds), 0.0)
    extensions = module_extension_m(data, model, profile)
    return {
        "t_s": float(data.time),
        "base_xyz_mm": (boundaries[0] * 1000).tolist(),
        "tip_xyz_mm": (boundaries[-1] * 1000).tolist(),
        "boundary_xz_mm": [[float(point[0] * 1000), float(point[2] * 1000)]
                           for point in boundaries],
        "module_extension_mm": [float(value * 1000) for value in extensions],
        "module_bend_deg": [float(value) for value in angles],
        "reward_exceeded": [bool(value > threshold)
                            for value, threshold in zip(angles, thresholds, strict=True)],
        "bend_reward_penalty": -float(np.dot(weights, np.square(excess))),
    }


def run_policy_free(duration_s: float, *, profile_path: str | Path | None = None,
                    control=(0.0, 0.0, 0.0, 0.0), sample_interval_s: float = 0.01) -> dict:
    model, data, profile = make_model(profile_path)
    if not math.isfinite(duration_s) or duration_s <= 0 or not math.isfinite(sample_interval_s) or sample_interval_s <= 0:
        raise ValueError("duration and sample interval must be finite and positive")
    control = np.asarray(control, dtype=np.float64)
    if control.shape != (4,) or not np.isfinite(control).all() or \
            np.any(control < model.actuator_ctrlrange[:, 0]) or np.any(control > model.actuator_ctrlrange[:, 1]):
        raise ValueError("control must be four finite motor torques within actuator_ctrlrange")
    stride = max(1, round(sample_interval_s / model.opt.timestep))
    for index in range(round(duration_s / model.opt.timestep)):
        step(model, data, profile, control=control)
        if (index + 1) % stride == 0:
            mujoco.mj_forward(model, data)
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise RuntimeError("modular profile simulation produced nonfinite state")
    return {"profile_id": profile.profile_id, "module_count": profile.module_count,
            "module_segment_ids": list(profile.module_segment_ids), "nq": model.nq, "nv": model.nv,
            "nu": model.nu, "nsensordata": model.nsensordata,
            "xml_sha256": __import__("hashlib").sha256(generate_profile_xml(profile).encode()).hexdigest(),
            "timestep_s": model.opt.timestep, "duration_s": float(data.time),
            "control_nm": control.tolist(), "qpos": data.qpos.tolist(),
            "qvel": data.qvel.tolist(), "tcp_xyz_m": data.site_xpos[model.site("tcp").id].tolist(),
            "sensordata": data.sensordata.tolist()}
