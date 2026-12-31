"""Experimental, policy-free four-module continuum mechanics profile.

The compiled MJCF contains the native linear springs and damping. This module
adds only the nonlinear axial and bending corrections before each MuJoCo step;
calling ``mujoco.mj_step`` directly bypasses those corrections.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from robots.conti.model_generator import RobotParameters, generate_xml


DEFAULT_PROFILE = Path(__file__).with_name("profiles") / "four_module_glass_trial.json"


@dataclass
class ExperimentalProfile:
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
    _slide_coordinates: tuple = field(default=(), repr=False, compare=False)
    _bend_coordinates: tuple = field(default=(), repr=False, compare=False)
    _boundary_sites: tuple = field(default=(), repr=False, compare=False)

    def validate(self) -> None:
        if self.module_count != 4:
            raise ValueError("four_module_glass_trial requires exactly four modules")
        if self.elements_per_module < 1:
            raise ValueError("elements_per_module must be positive")
        positive = (
            self.module_length_m, self.module_mass_kg, self.timestep_s,
            self.routing_radius_m, self.backbone_radius_m, self.pulley_radius_m,
            self.max_motor_torque_nm, self.operating_limit_nm,
            self.axial_linear_stiffness_n_per_m,
            self.axial_cubic_stiffness_n_per_m3, self.axial_knee_m,
            self.bending_k0_nm_per_rad, self.bending_kinf_nm_per_rad,
            self.bending_theta0_rad, self.bend_reward_threshold_deg,
        )
        if any(not math.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("profile stiffnesses, lengths, radii, timestep and limits must be positive")
        if (not math.isfinite(self.axial_damping_n_s_per_m) or
                not math.isfinite(self.bending_damping_nm_s_per_rad) or
                self.axial_damping_n_s_per_m < 0 or self.bending_damping_nm_s_per_rad < 0):
            raise ValueError("damping must be nonnegative")
        if not math.isfinite(self.bend_reward_weight) or self.bend_reward_weight < 0:
            raise ValueError("bend_reward_weight must be finite and nonnegative")
        if self.operating_limit_nm > self.max_motor_torque_nm:
            raise ValueError("operating_limit_nm must not exceed the motor torque ceiling")
        if self.bending_k0_nm_per_rad <= self.bending_kinf_nm_per_rad:
            raise ValueError("degressive bending requires k0 > kinf")
        if (not isinstance(self.gravity_m_s2, (list, tuple)) or len(self.gravity_m_s2) != 3 or
                not all(math.isfinite(v) for v in self.gravity_m_s2)):
            raise ValueError("gravity_m_s2 must contain three finite components")
        if self.axial_limits_enabled:
            raise ValueError("this profile intentionally has no axial travel limits")
        if self.bend_threshold_is_hard_stop:
            raise ValueError("45 degrees is diagnostic/reward metadata, not a joint stop")


def load_profile(path: str | Path | None = None) -> ExperimentalProfile:
    profile_path = Path(path) if path is not None else DEFAULT_PROFILE
    values = json.loads(profile_path.read_text(encoding="utf-8"))
    values["gravity_m_s2"] = tuple(values["gravity_m_s2"])
    profile = ExperimentalProfile(**values)
    profile.validate()
    return profile


def axial_nonlinear_restoring_force(extension_m: float,
                                    profile: ExperimentalProfile) -> float:
    """Return only the signed cubic correction; native MJCF supplies K*x.

    Positive ``extension_m`` lengthens a module. Negative values compress it.
    The correction is odd about zero and therefore acts in both directions.
    """
    over_knee = max(abs(extension_m) - profile.axial_knee_m, 0.0)
    return -math.copysign(profile.axial_cubic_stiffness_n_per_m3 * over_knee**3,
                          extension_m) if over_knee else 0.0


def axial_restoring_force(extension_m: float, profile: ExperimentalProfile) -> float:
    """Return the complete axial spring force, excluding viscous damping."""
    return (-profile.axial_linear_stiffness_n_per_m * extension_m
            + axial_nonlinear_restoring_force(extension_m, profile))


def bending_nonlinear_moment(theta_rad: float, profile: ExperimentalProfile) -> float:
    """Return the degressive correction added to the native kinf spring."""
    return -(profile.bending_k0_nm_per_rad - profile.bending_kinf_nm_per_rad) * \
        profile.bending_theta0_rad * math.tanh(theta_rad / profile.bending_theta0_rad)


def bending_restoring_moment(theta_rad: float, profile: ExperimentalProfile) -> float:
    """Return the complete degressive, signed module restoring moment."""
    return -profile.bending_kinf_nm_per_rad * theta_rad + \
        bending_nonlinear_moment(theta_rad, profile)


def generate_profile_xml(profile: ExperimentalProfile | None = None, *,
                         imu_boundary: int | None = None) -> str:
    """Create honest MJCF with exact nominal length and both axial stops disabled.

    MuJoCo joint springs are linear. The custom text in MJCF documents that
    nonlinear corrections require :func:`step` or :func:`apply_profile_forces`.
    """
    profile = profile or load_profile()
    profile.validate()
    n = profile.module_count
    e = profile.elements_per_module
    generated = RobotParameters(
        lengths_m=[profile.module_length_m] * n,
        masses_kg=[profile.module_mass_kg] * n,
        elements_per_segment=[e] * n,
        bending_stiffness_nm_per_rad=[profile.bending_kinf_nm_per_rad] * n,
        axial_stiffness_n_per_m=[profile.axial_linear_stiffness_n_per_m] * n,
        bending_damping_nm_s_per_rad=[profile.bending_damping_nm_s_per_rad] * n,
        axial_damping_n_s_per_m=[profile.axial_damping_n_s_per_m] * n,
        # Placeholder generator ranges are removed below. A positive margin is
        # needed only to pass the generator's nominal stop validation.
        max_compression_m=[0.02] * n,
        routing_radii_m=[profile.routing_radius_m] * (n + 1),
        backbone_radius_m=profile.backbone_radius_m,
        pulley_radius_m=profile.pulley_radius_m,
        max_motor_torque_nm=profile.max_motor_torque_nm,
        timestep_s=profile.timestep_s,
        axial_stop_margin_m=0.0006,
        gravity_m_s2=list(profile.gravity_m_s2),
    )
    root = ET.fromstring(generate_xml(
        generated, imu_boundary=imu_boundary,
        operating_limit_nm=profile.operating_limit_nm))
    for module in range(1, n + 1):
        element_length = profile.module_length_m / e
        for element in range(1, e + 1):
            prefix = f"seg{module}_elem{element}"
            endpoint = root.find(f".//body[@name='{prefix}_end']")
            slide = root.find(f".//joint[@name='{prefix}_compression']")
            if endpoint is None or slide is None:
                raise RuntimeError(f"generated MJCF is missing {prefix} slide")
            endpoint.set("pos", f"0 0 {element_length:.12g}")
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
    profile_values = {name: value for name, value in vars(profile).items()
                      if not name.startswith("_")}
    ET.SubElement(custom, "text", {
        "name": "experimental_profile_json",
        "data": json.dumps(profile_values, sort_keys=True, separators=(",", ":")),
    })
    ET.SubElement(custom, "text", {
        "name": "experimental_runtime",
        "data": ("Nonlinear axial and degressive bending corrections are applied by "
                 "robots.conti.experimental_profile.step; direct mj_step omits them."),
    })
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def _bind_coordinates(model: mujoco.MjModel, profile: ExperimentalProfile) -> None:
    slides: list[list[tuple[int, int]]] = [[] for _ in range(profile.module_count)]
    bends: list[list[tuple[int, int, str]]] = [[] for _ in range(profile.module_count)]
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
        qpos = int(model.jnt_qposadr[joint_id])
        dof = int(model.jnt_dofadr[joint_id])
        if name.endswith("_compression"):
            module = int(name.split("_")[0][3:]) - 1
            slides[module].append((qpos, dof))
        elif "_bend_" in name:
            module = int(name.split("_")[0][3:]) - 1
            axis = name.rsplit("_", 1)[-1]
            bends[module].append((qpos, dof, axis))
    if any(len(group) != profile.elements_per_module for group in slides):
        raise RuntimeError("generated model has an unexpected number of axial joints")
    if any(len(group) != 2 * profile.elements_per_module for group in bends):
        raise RuntimeError("generated model has an unexpected number of bending joints")
    profile._slide_coordinates = tuple(tuple(group) for group in slides)
    profile._bend_coordinates = tuple(tuple(group) for group in bends)
    profile._boundary_sites = tuple(
        model.site(f"boundary_{index}_center").id for index in range(profile.module_count + 1))


def make_model(profile_path: str | Path | None = None, *, imu_boundary: int | None = None
               ) -> tuple[mujoco.MjModel, mujoco.MjData, ExperimentalProfile]:
    """Compile the experimental profile and bind coordinates for :func:`step`.

    ``imu_boundary`` optionally instruments one internal module boundary, counted
    from the base. The TCP IMU remains first in the sensor contract.
    """
    profile = load_profile(profile_path)
    model = mujoco.MjModel.from_xml_string(
        generate_profile_xml(profile, imu_boundary=imu_boundary))
    data = mujoco.MjData(model)
    _bind_coordinates(model, profile)
    slide_ids = [
        joint_id for joint_id in range(model.njnt)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or "").endswith(
            "_compression")]
    if any(model.jnt_limited[joint_id] for joint_id in slide_ids):
        raise RuntimeError("profile MJCF unexpectedly retained an axial stop")
    if any(model.jnt_margin[joint_id] != 0.0 for joint_id in slide_ids):
        raise RuntimeError("profile MJCF unexpectedly retained an axial margin")
    mujoco.mj_forward(model, data)
    if any(abs(data.qpos[qpos]) > 1e-15 for slides in profile._slide_coordinates
           for qpos, _ in slides):
        raise RuntimeError("profile axial spring references must initialize at qpos=0")
    boundary_positions = np.asarray([data.site_xpos[site] for site in profile._boundary_sites])
    lengths = np.linalg.norm(np.diff(boundary_positions, axis=0), axis=1)
    if not np.allclose(lengths, profile.module_length_m, rtol=0.0, atol=1e-10):
        raise RuntimeError("profile initial module lengths do not match the glass L0")
    return model, data, profile


def make_four_local_axial_model() -> tuple[mujoco.MjModel, mujoco.MjData, ExperimentalProfile]:
    """Build the viewer variant from the glass trial's compiled model."""
    model, data, profile = make_model()
    elements = profile.elements_per_module
    module_stiffness = (0.8307888029396937, 0.7105258686264625, 0.5902629343132312, 0.47)
    for stiffness, bends in zip(module_stiffness, profile._bend_coordinates, strict=True):
        for _, dof, _ in bends:
            model.jnt_stiffness[model.dof_jntid[dof]] = stiffness * elements
            model.dof_damping[dof] = 0.009 * elements

    local_profile = replace(
        profile,
        profile_id="four-local-axial",
        description="Viewer-only variant with per-slide axial progression and linear bending.",
        axial_knee_m=profile.axial_knee_m / elements,
        axial_cubic_stiffness_n_per_m3=profile.axial_cubic_stiffness_n_per_m3 * elements**3,
    )
    mujoco.mj_forward(model, data)
    return model, data, local_profile


def step_four_local_axial(model: mujoco.MjModel, data: mujoco.MjData,
                          profile: ExperimentalProfile, *, nstep: int) -> None:
    """Apply the local cubic correction before every viewer physics step."""
    for _ in range(nstep):
        data.qfrc_applied[:] = 0.0
        for slides in profile._slide_coordinates:
            for qpos, dof in slides:
                extension = float(data.qpos[qpos] - model.qpos0[qpos])
                data.qfrc_applied[dof] = axial_nonlinear_restoring_force(extension, profile)
        mujoco.mj_step(model, data)


def apply_profile_forces(model: mujoco.MjModel, data: mujoco.MjData,
                         profile: ExperimentalProfile) -> None:
    """Apply custom nonlinear terms to ``data.qfrc_applied`` for one physics step."""
    if not profile._slide_coordinates:
        _bind_coordinates(model, profile)
    data.qfrc_applied[:] = 0.0
    for slides in profile._slide_coordinates:
        extension = sum(float(data.qpos[qpos] - model.qpos0[qpos]) for qpos, _ in slides)
        correction = axial_nonlinear_restoring_force(extension, profile)
        if correction:
            for _, dof in slides:
                data.qfrc_applied[dof] += correction
    elements = profile.elements_per_module
    for bends in profile._bend_coordinates:
        for qpos, dof, _axis in bends:
            theta = elements * float(data.qpos[qpos] - model.qpos0[qpos])
            data.qfrc_applied[dof] += bending_nonlinear_moment(theta, profile)


def step(model: mujoco.MjModel, data: mujoco.MjData, profile: ExperimentalProfile, *,
         nstep: int = 1, control: list[float] | tuple[float, ...] | np.ndarray | None = None
         ) -> None:
    """Advance MuJoCo while applying profile-specific nonlinear forces each step."""
    if isinstance(nstep, bool) or not isinstance(nstep, int) or nstep < 1:
        raise ValueError("nstep must be a positive integer")
    if control is not None:
        values = np.asarray(control, dtype=float)
        if values.shape != (model.nu,) or not np.isfinite(values).all():
            raise ValueError(f"control must contain {model.nu} finite motor torques")
        if np.any(values < model.actuator_ctrlrange[:, 0]) or np.any(
                values > model.actuator_ctrlrange[:, 1]):
            raise ValueError("control is outside the profile motor range")
        data.ctrl[:] = values
    for _ in range(nstep):
        apply_profile_forces(model, data, profile)
        mujoco.mj_step(model, data)


def module_extension_m(data: mujoco.MjData, model: mujoco.MjModel,
                       profile: ExperimentalProfile) -> list[float]:
    if not profile._slide_coordinates:
        _bind_coordinates(model, profile)
    return [sum(float(data.qpos[qpos] - model.qpos0[qpos]) for qpos, _ in slides)
            for slides in profile._slide_coordinates]


def snapshot(model: mujoco.MjModel, data: mujoco.MjData,
             profile: ExperimentalProfile) -> dict:
    if not profile._boundary_sites:
        _bind_coordinates(model, profile)
    boundaries = [data.site_xpos[site].copy() for site in profile._boundary_sites]
    angles = []
    for index in range(profile.module_count):
        z0 = data.site_xmat[profile._boundary_sites[index]].reshape(3, 3)[:, 2]
        z1 = data.site_xmat[profile._boundary_sites[index + 1]].reshape(3, 3)[:, 2]
        cosine = float(np.clip(np.dot(z0, z1), -1.0, 1.0))
        angles.append(math.degrees(math.acos(cosine)))
    extensions = module_extension_m(data, model, profile)
    excess = np.maximum(
        np.deg2rad(np.asarray(angles)) - math.radians(profile.bend_reward_threshold_deg), 0.0)
    return {
        "t_s": float(data.time),
        "base_xyz_mm": (boundaries[0] * 1000).tolist(),
        "tip_xyz_mm": (boundaries[-1] * 1000).tolist(),
        "boundary_xz_mm": [[float(point[0] * 1000), float(point[2] * 1000)]
                           for point in boundaries],
        "module_extension_mm": [float(value * 1000) for value in extensions],
        "module_bend_deg": [float(value) for value in angles],
        "reward_exceeded": [bool(value > profile.bend_reward_threshold_deg) for value in angles],
        "bend_reward_penalty": -profile.bend_reward_weight * float(excess @ excess),
    }


def run_policy_free(duration_s: float, *, profile_path: str | Path | None = None,
                    initial_bend_deg: float = 0.0,
                    control: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0),
                    sample_interval_s: float = 0.01) -> dict:
    model, data, profile = make_model(profile_path)
    if not math.isfinite(duration_s) or not math.isfinite(sample_interval_s) or \
            duration_s <= 0 or sample_interval_s <= 0:
        raise ValueError("duration and sample interval must be positive")
    if not math.isfinite(initial_bend_deg):
        raise ValueError("initial bend must be finite")
    bend_q = math.radians(initial_bend_deg) / (
        profile.module_count * profile.elements_per_module)
    for bends in profile._bend_coordinates:
        for qpos, _, axis in bends:
            if axis == "y":
                data.qpos[qpos] = bend_q
    mujoco.mj_forward(model, data)
    stride = max(1, round(sample_interval_s / model.opt.timestep))
    steps = round(duration_s / model.opt.timestep)
    samples = [snapshot(model, data, profile)]
    for index in range(steps):
        step(model, data, profile, control=control)
        if (index + 1) % stride == 0:
            mujoco.mj_forward(model, data)
            samples.append(snapshot(model, data, profile))
    if not math.isclose(samples[-1]["t_s"], float(data.time), abs_tol=1e-12):
        mujoco.mj_forward(model, data)
        samples.append(snapshot(model, data, profile))
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise RuntimeError("profile simulation produced nonfinite state")
    if data.warning.number.any():
        raise RuntimeError(f"MuJoCo warning counts: {data.warning.number.tolist()}")
    return {
        "profile_id": profile.profile_id,
        "mujoco_version": mujoco.__version__,
        "integrator": "implicitfast",
        "dt_s": model.opt.timestep,
        "duration_s": float(data.time),
        "initial_bend_deg": initial_bend_deg,
        "control_torque_nm": list(control),
        "samples": samples,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE,
                        help="experimental four-module profile JSON")
    parser.add_argument("--duration-s", type=float, default=1.0)
    parser.add_argument("--initial-bend-deg", type=float, default=0.0,
                        help="total signed y-axis bend, distributed over the arm")
    parser.add_argument("--control-nm", type=float, nargs=4, default=(0.0, 0.0, 0.0, 0.0),
                        metavar=("M1", "M2", "M3", "M4"),
                        help="constant pulling motor torques in N m")
    parser.add_argument("--sample-interval-s", type=float, default=0.01)
    parser.add_argument("--output", type=Path, help="write policy-free trace JSON instead of stdout")
    args = parser.parse_args(argv)
    result = run_policy_free(args.duration_s, profile_path=args.profile,
                             initial_bend_deg=args.initial_bend_deg,
                             control=tuple(args.control_nm),
                             sample_interval_s=args.sample_interval_s)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
