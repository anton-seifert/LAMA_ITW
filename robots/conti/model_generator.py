"""Generate a discretized, compressible continuum robot as standalone MJCF.

Only the Python standard library is needed to generate XML. All segment arrays
are ordered base to tip; their stiffnesses describe a WHOLE physical segment.
See parametric_model.md for calibration, assumptions, and numerical limits.
"""

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


# The calculation specifies a rate per degree but no specimen length.
REFERENCE_BEND_NM_PER_RAD = 0.0029 * 180 / math.pi
REFERENCE_AXIAL_N_PER_M = 490.5


@dataclass
class RobotParameters:
    lengths_m: list[float] = field(default_factory=lambda: [0.1] * 5)
    masses_kg: list[float] = field(default_factory=lambda: [0.028] * 5)
    elements_per_segment: list[int] = field(default_factory=lambda: [5] * 5)
    # Info repo, Documentation/Motor Selection/torque_calculation.py:
    # 0.0029 N m/degree, interpreted here as a whole-segment bending stiffness.
    bending_stiffness_nm_per_rad: list[float] = field(
        default_factory=lambda: [REFERENCE_BEND_NM_PER_RAD] * 5)
    # Provisional user estimate: 0.5 kg * 9.81 m/s^2 / 0.01 m PER SEGMENT.
    axial_stiffness_n_per_m: list[float] = field(default_factory=lambda: [REFERENCE_AXIAL_N_PER_M] * 5)
    bending_damping_nm_s_per_rad: list[float] = field(default_factory=lambda: [0.01] * 5)
    axial_damping_n_s_per_m: list[float] = field(default_factory=lambda: [5.0] * 5)
    # Axial travel is provisional. No mechanical 45-degree bend stop was measured.
    max_compression_m: list[float] = field(default_factory=lambda: [0.02] * 5)
    max_bend_deg: list[float] | None = None  # Explicit legacy limits only.
    # One radius at each shared boundary: n segments have n+1 guide stations.
    routing_radii_m: list[float] = field(default_factory=lambda: [0.025] * 6)
    backbone_radius_m: float = 0.006
    pulley_radius_m: float = 0.01
    max_motor_torque_nm: float = 4.6
    # Conservative step for abrupt full-torque loading of this very light arm.
    timestep_s: float = 0.000005
    # Total stop activation margin per segment, split over its elements.
    axial_stop_margin_m: float = 0.0006
    gravity_m_s2: list[float] = field(default_factory=lambda: [0.0, 0.0, -9.81])
    floor_z_m: float = -0.8

    def validate(self):
        """Reject unit/shape mistakes before emitting a partially usable file."""
        if not isinstance(self.lengths_m, (list, tuple)) or not self.lengths_m:
            raise ValueError("lengths_m must be a nonempty array")
        count = len(self.lengths_m)
        arrays = (
            "lengths_m", "masses_kg", "elements_per_segment",
            "bending_stiffness_nm_per_rad", "axial_stiffness_n_per_m",
            "bending_damping_nm_s_per_rad", "axial_damping_n_s_per_m",
            "max_compression_m",
        )
        if self.max_bend_deg is not None:
            arrays += ("max_bend_deg",)
        for name in arrays:
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)) or len(values) != count:
                raise ValueError(f"{name} must contain {count} values (one per segment)")
            for value in values:
                if (isinstance(value, bool) or not isinstance(value, (float, int))
                        or not math.isfinite(value)):
                    raise ValueError(f"{name} must contain finite numbers")
                if "damping" in name:
                    if value < 0:
                        raise ValueError(f"{name} must be nonnegative")
                elif value <= 0:
                    raise ValueError(f"{name} must be positive")
        if any(not isinstance(n, int) for n in self.elements_per_segment):
            raise ValueError("elements_per_segment must contain positive integers")
        if any(c >= length for c, length in zip(self.max_compression_m, self.lengths_m)):
            raise ValueError("max_compression_m must be smaller than the segment length")
        if self.max_bend_deg is not None and any(
                angle >= 90 * n for angle, n in zip(self.max_bend_deg, self.elements_per_segment)):
            raise ValueError("max_bend_deg / elements_per_segment must be less than 90 degrees")
        if (not isinstance(self.routing_radii_m, (list, tuple))
                or len(self.routing_radii_m) != count + 1):
            raise ValueError("routing_radii_m needs n+1 values, one per segment boundary")
        for name in ("backbone_radius_m", "pulley_radius_m", "max_motor_torque_nm", "timestep_s",
                     "axial_stop_margin_m"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if any(2 * self.axial_stop_margin_m >= c for c in self.max_compression_m):
            raise ValueError("axial_stop_margin_m must be less than half each segment's compression travel")
        if any(isinstance(r, bool) or not isinstance(r, (int, float))
               or not math.isfinite(r) or r <= self.backbone_radius_m for r in self.routing_radii_m):
            raise ValueError("routing_radii_m must be finite and exceed backbone_radius_m")
        if (not isinstance(self.gravity_m_s2, (list, tuple)) or len(self.gravity_m_s2) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) for v in self.gravity_m_s2)):
            raise ValueError("gravity_m_s2 must contain three finite numbers")
        if (isinstance(self.floor_z_m, bool) or not isinstance(self.floor_z_m, (int, float))
                or not math.isfinite(self.floor_z_m)):
            raise ValueError("floor_z_m must be finite")


def _numbers(values):
    return " ".join(format(value, ".12g") for value in values)


def _add(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {key: str(value) for key, value in attrs.items()})


def _calibration(p):
    """Keep the W&B snapshot from attributing custom inputs to the reference estimates."""
    bending = ("Info repo motor calculation, 0.0029 Nm/deg interpreted per segment"
               if all(k == REFERENCE_BEND_NM_PER_RAD for k in p.bending_stiffness_nm_per_rad)
               else "custom segment values, calibration unspecified")
    axial = ("provisional 500g / 10mm per segment"
             if all(k == REFERENCE_AXIAL_N_PER_M for k in p.axial_stiffness_n_per_m)
             else "custom segment values, calibration unspecified")
    return f"Bending: {bending}. Axial: {axial}. Damping and stops unmeasured."


def generate_xml(parameters: RobotParameters | None = None, *, imu_boundary: int | None = None,
                 operating_limit_nm: float | None = None) -> str:
    """Return standalone MJCF; no callback, plugin, or state clipping required."""
    p = parameters if parameters is not None else RobotParameters()
    p.validate()
    if imu_boundary is not None and (type(imu_boundary) is not int or
                                     not 0 < imu_boundary < len(p.lengths_m)):
        raise ValueError("imu_boundary must identify an internal module boundary.")
    if operating_limit_nm is not None and not 0 < operating_limit_nm <= p.max_motor_torque_nm:
        raise ValueError("operating_limit_nm must lie within the motor range.")
    root = ET.Element("mujoco", model="parametric_continuum")
    root.append(ET.Comment("Generated by robots.conti.model_generator; edit the JSON parameters."))
    _add(root, "compiler", angle="radian", autolimits="true")
    _add(root, "option", timestep=p.timestep_s, integrator="implicitfast",
         gravity=_numbers(p.gravity_m_s2), solver="Newton", iterations="100", tolerance="1e-10")
    defaults = _add(root, "default")
    _add(defaults, "joint", limited="true", springref="0",
         solreflimit=_numbers([2 * p.timestep_s, 1]), solimplimit="0.9999 0.9999 0.001")
    # These are surrogate backbone nodes, not CAD surfaces. Contact with the
    # floor is enabled, but inter-node contacts must not oppose compression.
    _add(defaults, "geom", contype="2", conaffinity="1", friction="0.8 0.01 0.001")
    _add(defaults, "site", size="0.0015", rgba="0.9 0.7 0.2 1")
    custom = _add(root, "custom")
    _add(custom, "text", name="generator", data="robots.conti.model_generator v2")
    _add(custom, "text", name="parameters_json", data=json.dumps(asdict(p), sort_keys=True))
    _add(custom, "text", name="calibration", data=_calibration(p))
    if operating_limit_nm is not None:
        _add(custom, "numeric", name="operating_limit_nm", data=operating_limit_nm)
    world = _add(root, "worldbody")
    _add(world, "light", pos="1 -1 2", dir="-1 1 -2", diffuse="0.8 0.8 0.8")
    _add(world, "geom", name="floor", type="plane", pos=f"0 0 {p.floor_z_m}",
         size="2 2 0.1", rgba="0.2 0.25 0.3 1", contype="1", conaffinity="2")
    target = _add(world, "body", name="target", mocap="true", pos="0.2 0 0.3")
    _add(target, "geom", type="sphere", size="0.01", rgba="1 0.2 0.2 0.5",
         contype="0", conaffinity="0")
    base = _add(world, "body", name="base")
    _add(base, "geom", type="cylinder", size="0.035 0.005", pos="0 0 -0.005",
         rgba="0.3 0.3 0.3 1", contype="0", conaffinity="0")
    _add(base, "site", name="boundary_0_center", pos="0 0 0")
    _guides(base, 0, p.routing_radii_m[0])
    parent = base
    centreline_edges = []
    previous_site = "boundary_0_center"
    for segment, n in enumerate(p.elements_per_segment, 1):
        i = segment - 1
        h = p.lengths_m[i] / n
        guard = p.axial_stop_margin_m / n
        # Two endpoint lumps per element preserve mass and neutral COM. This
        # also avoids inventing massless moving bodies or changing total mass
        # when refining the discretization.
        half_mass = p.masses_kg[i] / (2 * n)
        radius = p.backbone_radius_m
        inertia = _numbers([half_mass * radius**2 * 0.4] * 3)
        colour = "0.15 0.7 0.45 1" if segment % 2 else "0.1 0.45 0.8 1"
        # The soft module threshold belongs to the reward, independent of resolution.
        bend_limits = {"limited": "false"}
        if p.max_bend_deg is not None:
            limit = math.radians(p.max_bend_deg[i]) / n
            bend_limits = {"limited": "true", "range": _numbers([-limit, limit])}
        for element in range(1, n + 1):
            prefix = f"seg{segment}_elem{element}"
            bend = _add(parent, "body", name=f"{prefix}_bend")
            _add(bend, "inertial", pos="0 0 0", mass=half_mass, diaginertia=inertia)
            for axis, vector in (("x", "1 0 0"), ("y", "0 1 0")):
                _add(bend, "joint", name=f"{prefix}_bend_{axis}", type="hinge", axis=vector,
                     **bend_limits, stiffness=n * p.bending_stiffness_nm_per_rad[i],
                     damping=n * p.bending_damping_nm_s_per_rad[i])
            # Start at the activation margin, avoiding an artificial impact
            # during mj_resetData. With ref=-guard and pos=h-guard, physical
            # length remains exactly h+q, with elastic rest at q=0.
            endpoint = _add(bend, "body", name=f"{prefix}_end", pos=_numbers([0, 0, h - guard]))
            _add(endpoint, "inertial", pos="0 0 0", mass=half_mass, diaginertia=inertia)
            # Slide is on a child of the bending frame: shortening follows the
            # bent element axis, rather than translating along a parent axis.
            _add(endpoint, "joint", name=f"{prefix}_compression", type="slide", axis="0 0 1",
                 range=_numbers([-p.max_compression_m[i] / n, 0]),
                 ref=-guard, margin=guard,
                 stiffness=n * p.axial_stiffness_n_per_m[i],
                 damping=n * p.axial_damping_n_s_per_m[i])
            _add(endpoint, "geom", name=f"{prefix}_node", type="sphere", size=radius, rgba=colour)
            site = f"{prefix}_center"
            _add(endpoint, "site", name=site, pos="0 0 0", rgba=colour)
            centreline_edges.append((previous_site, site, colour))
            previous_site = site
            parent = endpoint
        _add(parent, "site", name=f"boundary_{segment}_center", pos="0 0 0")
        _guides(parent, segment, p.routing_radii_m[segment])
    _add(parent, "site", name="tcp", pos="0 0 0", size="0.004", rgba="1 0 0.9 1")
    tendons = _add(root, "tendon")
    for tendon in range(4):
        spatial = _add(tendons, "spatial", name=f"drive_{tendon + 1}", width="0.0008",
                       stiffness="0", damping="0", rgba="0.95 0.55 0.12 1")
        for boundary in range(len(p.lengths_m) + 1):
            _add(spatial, "site", site=f"guide_{boundary}_{tendon + 1}")
    # Zero-force visual tendons follow the shrinking centreline exactly. They
    # are not extra routing guides for the four physical drive tendons.
    for edge, (start, end, colour) in enumerate(centreline_edges):
        spatial = _add(tendons, "spatial", name=f"backbone_visual_{edge}",
                       width=radius / 2, stiffness="0", damping="0", rgba=colour)
        _add(spatial, "site", site=start)
        _add(spatial, "site", site=end)
    actuators = _add(root, "actuator")
    for tendon in range(4):
        _add(actuators, "motor", name=f"motor_{tendon + 1}", tendon=f"drive_{tendon + 1}",
             gear=-1 / p.pulley_radius_m, ctrllimited="true", forcelimited="true",
             ctrlrange=_numbers([0, operating_limit_nm or p.max_motor_torque_nm]),
             forcerange=_numbers([0, p.max_motor_torque_nm]))
    sensors = _add(root, "sensor")
    _add(sensors, "accelerometer", name="accel", site="tcp")
    _add(sensors, "gyro", name="gyro", site="tcp")
    if imu_boundary is not None:
        site = f"boundary_{imu_boundary}_center"
        _add(sensors, "accelerometer", name="accel_arm", site=site)
        _add(sensors, "gyro", name="gyro_arm", site=site)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def _guides(body, boundary, radius):
    for tendon, (x, y) in enumerate(((radius, 0), (0, radius), (-radius, 0), (0, -radius)), 1):
        _add(body, "site", name=f"guide_{boundary}_{tendon}", pos=_numbers([x, y, 0]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path, help="JSON arrays and global settings; omitted keys use defaults")
    parser.add_argument("--output", type=Path, help="MJCF destination (default: print XML to stdout)")
    parser.add_argument("--imu-boundary", type=int, help="Add an IMU after this module, counted from the base")
    parser.add_argument("--write-defaults", type=Path, help="Write editable default JSON and exit")
    args = parser.parse_args(argv)
    if args.write_defaults:
        args.write_defaults.write_text(json.dumps(asdict(RobotParameters()), indent=2) + "\n")
        return
    try:
        values = json.loads(args.parameters.read_text()) if args.parameters else {}
        xml = generate_xml(RobotParameters(**values), imu_boundary=args.imu_boundary)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    if args.output:
        args.output.write_text(xml)
    else:
        print(xml, end="")


if __name__ == "__main__":
    main()
