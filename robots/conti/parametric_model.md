# Parametric continuum model

Edit `robots/conti/segment_parameters.json`, then generate a standalone MuJoCo
description from the repository root:

```bash
python -m robots.conti.model_generator \
  --parameters robots/conti/segment_parameters.json \
  --output assets/continuum_parametric.xml
if [ "${XDG_SESSION_TYPE:-}" = wayland ] && [ -n "${DISPLAY:-}" ]; then
    export PYGLFW_LIBRARY_VARIANT="${PYGLFW_LIBRARY_VARIANT:-x11}"
fi
python -m mujoco.viewer --mjcf=assets/continuum_parametric.xml
```

Generation uses only Python's standard library. The XML runs directly in MuJoCo
3.4.0; it needs no callbacks, plugins, CAD files, or post-step position clipping.
Without `--output`, the generator prints XML to stdout. Use `--write-defaults
/tmp/my_segments.json` to create another editable parameter file. Explicit CLI
paths are relative to the caller's working directory.

The supplied model has **five physical segments**, each **100 mm long and 28 g**,
with **five elements per segment**. Total moving mass is 140 g. It has four
continuous drive tendons, routed at the base and at the five segment ends.
An internal element is a numerical subdivision, not another printed segment
and not an extra tendon guide. Adjacent segments share their boundary guide.

## Entering parameters

All segment arrays run from **base to tip** and must have the same length.
Changing the number of physical segments means updating every segment array.
Numbers use SI units. The optional legacy `max_bend_deg` array uses degrees.

| JSON field | Meaning | Supplied value per segment |
| --- | --- | --- |
| `lengths_m` | Uncompressed physical length | 0.100 m |
| `masses_kg` | Total segment mass | 0.028 kg |
| `elements_per_segment` | Number of numerical elements | 5 |
| `bending_stiffness_nm_per_rad` | Whole-segment rotational stiffness, same in both bending directions | 0.16615776 N·m/rad |
| `axial_stiffness_n_per_m` | Whole-segment longitudinal stiffness | 490.5 N/m |
| `bending_damping_nm_s_per_rad` | Whole-segment bending damping; unmeasured | 0.01 N·m·s/rad |
| `axial_damping_n_s_per_m` | Whole-segment axial damping; unmeasured | 5 N·s/m |
| `max_compression_m` | Total shortening before the compression stop; unmeasured | 0.020 m |
| `max_bend_deg` | Optional legacy limits per bending axis | `null` (free bending) |

`routing_radii_m` has **one more entry than the segment arrays**, since it describes
the shared boundaries. Its default is 0.025 m at every boundary, from the Info
repository's motor calculation. For example, two segments use three radii.

Global settings also include `backbone_radius_m` (surrogate node/inertia radius),
`pulley_radius_m`, `max_motor_torque_nm`, `timestep_s`, `axial_stop_margin_m`,
`gravity_m_s2`, and `floor_z_m`. Unknown keys and invalid array sizes are rejected.
The generated XML embeds the complete parameter JSON for reproducibility.

The Python API takes the same arrays:

```python
from pathlib import Path
from robots.conti.model_generator import RobotParameters, generate_xml

p = RobotParameters()
p.masses_kg = [0.028, 0.028, 0.028, 0.030, 0.035]
p.elements_per_segment = [4, 4, 5, 5, 6]
p.axial_stiffness_n_per_m = [490.5, 490.5, 600.0, 600.0, 700.0]
Path("assets/my_robot.xml").write_text(generate_xml(p))
```

## Calibration and mechanical approximation

The Info repository's `Documentation/Motor Selection/torque_calculation.py`
contains `krot = 0.0029`, labelled as moment per degree. This model interprets
that as **N·m/degree for one physical segment**, converting it as:

`K_bend = 0.0029 × 180 / π = 0.16615776 N·m/rad`.

That script alone does not establish the specimen length or measurement method;
the per-segment interpretation still needs experimental confirmation.

**Upright stability.** This default loses its upright pose after a tiny
perturbation under gravity. An [experimental alternative](../../docs/experiments/conti-upright.md)
tests a different reference length and higher damping. It is opt-in and
has not been calibrated against real modules.

Axial stiffness is the user's provisional **per-segment** estimate:

`K_axial = (0.5 kg × 9.81 m/s²) / 0.01 m = 490.5 N/m`.

This is a load–shortening calibration with the segment held straight. The arm
may also bend or buckle under a compressive tip load. Self-weight contributes
additional load; a free, gravity-loaded arm is not the same calibration fixture.

For a segment divided into `n` elements:

- Each element has length `L/n`, mass `m/n`, and compression travel `C/n`.
- Each axial spring has stiffness `n × K_axial`.
- Each bending hinge has stiffness `n × K_bend`.
- Damping also scales by `n`, preserving series compliance for uniform motion.

Thus springs in series recover the requested whole-segment stiffness; refinement
does not silently soften the arm. The bending relation is for a pure moment in
one plane. Large combined-axis bends remain a discrete approximation.

The generated hinges are free to bend past 45°. For the RL task, the angle
between the two boundary +Z axes of each physical segment incurs a quadratic
penalty above `bending_limit_deg`. Opposite bends in adjacent segments count
independently. Bends within one segment can cancel. To migrate a v1 parameter
file, set `max_bend_deg` to `null` and adopt the timestep and margin below.
An explicit array intentionally restores the old per-axis constraints.

Each element has two bending hinges and an axial slide in their rotated frame.
There is no independent twist or shear DOF. “Radial stiffness” here means bending
about the two transverse axes, not compression of the segment's cross-section.
Mass is lumped equally at each element's two endpoints; the small spherical
inertias are a surrogate, not measured CAD inertias.

The visual backbone follows moving endpoints, so its rendered length actually
shortens. Extra zero-force `backbone_visual_*` tendons draw this centreline; only
`drive_1` through `drive_4` transmit motor loads. Contact with the floor is enabled
for the backbone nodes. Self-contact and cable friction, stretch, slack, motor
inertia/delay, and the detailed printed-segment geometry are not modeled.

## Preventing extension

For every element, the slide coordinate obeys the intended range `[-C/n, 0]`.
Its physical centreline length is `L/n + q`, so negative displacement shortens
the element, and positive displacement would be extension. Positive motor
torque pulls through `gear = -1/pulley_radius_m`; both motor control and motor
force are bounded to `[0, max_motor_torque_nm]`. Releasing a motor applies zero
torque and does not push its tendon.

MuJoCo limits are **soft numerical constraints**, not mathematically exact
inequalities. See the [MuJoCo joint reference](https://mujoco.readthedocs.io/en/3.4.0/XMLreference.html#body-joint)
and [constraint solver documentation](https://mujoco.readthedocs.io/en/3.4.0/modeling.html#solver-parameters).
Plain limits at the old timestep allowed visible transient stretch under abrupt
full-torque loading. The generated model uses a **5 µs** physics step, strong
stop impedance, and a **0.60 mm total activation margin per segment**
(120 µm per element with five elements).

The reference configuration starts at that small margin to avoid an artificial
initial impact. Its centreline length is **497 mm**, while the sum of nominal
uncompressed segment lengths is **500 mm**. Spring equilibrium remains at `q=0`.
The margin slightly precompresses an unloaded segment and affects very small
loads near zero and near the compression stop; it does not change the 10 mm
calibration point measured from nominal length. From the precompressed
reference pose, the same load shortens one segment by 9.4 mm.
Compression stops can also have transient numerical
penetration under severe loading; they are provisional travel limits, not
calibrated hard mechanical stops.

The full-torque regression checks every slide at every physics step, including
release, diagonal reversals and changes between individual/opposing tendons. It requires extension
to remain below **10 µm per element** and finite states without MuJoCo warnings.
This is a numerical acceptance tolerance, not a claim of mathematically zero
extension for arbitrary parameters or externally edited states. After changing
mass, stiffness, damping, element count, timestep, or torque, rerun physical
checks and reduce the timestep if necessary.

The 4.6 N·m motor limit with a 10 mm pulley permits 460 N per tendon. This is far
beyond the 4.905 N load used for the provisional compression calibration: full
torque drives the soft backbone into its stops and can fold it back over
itself. There is no self-contact. Use these loads for numerical stress tests
only. The nominal pipeline's 0.1 N·m operating limit also needs calibration
before applying it to this softer model.

## Testing and use with the existing pipeline

```bash
python -m unittest discover -s tests -p test_conti_model_generator.py -v
python -m robots.conti.stress_test --seed 786321
```

Tests cover XML compilation, masses, guide placement, parameter validation,
load–shortening and moment–angle calibration at several discretizations,
nonuniform segments, bent-axis shortening, motor pull direction, and motor
loading/release. No RL training is necessary for these mechanical checks.

To opt into this model for a new experiment:

```python
from robots.conti.settings import get_config

config = get_config()
config["robot_model_path"] = "assets/continuum_parametric.xml"
# Keep these consistent with the generator: the environment overrides the XML.
config["max_motor_torque_nm"] = 4.6
config["pulley_radius_m"] = 0.01
config["control_timestep_s"] = 0.01  # 2,000 physics substeps per control step.
```

The model preserves `floor`, `tcp`, `target`, four actuators, and the TCP
accelerometer/gyro observation order. It has `nq=nv=75`, `nu=4` with the supplied
discretization. The single-IMU actor receives 12 motor values, six IMU
channels and three target coordinates. See the [observation contract](README.md).

Training defaults to the six-link nominal model. The original parametric XML
passes the axial checks, but some asymmetric starts fail to settle within
7 seconds. Reachability and policy performance need separate checks.
Changing geometry or dynamics requires a new policy and matching test suite.
