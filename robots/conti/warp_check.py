"""Opt-in MuJoCo Warp compatibility probe for the generated Conti arm MJCF.

This checks model conversion and one small CPU step. It is not a training
backend or a performance benchmark, and importing this module does not require
MuJoCo Warp to be installed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, fields
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile

import numpy as np

from robots.conti.model_generator import RobotParameters, generate_xml


CONTINUUM_DIR = Path(__file__).resolve().parent
DEFAULT_PARAMETERS = CONTINUUM_DIR / "segment_parameters_upright_trial.json"


def build_arm_xml(*, parameters: Path = DEFAULT_PARAMETERS, elements: int = 3,
                  step_us: float = 100.0, max_control_torque_nm: float | None = None,
                  imu_boundary: int | None = None) -> str:
    """Generate the standard five-module arm XML without importing the RL stack."""
    if elements < 1:
        raise ValueError("elements must be positive.")
    if not np.isfinite(step_us) or step_us <= 0 or step_us > 10_000:
        raise ValueError("step_us must be finite and in (0, 10000].")
    if max_control_torque_nm is not None and (
        not np.isfinite(max_control_torque_nm) or max_control_torque_nm <= 0
    ):
        raise ValueError("max_control_torque_nm must be finite and positive.")
    # Match arm.py's standard profile: the parameter file is a partial
    # override on the upright-trial segment model, not a replacement model.
    values = asdict(RobotParameters())
    values.update(json.loads(DEFAULT_PARAMETERS.read_text()))
    configured = json.loads(Path(parameters).read_text())
    if not isinstance(configured, dict):
        raise ValueError("Parameter file must contain a JSON object.")
    control_limit = configured.pop("max_control_torque_nm", 0.010)
    valid_fields = {field.name for field in fields(RobotParameters)}
    unexpected = sorted(set(configured) - valid_fields)
    if unexpected:
        raise ValueError(f"Unknown robot parameter(s): {', '.join(unexpected)}")
    values.update(configured)
    values["elements_per_segment"] = [elements] * len(values["lengths_m"])
    values["timestep_s"] = step_us / 1e6
    if max_control_torque_nm is not None:
        control_limit = max_control_torque_nm
    if (isinstance(control_limit, bool) or not isinstance(control_limit, (int, float))
            or not np.isfinite(control_limit) or control_limit <= 0):
        raise ValueError("max_control_torque_nm must be finite and positive.")
    robot = RobotParameters(**values)
    return generate_xml(robot, imu_boundary=imu_boundary,
                        operating_limit_nm=control_limit)


def _enum_name(mujoco, enum_type, value):
    return enum_type(int(value)).name


def _id_name(mujoco, model, object_type, index):
    return mujoco.mj_id2name(model, object_type, index) or f"id_{index}"


def summarize_model(mujoco, model) -> dict:
    """Return the effective model structures relevant to this compatibility check."""
    sensors = []
    for index in range(model.nsensor):
        sensors.append({
            "name": _id_name(mujoco, model, mujoco.mjtObj.mjOBJ_SENSOR, index),
            "type": _enum_name(mujoco, mujoco.mjtSensor, model.sensor_type[index]),
            "dim": int(model.sensor_dim[index]),
        })
    actuators = []
    for index in range(model.nu):
        actuators.append({
            "name": _id_name(mujoco, model, mujoco.mjtObj.mjOBJ_ACTUATOR, index),
            "transmission": _enum_name(mujoco, mujoco.mjtTrn, model.actuator_trntype[index]),
            "dynamics": _enum_name(mujoco, mujoco.mjtDyn, model.actuator_dyntype[index]),
            "ctrlrange": [float(value) for value in model.actuator_ctrlrange[index]],
        })
    tendons = [
        _id_name(mujoco, model, mujoco.mjtObj.mjOBJ_TENDON, index)
        for index in range(model.ntendon)
    ]
    return {
        "dimensions": {
            "nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu),
            "nbody": int(model.nbody), "ngeom": int(model.ngeom),
            "ntendon": int(model.ntendon), "nsensor": int(model.nsensor),
            "nsensordata": int(model.nsensordata),
        },
        "timestep_s": float(model.opt.timestep),
        "integrator": _enum_name(mujoco, mujoco.mjtIntegrator, model.opt.integrator),
        "solver": _enum_name(mujoco, mujoco.mjtSolver, model.opt.solver),
        "actuators": actuators,
        "tendons": tendons,
        "sensors": sensors,
    }


def check_xml(xml: str, *, control_nm: float = 0.005,
              cache_dir: Path | None = None, device: str = "cpu") -> dict:
    """Convert the given real arm XML to Warp and execute one actuator step."""
    try:
        import mujoco
        import mujoco_warp as mjw
        import warp as wp
    except ImportError as error:
        raise RuntimeError(
            "Optional dependencies missing. Install the tested extra with "
            "`python -m pip install --extra-index-url https://pypi.nvidia.com -e '.[warp-check]'`."
        ) from error

    model = mujoco.MjModel.from_xml_string(xml)
    summary = summarize_model(mujoco, model)
    if model.nu != 4:
        raise ValueError(f"Expected four tendon actuators, found {model.nu}.")
    if model.ntendon < 4:
        raise ValueError(f"Expected four drive tendons, found {model.ntendon} total tendons.")
    if not model.nsensor or not model.nsensordata:
        raise ValueError("The arm model must include sensor definitions and sensor data.")
    if not np.isfinite(control_nm) or any(
        control_nm < float(low) or control_nm > float(high)
        for low, high in model.actuator_ctrlrange
    ):
        raise ValueError("control_nm must fit every actuator's ctrlrange.")

    if cache_dir is not None:
        cache = Path(cache_dir).expanduser().resolve()
        cache.mkdir(parents=True, exist_ok=True)
        wp.config.kernel_cache_dir = str(cache)
    wp.init()
    if not isinstance(device, str) or (
        device != "cpu" and not (device.startswith("cuda:") and device[5:].isdigit())
    ):
        raise ValueError("device must be 'cpu' or an explicit CUDA device such as 'cuda:0'.")
    if device.startswith("cuda:"):
        available = {str(candidate) for candidate in wp.get_cuda_devices()}
        if device not in available:
            found = ", ".join(sorted(available)) or "none"
            raise RuntimeError(f"Requested Warp device {device!r} is unavailable; detected CUDA devices: {found}.")
    try:
        wp.set_device(device)
    except Exception as error:
        raise RuntimeError(f"Could not select Warp device {device!r}: {error}") from error
    selected_device = str(wp.get_device())
    if selected_device != device:
        raise RuntimeError(f"Requested Warp device {device!r} but selected {selected_device!r}.")

    warp_model = mjw.put_model(model)
    source_integrator_code = int(model.opt.integrator)
    source_integrator = summary["integrator"]
    warp_integrator = mjw.IntegratorType(int(warp_model.opt.integrator)).name
    if int(warp_model.opt.integrator) != source_integrator_code:
        raise RuntimeError(
            f"Integrator changed during conversion: MuJoCo={source_integrator}, Warp={warp_integrator}."
        )

    data = mjw.make_data(model, nworld=1)
    controls = np.full((1, model.nu), control_nm, dtype=np.float32)
    wp.copy(data.ctrl, wp.array(controls, dtype=wp.float32, device=device))
    mjw.step(warp_model, data)
    wp.synchronize_device(device)

    qpos = data.qpos.numpy()
    sensor_values = data.sensordata.numpy()
    tendon_lengths = data.ten_length.numpy()
    actuator_forces = data.actuator_force.numpy()
    finite = all(np.isfinite(values).all() for values in
                 (qpos, sensor_values, tendon_lengths, actuator_forces))
    if not finite:
        raise FloatingPointError("Warp produced non-finite state, sensor, tendon or actuator values.")
    return {
        "status": "passed",
        "xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        "device": selected_device,
        "mujoco_version": mujoco.__version__,
        "mujoco_warp_version": importlib.metadata.version("mujoco-warp"),
        "warp_version": importlib.metadata.version("warp-lang"),
        "integrator_preserved": source_integrator,
        "warp_integrator": warp_integrator,
        "steps": 1,
        "control_nm_per_motor": float(control_nm),
        "checks": {
            "model_converted": True,
            "integrator_preserved": True,
            "step_completed": True,
            "finite_state": True,
            "finite_sensor_data": True,
            "finite_tendon_lengths": True,
            "finite_actuator_forces": True,
        },
        "observed": {
            "time_s": float(data.time.numpy()[0]),
            "sensor_shape": list(sensor_values.shape),
            "tendon_length_shape": list(tendon_lengths.shape),
            "actuator_force_shape": list(actuator_forces.shape),
        },
        "model": summary,
        "scope": "CPU conversion/one-step compatibility smoke; no speed or policy claim.",
    }


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, help="Use this standalone arm XML instead of generating arm_reference.")
    parser.add_argument("--parameters", type=Path, default=DEFAULT_PARAMETERS,
                        help="Segment-parameter JSON for generated XML (ignored with --xml).")
    parser.add_argument("--elements", type=int, default=3, help="Elements per module for generated XML.")
    parser.add_argument("--step-us", type=float, default=100.0, help="Physics timestep in microseconds.")
    parser.add_argument("--max-control-torque", type=float,
                        help="Override the motor control ceiling in N m (default: file value or 0.010).")
    parser.add_argument("--imu-boundary", type=int, help="Add a second IMU after this module.")
    parser.add_argument("--control-nm", type=float, default=0.005,
                        help="Applied test command per motor in N m (default 5 mN m).")
    parser.add_argument("--device", default="cpu",
                        help="Warp execution device: cpu (default) or explicit cuda:N, e.g. cuda:0.")
    parser.add_argument("--cache-dir", type=Path,
                        default=Path(tempfile.gettempdir()) / "mujoco-warp-kernels",
                        help="Warp CPU kernel cache directory (default under the OS temp directory).")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path as well as stdout.")
    args = parser.parse_args(argv)
    if args.xml and args.imu_boundary is not None:
        parser.error("--imu-boundary only applies to generated XML; pass an instrumented XML with --xml.")
    try:
        if args.xml:
            xml = args.xml.read_text()
            source = str(args.xml.resolve())
        else:
            xml = build_arm_xml(parameters=args.parameters, elements=args.elements,
                                step_us=args.step_us,
                                max_control_torque_nm=args.max_control_torque,
                                imu_boundary=args.imu_boundary)
            configured = json.loads(args.parameters.read_text())
            control_limit = args.max_control_torque
            if control_limit is None:
                control_limit = configured.get("max_control_torque_nm", 0.010)
            source = {
                "kind": "generated",
                "parameters_file": str(args.parameters.resolve()),
                "elements_per_module": args.elements,
                "timestep_us": args.step_us,
                "max_control_torque_nm": float(control_limit),
            }
        report = check_xml(xml, control_nm=args.control_nm, cache_dir=args.cache_dir,
                           device=args.device)
        report["source"] = source
        encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded)
        print(encoded, end="")
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    cli()
