"""Small deterministic MuJoCo vs MuJoCo-Warp performance/correctness probe.

This is an opt-in measurement, not a training backend or a policy benchmark.
It uses the same fixed motor command and initial state for MuJoCo CPU, Warp
CPU single-world, and Warp on the requested device at several world counts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np

from robots.conti.warp_check import DEFAULT_PARAMETERS, build_arm_xml, summarize_model


# Predeclared max absolute differences against MuJoCo CPU at the end of the
# same constant-load rollout. Mixed generalized coordinates are reported as
# vectors; these are numerical compatibility gates, not engineering accuracy.
TOLERANCES = {
    "qpos": 1e-5,
    "qvel": 1e-3,
    "tcp_site_xpos": 1e-5,
    "sensordata": 1e-3,
    "ten_length": 1e-5,
    "actuator_force": 1e-4,
}


def _validate_positive(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _parse_batch_sizes(value: str) -> list[int]:
    try:
        sizes = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("batch sizes must be comma-separated positive integers") from error
    if not sizes or any(size < 1 for size in sizes) or len(set(sizes)) != len(sizes):
        raise argparse.ArgumentTypeError("batch sizes must be unique positive integers")
    return sizes


def _select_device(wp, device: str) -> str:
    if device != "cpu" and not (device.startswith("cuda:") and device[5:].isdigit()):
        raise ValueError("device must be 'cpu' or an explicit CUDA device such as 'cuda:0'.")
    wp.init()
    if device.startswith("cuda:"):
        available = {str(candidate) for candidate in wp.get_cuda_devices()}
        if device not in available:
            found = ", ".join(sorted(available)) or "none"
            raise RuntimeError(f"Requested Warp device {device!r} is unavailable; detected CUDA devices: {found}.")
    try:
        wp.set_device(device)
    except Exception as error:
        raise RuntimeError(f"Could not select Warp device {device!r}: {error}") from error
    selected = str(wp.get_device())
    if selected != device:
        raise RuntimeError(f"Requested Warp device {device!r} but selected {selected!r}.")
    return selected


def _mujoco_state(mujoco, model, data, tcp_site_id: int) -> dict[str, np.ndarray]:
    # Refresh derived positions after the same final state on each backend.
    mujoco.mj_forward(model, data)
    return {
        "qpos": np.asarray(data.qpos).copy(),
        "qvel": np.asarray(data.qvel).copy(),
        "tcp_site_xpos": np.asarray(data.site_xpos[tcp_site_id]).copy(),
        "sensordata": np.asarray(data.sensordata).copy(),
        "ten_length": np.asarray(data.ten_length).copy(),
        "actuator_force": np.asarray(data.actuator_force).copy(),
    }


def _warp_state(data, worlds: int) -> dict[str, np.ndarray]:
    return {
        name: getattr(data, name).numpy().reshape(worlds, -1).copy()
        for name in TOLERANCES if name != "tcp_site_xpos"
    }


def _mujoco_run(mujoco, model, control: np.ndarray, warmup_steps: int,
                steps: int, repeats: int, tcp_site_id: int) -> tuple[dict, dict[str, np.ndarray]]:
    elapsed_ms = []
    final = None
    for _ in range(repeats):
        data = mujoco.MjData(model)
        data.ctrl[:] = control
        for _ in range(warmup_steps):
            mujoco.mj_step(model, data)
        start = time.perf_counter()
        for _ in range(steps):
            mujoco.mj_step(model, data)
        elapsed_ms.append((time.perf_counter() - start) * 1000.0)
        final = _mujoco_state(mujoco, model, data, tcp_site_id)
    median_ms = statistics.median(elapsed_ms)
    return {
        "device": "mujoco-cpu",
        "worlds": 1,
        "steps": steps,
        "repeat_ms": elapsed_ms,
        "median_ms": median_ms,
        "world_steps_per_second": steps / (median_ms / 1000.0),
    }, final


def _warp_run(mjw, wp, warp_model, model, device: str, worlds: int,
              control: np.ndarray, warmup_steps: int, steps: int,
              repeats: int, tcp_site_id: int) -> tuple[dict, dict[str, np.ndarray]]:
    elapsed_ms = []
    final = None
    controls = np.broadcast_to(control, (worlds, model.nu)).astype(np.float32, copy=True)
    for _ in range(repeats):
        data = mjw.make_data(model, nworld=worlds)
        wp.copy(data.ctrl, wp.array(controls, dtype=wp.float32, device=device))
        for _ in range(warmup_steps):
            mjw.step(warp_model, data)
        wp.synchronize_device(device)
        start = time.perf_counter()
        for _ in range(steps):
            mjw.step(warp_model, data)
        wp.synchronize_device(device)
        elapsed_ms.append((time.perf_counter() - start) * 1000.0)
        # Refresh every derived output, including sensors and tendon lengths,
        # after the final state exactly as in the MuJoCo CPU reference.
        mjw.forward(warp_model, data)
        wp.synchronize_device(device)
        final = _warp_state(data, worlds)
        final["tcp_site_xpos"] = data.site_xpos.numpy()[:, tcp_site_id, :].copy()
    median_ms = statistics.median(elapsed_ms)
    return {
        "device": device,
        "worlds": worlds,
        "steps": steps,
        "repeat_ms": elapsed_ms,
        "median_ms": median_ms,
        "world_steps_per_second": worlds * steps / (median_ms / 1000.0),
        "mean_ms_per_simulated_world_step": median_ms / (worlds * steps),
    }, final


def run_benchmark(*, device: str = "cuda:0", batch_sizes: list[int] | None = None,
                  steps: int = 128, warmup_steps: int = 16, repeats: int = 3,
                  parameters: Path = DEFAULT_PARAMETERS, elements: int = 3,
                  step_us: float = 100.0, max_control_torque_nm: float | None = None,
                  cache_dir: Path | None = None) -> dict:
    """Run fixed-load CPU reference and Warp single/batch cases."""
    _validate_positive("steps", steps)
    _validate_positive("repeats", repeats)
    if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer.")
    batch_sizes = [1, 8, 32] if batch_sizes is None else list(batch_sizes)
    if not batch_sizes or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in batch_sizes):
        raise ValueError("batch_sizes must contain positive integers.")
    if cache_dir is not None:
        cache = Path(cache_dir).expanduser().resolve()
        cache.mkdir(parents=True, exist_ok=True)
    else:
        cache = Path(tempfile.gettempdir()) / "mujoco-warp-kernels"

    try:
        import mujoco
        import mujoco_warp as mjw
        import warp as wp
    except ImportError as error:
        raise RuntimeError(
            "Optional dependencies missing. Install the tested extra with "
            "`python -m pip install --extra-index-url https://pypi.nvidia.com -e '.[warp-check]'`."
        ) from error

    xml = build_arm_xml(parameters=parameters, elements=elements, step_us=step_us,
                        max_control_torque_nm=max_control_torque_nm)
    model = mujoco.MjModel.from_xml_string(xml)
    summary = summarize_model(mujoco, model)
    wp.config.kernel_cache_dir = str(cache)
    selected_device = _select_device(wp, device)
    # Warp's model conversion is included in neither timing; it is performed
    # once after selecting the requested execution device.
    warp_model = mjw.put_model(model)
    if int(warp_model.opt.integrator) != int(model.opt.integrator):
        raise RuntimeError("Warp changed the model integrator during conversion.")
    tcp_site_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp"))
    if tcp_site_id < 0:
        raise ValueError("Generated arm model has no site named 'tcp'.")

    # Same nonnegative, per-motor commands in each world and each backend.
    # Values are N m and remain below the model's actuator ctrlrange.
    control = np.asarray([0.0025, 0.0050, 0.0075, 0.0100], dtype=np.float64)
    if model.nu != len(control) or np.any(control > model.actuator_ctrlrange[:, 1]):
        raise ValueError("The fixed benchmark load does not fit the generated four-motor model.")

    reference, reference_state = _mujoco_run(
        mujoco, model, control, warmup_steps, steps, repeats, tcp_site_id)
    cases = []
    reports = []
    batch_errors = []
    for worlds in sorted(set([1, *batch_sizes])):
        try:
            measurement, state = _warp_run(
                mjw, wp, warp_model, model, selected_device, worlds,
                control, warmup_steps, steps, repeats, tcp_site_id)
        except Exception as error:
            # Keep completed smaller-batch results and the exact failure even
            # if a large CUDA allocation cannot fit on the device.
            batch_errors.append({
                "worlds": worlds,
                "error_type": type(error).__name__,
                "error": str(error),
            })
            break
        cases.append(measurement)
        differences = {}
        within_tolerance = True
        for name, tolerance in TOLERANCES.items():
            diff = np.abs(state[name] - reference_state[name][None, :])
            finite = bool(np.isfinite(diff).all())
            maximum = float(np.max(diff)) if finite and diff.size else (0.0 if finite else None)
            differences[name] = {"max_abs": maximum, "tolerance": tolerance,
                                 "finite": finite,
                                 "within_tolerance": finite and maximum <= tolerance}
            within_tolerance &= finite and maximum <= tolerance
        reports.append({
            "worlds": worlds,
            "state_comparison_to_mujoco_cpu": differences,
            "within_tolerance": bool(within_tolerance),
        })

    status = (
        "partial" if batch_errors and cases else
        "failed" if batch_errors else
        "passed" if all(item["within_tolerance"] for item in reports) else
        "tolerance_failed"
    )
    return {
        "status": status,
        "versions": {
            "mujoco": mujoco.__version__,
            "mujoco_warp": importlib.metadata.version("mujoco-warp"),
            "warp_lang": importlib.metadata.version("warp-lang"),
        },
        "device": selected_device,
        "source": {
            "parameters_file": str(Path(parameters).expanduser().resolve()),
            "elements_per_module": elements,
            "timestep_us": float(step_us),
            "xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        },
        "model": summary,
        "load": {"motor_control_nm": control.tolist(), "same_for_every_world": True},
        "protocol": {
            "warmup_steps_untimed": warmup_steps,
            "timed_steps_per_repeat": steps,
            "repeats": repeats,
            "synchronization": "wp.synchronize_device after warmup and every timed batch",
            "tcp_check": "site_xpos refreshed with mj_forward and mujoco_warp.forward after each final state",
            "tolerances_max_abs": TOLERANCES,
            "scope": "fixed-load compatibility and throughput only; no training or policy claim",
        },
        "mujoco_cpu_reference": reference,
        "warp_cases": cases,
        "state_checks": reports,
        "batch_errors": batch_errors,
    }


def cli(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0",
                        help="Warp execution device: cpu or explicit cuda:N (default cuda:0).")
    parser.add_argument("--batch-sizes", type=_parse_batch_sizes, default=[1, 8, 32],
                        help="Comma-separated Warp world counts (default 1,8,32).")
    parser.add_argument("--steps", type=int, default=128,
                        help="Timed physics steps per repeat (default 128).")
    parser.add_argument("--warmup-steps", type=int, default=16,
                        help="Untimed steps before each repeat (default 16).")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Number of timed repetitions per backend/batch (default 3).")
    parser.add_argument("--parameters", type=Path, default=DEFAULT_PARAMETERS)
    parser.add_argument("--elements", type=int, default=3)
    parser.add_argument("--step-us", type=float, default=100.0)
    parser.add_argument("--max-control-torque", type=float)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path(tempfile.gettempdir()) / "mujoco-warp-kernels")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = run_benchmark(
            device=args.device, batch_sizes=args.batch_sizes, steps=args.steps,
            warmup_steps=args.warmup_steps, repeats=args.repeats,
            parameters=args.parameters, elements=args.elements, step_us=args.step_us,
            max_control_torque_nm=args.max_control_torque, cache_dir=args.cache_dir)
        encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded)
        print(encoded, end="")
        if report["status"] != "passed":
            raise SystemExit(1)
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    cli()
