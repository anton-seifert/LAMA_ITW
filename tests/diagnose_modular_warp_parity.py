"""Compare MuJoCo and MuJoCo-Warp state/sensor parity from one measured bank row.

Run with the same profile and `results/goal_bank.npz` on CPU or CUDA:
`python tests/diagnose_modular_warp_parity.py --bank ... --device cuda --dual-imu`.
The script advances both implementations one physics substep at a time so the
first IMU divergence and final policy-interval state are reproducible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import torch

from robots.conti import experimental_profile
from robots.conti.modular_torch_config import load_config, resolve_profile_path
from robots.conti.modular_torch_env import load_goal_bank
from robots.conti.warp_backend_contract import create_modular_backends


def _max_abs(left, right) -> float:
    return float(np.max(np.abs(np.asarray(left) - np.asarray(right))))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dual-imu", action="store_true")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--goal-index", type=int, default=0)
    parser.add_argument("--physics-steps", type=int, default=100)
    parser.add_argument("--torque-nm", type=float, nargs=4,
                        default=(0.13, 0.09, 0.12, 0.10))
    parser.add_argument("--output", type=Path,
                        help="Optional path for the structured JSON comparison result.")
    args = parser.parse_args(argv)
    if args.physics_steps < 1:
        parser.error("--physics-steps must be positive")

    config = load_config()
    profile_path = resolve_profile_path(config)
    boundary = int(config["observation"]["imu_boundary"]) if args.dual_imu else None
    bank = load_goal_bank(args.bank)
    starts = bank.starts
    goals = bank.validation
    if not 0 <= args.start_index < len(starts) or not 0 <= args.goal_index < len(goals):
        parser.error("start or goal index is outside the saved measured bank")
    start = starts[args.start_index]
    goal = goals[args.goal_index]
    torque = np.asarray(args.torque_nm, dtype=np.float32)

    cpu_model, cpu_data, cpu_profile = experimental_profile.make_model(
        profile_path, imu_boundary=boundary)
    xml_text = experimental_profile.generate_profile_xml(cpu_profile, imu_boundary=boundary)
    xml_sha256 = hashlib.sha256(xml_text.encode("utf-8")).hexdigest()
    warp_device = f"cuda:{torch.cuda.current_device()}" if args.device == "cuda" else "cpu"
    _cpu_backend, backend = create_modular_backends(
        profile_path, worlds=1, warp_device=warp_device,
        cuda_graph=False, policy_period_s=float(cpu_model.opt.timestep),
        imu_boundary=boundary)
    if backend.identity.xml_sha256 != xml_sha256:
        raise ValueError("CPU and Warp generated XML hashes differ")
    device = torch.device(backend.device)

    cpu_data.qpos[:] = start.qpos
    cpu_data.qvel[:] = start.qvel
    cpu_data.ctrl[:] = torque
    cpu_data.time = 0.0
    cpu_data.qfrc_applied[:] = 0.0
    cpu_data.qacc_warmstart[:] = 0.0
    experimental_profile.apply_profile_forces(cpu_model, cpu_data, cpu_profile)
    mujoco.mj_forward(cpu_model, cpu_data)
    mask = torch.ones(1, dtype=torch.bool, device=device)
    qpos = torch.as_tensor(start.qpos[None, :], dtype=torch.float32, device=device)
    qvel = torch.as_tensor(start.qvel[None, :], dtype=torch.float32, device=device)
    controls = torch.as_tensor(torque[None, :], dtype=torch.float32, device=device)
    targets = torch.as_tensor(goal.tcp_m[None, :], dtype=torch.float32, device=device)
    backend.set_world_states(mask, qpos, qvel, controls, targets)

    def compare(step: int) -> dict:
        views = backend.torch_state_views()
        warp_qpos = views["qpos"][0].detach().cpu().numpy()
        warp_qvel = views["qvel"][0].detach().cpu().numpy()
        warp_qfrc = views["qfrc_applied"][0].detach().cpu().numpy()
        warp_sensors = views["sensordata"][0].detach().cpu().numpy()
        warp_qacc = np.asarray(backend.data.qacc.numpy()[0]).copy()
        warp_site = views["site_xpos"][0, cpu_model.site("tcp").id].detach().cpu().numpy()
        cpu_site = cpu_data.site_xpos[cpu_model.site("tcp").id].copy()
        sensor_error = np.abs(warp_sensors - cpu_data.sensordata)
        first_sensor = int(np.argmax(sensor_error)) if sensor_error.size else -1
        return {
            "physics_step": step,
            "max_abs_qpos": _max_abs(warp_qpos, cpu_data.qpos),
            "max_abs_qvel": _max_abs(warp_qvel, cpu_data.qvel),
            "max_abs_qacc": _max_abs(warp_qacc, cpu_data.qacc),
            "max_abs_qfrc_applied": _max_abs(warp_qfrc, cpu_data.qfrc_applied),
            "max_abs_tcp_xyz_m": _max_abs(warp_site, cpu_site),
            "max_abs_sensordata": float(sensor_error.max(initial=0.0)),
            "first_max_sensor_index": first_sensor,
            "cpu_sensor": cpu_data.sensordata.tolist(),
            "warp_sensor": warp_sensors.tolist(),
            "cpu_qacc": cpu_data.qacc.tolist(),
            "warp_qacc": warp_qacc.tolist(),
            "cpu_contact_count": int(cpu_data.ncon),
            "warp_contact_count": int(backend.data.nacon.numpy()[0]),
            "warp_contact_worldids": backend.data.contact.worldid.numpy().tolist(),
        }

    initial = compare(0)
    first_divergence = initial if initial["max_abs_sensordata"] > 1e-3 else None
    last = initial
    for step in range(1, args.physics_steps + 1):
        experimental_profile.step(cpu_model, cpu_data, cpu_profile,
                                  nstep=1, control=torque)
        experimental_profile.apply_profile_forces(cpu_model, cpu_data, cpu_profile)
        mujoco.mj_forward(cpu_model, cpu_data)
        backend.step_policy_torch(controls)
        last = compare(step)
        if first_divergence is None and last["max_abs_sensordata"] > 1e-3:
            first_divergence = last

    output = {
        "profile_id": cpu_profile.profile_id,
        "xml_sha256": xml_sha256,
        "device": str(backend.device),
        "dual_imu": bool(args.dual_imu),
        "start_index": int(args.start_index),
        "start_cell": list(start.cell),
        "goal_index": int(args.goal_index),
        "goal_cell": list(goal.cell),
        "control_torque_nm": torque.tolist(),
        "physics_steps": int(args.physics_steps),
        "initial": initial,
        "first_sensor_divergence": first_divergence,
        "last": last,
    }
    encoded = json.dumps(output, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
