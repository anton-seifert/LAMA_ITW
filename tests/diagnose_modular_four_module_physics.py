"""Measure 100 ms CPU/Warp physics parity on the four-module goal bank.

This diagnostic is intentionally fixed to the current four-module profile. It
steps both backends once per 100 us physics interval and reports state,
sensor, clock, contact-set, and 10 ms policy-boundary deltas.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import torch

from robots.conti import modular_profile
from robots.conti.modular_torch_config import load_config, resolve_profile_path
from robots.conti.modular_torch_env import MeasuredPose
from robots.conti.warp_backend_contract import create_modular_backends


def _max_abs(left, right) -> float:
    return float(np.max(np.abs(np.asarray(left) - np.asarray(right)), initial=0.0))


def _cpu_contacts(data) -> tuple[tuple[int, int], ...]:
    return tuple(sorted((min(int(item.geom1), int(item.geom2)),
                         max(int(item.geom1), int(item.geom2)))
                        for item in data.contact))


def _warp_contacts(backend) -> tuple[tuple[int, int], ...]:
    count = int(np.asarray(backend.data.nacon.numpy()).reshape(-1)[0])
    geometry = np.asarray(backend.data.contact.geom.numpy())
    world_ids = np.asarray(backend.data.contact.worldid.numpy())
    rows = geometry[:count][world_ids[:count] == 0]
    return tuple(sorted((min(int(row[0]), int(row[1])),
                         max(int(row[0]), int(row[1]))) for row in rows))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Warp physics device; policy inference is not used.")
    parser.add_argument("--start-index", type=int, default=21)
    parser.add_argument("--physics-steps", type=int, default=1000,
                        help="Defaults to 100 ms at the four-module 100 us timestep.")
    args = parser.parse_args(argv)
    if args.physics_steps < 1:
        parser.error("--physics-steps must be positive")

    config = load_config()
    profile_path = resolve_profile_path(config)
    probe_model, _probe_data, probe_profile = modular_profile.make_model(profile_path)
    if probe_profile.module_count != 4:
        raise ValueError(f"This diagnostic requires four modules, found {probe_profile.module_count}.")
    physics_timestep_s = float(probe_model.opt.timestep)
    cpu_backend, warp_backend = create_modular_backends(
        profile_path,
        worlds=1,
        warp_device=(f"cuda:{torch.cuda.current_device()}" if args.device == "cuda" else "cpu"),
        cuda_graph=False,
        policy_period_s=physics_timestep_s,
    )
    profile = cpu_backend.profile
    model = cpu_backend.model
    with np.load(args.bank, allow_pickle=False) as archive:
        train_count = int(archive["train_qpos"].shape[0])
        if not 0 <= args.start_index < train_count:
            parser.error("--start-index is outside the measured training-start bank")
        start = MeasuredPose(
            archive["train_qpos"][args.start_index].copy(),
            archive["train_qvel"][args.start_index].copy(),
            archive["train_ctrl"][args.start_index].copy(),
            archive["train_tcp_m"][args.start_index].copy(),
            tuple(archive["train_cell"][args.start_index].tolist()),
        )
    torque = np.asarray(start.ctrl, dtype=np.float32)
    if torque.shape != (model.nu,) or not np.isfinite(torque).all():
        raise ValueError("The selected measured start has invalid motor controls.")

    cpu_data = cpu_backend.data[0]
    mujoco.mj_resetData(model, cpu_data)
    cpu_data.qpos[:] = start.qpos
    cpu_data.qvel[:] = start.qvel
    cpu_data.ctrl[:] = torque
    cpu_data.time = 0.0
    cpu_data.qacc_warmstart[:] = 0.0
    cpu_data.qfrc_applied[:] = 0.0
    modular_profile.apply_profile_forces(model, cpu_data, profile)
    mujoco.mj_forward(model, cpu_data)

    device = torch.device(warp_backend.device)
    mask = torch.ones(1, dtype=torch.bool, device=device)
    qpos = torch.as_tensor(start.qpos[None, :], dtype=torch.float32, device=device)
    qvel = torch.as_tensor(start.qvel[None, :], dtype=torch.float32, device=device)
    ctrl = torch.as_tensor(torque[None, :], dtype=torch.float32, device=device)
    target = torch.zeros((1, 3), dtype=torch.float32, device=device)
    warp_backend.set_world_states(mask, qpos, qvel, ctrl, target)
    warp_ctrl = ctrl.contiguous()
    tcp_id = model.site("tcp").id
    control_substeps = int(round(float(config["control_timestep_s"]) / model.opt.timestep))
    metrics = {name: 0.0 for name in (
        "time_s", "qpos", "qvel", "qacc", "qfrc_applied", "sensordata", "tcp_m",
        "tcp_speed_m_s")}
    boundary_metrics = {name: 0.0 for name in metrics}
    contact_set_mismatches = 0
    constraint_count_mismatches = 0
    max_cpu_contacts = 0
    max_warp_contacts = 0
    max_cpu_constraints = 0
    max_warp_constraints = 0
    cpu_contact_changes = 0
    warp_contact_changes = 0
    previous_cpu_sensors = cpu_data.sensordata.copy()
    previous_warp_sensors = np.asarray(warp_backend.data.sensordata.numpy()[0]).copy()
    previous_cpu_tcp = cpu_data.site_xpos[tcp_id].copy()
    previous_warp_tcp = (warp_backend.torch_state_views()["site_xpos"][0, tcp_id]
                         .detach().cpu().numpy().copy())
    cpu_sensor_change_steps = 0
    warp_sensor_change_steps = 0
    max_cpu_tcp_speed = 0.0
    max_warp_tcp_speed = 0.0
    start_tcp = cpu_data.site_xpos[tcp_id].copy()
    max_tcp_drift = 0.0
    max_policy_boundary_tcp_drift = 0.0
    previous_cpu_contacts = _cpu_contacts(cpu_data)
    previous_warp_contacts = _warp_contacts(warp_backend)

    for step in range(1, args.physics_steps + 1):
        cpu_backend.step_policy(torque[None, :])
        warp_backend.step_policy_torch(warp_ctrl)
        views = warp_backend.torch_state_views()
        warp_time = np.asarray(warp_backend.data.time.numpy()[0]).copy()
        cpu_time = np.asarray(cpu_data.time).copy()
        warp_qpos = views["qpos"][0].detach().cpu().numpy()
        warp_qvel = views["qvel"][0].detach().cpu().numpy()
        warp_qacc = np.asarray(warp_backend.data.qacc.numpy()[0]).copy()
        warp_qfrc = views["qfrc_applied"][0].detach().cpu().numpy()
        warp_sensors = views["sensordata"][0].detach().cpu().numpy()
        warp_tcp = views["site_xpos"][0, tcp_id].detach().cpu().numpy()
        cpu_tcp_speed = float(np.linalg.norm(cpu_data.site_xpos[tcp_id] - previous_cpu_tcp)
                              / model.opt.timestep)
        warp_tcp_speed = float(np.linalg.norm(warp_tcp - previous_warp_tcp)
                               / model.opt.timestep)
        sample = {
            "time_s": _max_abs(cpu_time, warp_time),
            "qpos": _max_abs(cpu_data.qpos, warp_qpos),
            "qvel": _max_abs(cpu_data.qvel, warp_qvel),
            "qacc": _max_abs(cpu_data.qacc, warp_qacc),
            "qfrc_applied": _max_abs(cpu_data.qfrc_applied, warp_qfrc),
            "sensordata": _max_abs(cpu_data.sensordata, warp_sensors),
            "tcp_m": _max_abs(cpu_data.site_xpos[tcp_id], warp_tcp),
            "tcp_speed_m_s": abs(cpu_tcp_speed - warp_tcp_speed),
        }
        for name, value in sample.items():
            metrics[name] = max(metrics[name], value)

        cpu_contacts = _cpu_contacts(cpu_data)
        warp_contacts = _warp_contacts(warp_backend)
        contact_set_mismatches += int(cpu_contacts != warp_contacts)
        max_cpu_contacts = max(max_cpu_contacts, len(cpu_contacts))
        max_warp_contacts = max(max_warp_contacts, len(warp_contacts))
        cpu_contact_changes += int(cpu_contacts != previous_cpu_contacts)
        warp_contact_changes += int(warp_contacts != previous_warp_contacts)
        previous_cpu_contacts = cpu_contacts
        previous_warp_contacts = warp_contacts

        cpu_nefc = int(cpu_data.nefc)
        warp_nefc = int(np.asarray(warp_backend.data.nefc.numpy()).reshape(-1)[0])
        constraint_count_mismatches += int(cpu_nefc != warp_nefc)
        max_cpu_constraints = max(max_cpu_constraints, cpu_nefc)
        max_warp_constraints = max(max_warp_constraints, warp_nefc)
        cpu_sensor_change_steps += int(not np.array_equal(cpu_data.sensordata, previous_cpu_sensors))
        warp_sensor_change_steps += int(not np.array_equal(warp_sensors, previous_warp_sensors))
        previous_cpu_sensors = cpu_data.sensordata.copy()
        previous_warp_sensors = warp_sensors.copy()
        previous_cpu_tcp = cpu_data.site_xpos[tcp_id].copy()
        previous_warp_tcp = warp_tcp.copy()
        max_cpu_tcp_speed = max(max_cpu_tcp_speed, cpu_tcp_speed)
        max_warp_tcp_speed = max(max_warp_tcp_speed, warp_tcp_speed)
        max_tcp_drift = max(max_tcp_drift, float(np.linalg.norm(cpu_data.site_xpos[tcp_id] - start_tcp)))

        if step % control_substeps == 0:
            for name, value in sample.items():
                boundary_metrics[name] = max(boundary_metrics[name], value)
            max_policy_boundary_tcp_drift = max(
                max_policy_boundary_tcp_drift,
                float(np.linalg.norm(cpu_data.site_xpos[tcp_id] - start_tcp)),
            )

    effective_steps = int(args.physics_steps)
    result = {
        "scope": "four_module_profile_only",
        "profile_id": profile.profile_id,
        "module_count": profile.module_count,
        "xml_sha256": cpu_backend.identity.xml_sha256,
        "profile_sha256": hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        "source_bank": str(args.bank.resolve()),
        "start_index": int(args.start_index),
        "start_cell": list(start.cell),
        "held_torque_nm": torque.tolist(),
        "physics_timestep_s": float(model.opt.timestep),
        "policy_period_s": float(config["control_timestep_s"]),
        "substeps_per_policy_action": control_substeps,
        "physics_steps": effective_steps,
        "duration_s": float(effective_steps * model.opt.timestep),
        "sensor_refresh_samples_per_backend": effective_steps,
        "cpu_sensor_changed_steps": cpu_sensor_change_steps,
        "warp_sensor_changed_steps": warp_sensor_change_steps,
        "active_contact_set": {
            "cpu_max_contacts": max_cpu_contacts,
            "warp_max_contacts": max_warp_contacts,
            "cpu_contact_set_changes": cpu_contact_changes,
            "warp_contact_set_changes": warp_contact_changes,
            "contact_set_mismatch_steps": contact_set_mismatches,
            "cpu_max_constraint_rows": max_cpu_constraints,
            "warp_max_constraint_rows": max_warp_constraints,
            "constraint_count_mismatch_steps": constraint_count_mismatches,
        },
        "max_abs_delta_every_physics_step": metrics,
        "max_abs_delta_at_10ms_policy_boundaries": boundary_metrics,
        "max_tcp_drift_from_measured_start_m": max_tcp_drift,
        "max_tcp_drift_at_10ms_boundaries_m": max_policy_boundary_tcp_drift,
        "max_tcp_speed_m_s": {
            "cpu": max_cpu_tcp_speed,
            "warp": max_warp_tcp_speed,
        },
        "backend_counters": {
            "cpu_physics_steps": int(cpu_backend.step_count),
            "warp_physics_steps": int(warp_backend.step_count),
            "warp_force_refreshes": int(warp_backend.snapshot_force_refresh_count),
        },
        "versions": {
            "mujoco": mujoco.__version__,
            "mujoco_warp": importlib.metadata.version("mujoco-warp"),
            "warp": importlib.metadata.version("warp-lang"),
            "torch": torch.__version__,
        },
        "limitations": [
            "One previously measured settled start and its held motor torque were replayed.",
            "The probe does not exercise floor contact, policy decisions, or a randomized sensor model.",
            "No five-module reference, arm_reference profile, validation selection, or 500-case suite is read.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
