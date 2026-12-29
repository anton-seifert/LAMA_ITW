from __future__ import annotations

import hashlib
import importlib.metadata
import json
import tempfile
from pathlib import Path

import numpy as np
import mujoco
import mujoco_warp as mjw
import warp as wp

from robots.conti.model_generator import RobotParameters, generate_xml

OUT = Path(tempfile.gettempdir()) / 'issue27_axial_guard_probe.json'
wp.config.kernel_cache_dir = str(Path(tempfile.gettempdir()) / 'issue27-warp-kernels')
wp.init()
wp.set_device('cpu')
STEPS = 3000
DT = 100e-6
LIMITS = {
    'qpos': 1e-5,
    'qvel': 1e-3,
    'tcp_site_xpos_m': 1e-5,
    'sensordata': 1e-3,
    'ten_length_m': 1e-5,
    'actuator_force': 1e-4,
}


def make_reference_xml() -> str:
    p = RobotParameters()
    p.lengths_m = [0.1] * 4
    p.masses_kg = [0.028] * 4
    p.elements_per_segment = [3] * 4
    p.bending_stiffness_nm_per_rad = [0.2143] * 4
    p.axial_stiffness_n_per_m = [490.5] * 4
    p.bending_damping_nm_s_per_rad = [0.01] * 4
    p.axial_damping_n_s_per_m = [5.0] * 4
    p.max_compression_m = [0.02] * 4
    p.routing_radii_m = [0.025] * 5
    p.timestep_s = DT
    p.axial_stop_margin_m = 0.0006
    return generate_xml(p, operating_limit_nm=0.010)


def axial_ids(model):
    out = set()
    names = {}
    for jid in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ''
        if name.endswith('_compression'):
            out.add(jid)
            names[jid] = name
    if len(out) != 12:
        raise RuntimeError(f'expected 12 axial slides, got {len(out)}')
    return out, names



def _axial_limit_rows(mujoco, model, data, axial_joint_ids):
    limit_type = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    rows = []
    for row in range(int(data.nefc)):
        joint_id = int(data.efc_id[row])
        if int(data.efc_type[row]) != limit_type or joint_id not in axial_joint_ids:
            continue
        qpos_index = int(model.jnt_qposadr[joint_id])
        rows.append({
            'joint_id': joint_id,
            'joint_name': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id),
            'qpos_m': float(data.qpos[qpos_index]),
            'efc_pos': float(data.efc_pos[row]),
        })
    return rows


def _warp_axial_limit_rows(mujoco, model, data, world, axial_joint_ids):
    limit_type = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    active_count = int(data.nefc.numpy()[world])
    constraint_type = data.efc.type.numpy()[world, :active_count]
    constraint_id = data.efc.id.numpy()[world, :active_count]
    constraint_pos = data.efc.pos.numpy()[world, :active_count]
    qpos = data.qpos.numpy().reshape(-1, int(model.nq))[world]
    rows = []
    for row in range(active_count):
        joint_id = int(constraint_id[row])
        if int(constraint_type[row]) != limit_type or joint_id not in axial_joint_ids:
            continue
        qpos_index = int(model.jnt_qposadr[joint_id])
        rows.append({
            'joint_id': joint_id,
            'joint_name': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id),
            'qpos_m': float(qpos[qpos_index]),
            'efc_pos': float(constraint_pos[row]),
        })
    return rows


def side_of_row(model, row):
    jid = int(row['joint_id'])
    q = float(row['qpos_m'])
    lo, hi = map(float, model.jnt_range[jid])
    return 'extension' if abs(hi - q) <= abs(q - lo) else 'compression'


def active_rows_mujoco(model, data, ids):
    rows = _axial_limit_rows(mujoco, model, data, ids)
    return [{'joint_name': r['joint_name'], 'side': side_of_row(model, r),
             'qpos_m': r['qpos_m'], 'efc_pos': r['efc_pos']} for r in rows]


def active_rows_warp(model, data, ids):
    rows = _warp_axial_limit_rows(mujoco, model, data, 0, ids)
    return [{'joint_name': r['joint_name'], 'side': side_of_row(model, r),
             'qpos_m': r['qpos_m'], 'efc_pos': r['efc_pos']} for r in rows]


def sensor_channel_names(model):
    axes = ('x', 'y', 'z')
    channels = []
    for sensor_id in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_id) or f'sensor_{sensor_id}'
        start = int(model.sensor_adr[sensor_id])
        dim = int(model.sensor_dim[sensor_id])
        for offset in range(dim):
            axis = axes[offset] if dim == 3 and offset < len(axes) else str(offset)
            channels.append((start + offset, f'{name}.{axis}'))
    return [name for _, name in sorted(channels)]


def capture_mj(model, data):
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'tcp')
    return {
        'qpos': np.asarray(data.qpos).copy(),
        'qvel': np.asarray(data.qvel).copy(),
        'qacc': np.asarray(data.qacc).copy(),
        'tcp_site_xpos_m': np.asarray(data.site_xpos[tcp_id]).copy(),
        'sensordata': np.asarray(data.sensordata).copy(),
        'ten_length_m': np.asarray(data.ten_length).copy(),
        'actuator_force': np.asarray(data.actuator_force).copy(),
    }


def capture_warp(model, data):
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'tcp')
    return {
        'qpos': data.qpos.numpy().reshape(-1).copy(),
        'qvel': data.qvel.numpy().reshape(-1).copy(),
        'qacc': data.qacc.numpy().reshape(-1).copy(),
        'tcp_site_xpos_m': data.site_xpos.numpy()[0, tcp_id, :].copy(),
        'sensordata': data.sensordata.numpy().reshape(-1).copy(),
        'ten_length_m': data.ten_length.numpy().reshape(-1).copy(),
        'actuator_force': data.actuator_force.numpy().reshape(-1).copy(),
    }


def compare(model, case_name):
    ids, names = axial_ids(model)
    lo = model.jnt_range[list(ids), 0]
    hi = model.jnt_range[list(ids), 1]
    warp_model = mjw.put_model(model)
    mj_data = mujoco.MjData(model)
    wp_data = mjw.make_data(model, nworld=1)
    mujoco.mj_forward(model, mj_data)
    mjw.forward(warp_model, wp_data)
    wp.synchronize_device('cpu')
    controls = np.zeros(model.nu, dtype=np.float32)
    wp_controls = np.zeros((1, model.nu), dtype=np.float32)
    mj_states = {name: [] for name in ('qpos', 'qvel', 'qacc', 'tcp_site_xpos_m', 'sensordata', 'ten_length_m', 'actuator_force')}
    wp_states = {name: [] for name in mj_states}
    active = {'mujoco': [], 'warp': []}
    first_active_mismatch = None
    max_axial_constraint_rows = {'mujoco': 0, 'warp': 0}

    sample_steps = [0]

    def record(step):
        nonlocal first_active_mismatch
        mj_row = active_rows_mujoco(model, mj_data, ids)
        wp_row = active_rows_warp(model, wp_data, ids)
        max_axial_constraint_rows['mujoco'] = max(max_axial_constraint_rows['mujoco'], len(mj_row))
        max_axial_constraint_rows['warp'] = max(max_axial_constraint_rows['warp'], len(wp_row))
        if step == 0:
            active['mujoco'] = mj_row
            active['warp'] = wp_row
        if first_active_mismatch is None and sorted(r['joint_name'] for r in mj_row) != sorted(r['joint_name'] for r in wp_row):
            first_active_mismatch = {
                'step': step, 'time_s': step * DT,
                'mujoco': mj_row, 'warp': wp_row,
            }
        sm = capture_mj(model, mj_data)
        sw = capture_warp(model, wp_data)
        for name in mj_states:
            mj_states[name].append(sm[name])
            wp_states[name].append(sw[name])

    record(0)
    for step in range(1, STEPS + 1):
        mj_data.ctrl[:] = controls
        wp_data.ctrl.assign(wp_controls)
        mujoco.mj_step(model, mj_data)
        mjw.step(warp_model, wp_data)
        if step % 10 == 0 or step == STEPS:
            mujoco.mj_forward(model, mj_data)
            mjw.forward(warp_model, wp_data)
            wp.synchronize_device('cpu')
            sample_steps.append(step)
            record(step)

    metrics = {}
    sensor_names = sensor_channel_names(model)
    for name in mj_states:
        m = np.stack(mj_states[name])
        w = np.stack(wp_states[name])
        diff = np.abs(m - w)
        max_value = float(np.max(diff)) if np.isfinite(diff).all() else None
        max_feature_index = int(np.argmax(diff) % diff.shape[-1])
        result = {'max_abs': max_value, 'max_feature_index': max_feature_index}
        if name == 'sensordata':
            result['max_feature_name'] = sensor_names[max_feature_index]
        if name in LIMITS:
            limit = LIMITS[name]
            sample_max = np.max(diff.reshape(len(sample_steps), -1), axis=1)
            idx = np.flatnonzero(sample_max > limit)
            result.update({'tolerance': limit, 'within_tolerance': max_value is not None and max_value <= limit,
                           'first_breach_step': int(sample_steps[int(idx[0])]) if idx.size else None,
                           'first_breach_time_s': float(sample_steps[int(idx[0])] * DT) if idx.size else None,
                           'max_step': int(sample_steps[int(np.argmax(sample_max))]),
                           'max_step_time_s': float(sample_steps[int(np.argmax(sample_max))] * DT)})
        metrics[name] = result

    axial_qpos_i = [int(model.jnt_qposadr[jid]) for jid in sorted(ids)]
    mj_q = np.stack(mj_states['qpos'])[:, axial_qpos_i]
    wp_q = np.stack(wp_states['qpos'])[:, axial_qpos_i]
    qmin = float(min(np.min(mj_q), np.min(wp_q)))
    qmax = float(max(np.max(mj_q), np.max(wp_q)))
    lower_reached = qmin <= float(np.min(lo)) + 1e-8
    upper_reached = qmax >= float(np.max(hi)) - 1e-8
    return {
        'case': case_name,
        'axial_joint_count': len(ids),
        'initial_axial_active_rows': active,
        'first_active_set_mismatch': first_active_mismatch,
        'max_active_axial_rows': max_axial_constraint_rows,
        'metrics': metrics,
        'axial_qpos_over_both_backends_m': {'min': qmin, 'max': qmax},
        'original_or_effective_range_min_max_m': {'min_lower': float(np.min(lo)), 'max_upper': float(np.max(hi))},
        'compression_stop_reached': bool(lower_reached),
        'extension_stop_reached': bool(upper_reached),
    }


def main():
    xml = make_reference_xml()
    base_model = mujoco.MjModel.from_xml_string(xml)
    ids, _ = axial_ids(base_model)
    cases = []
    cases.append(compare(base_model, 'baseline'))

    unlimited_model = mujoco.MjModel.from_xml_string(xml)
    unlimited_ids, _ = axial_ids(unlimited_model)
    for jid in unlimited_ids:
        unlimited_model.jnt_limited[jid] = 0
    cases.append(compare(unlimited_model, 'all_axial_limits_disabled'))

    no_extension_model = mujoco.MjModel.from_xml_string(xml)
    extension_ids, _ = axial_ids(no_extension_model)
    for jid in extension_ids:
        # qpos=0 is the extension stop. Move only that stop well outside the run.
        no_extension_model.jnt_range[jid, 1] = 0.1
    cases.append(compare(no_extension_model, 'extension_stop_disabled_only'))

    report = {
        'status': 'complete',
        'versions': {
            'mujoco': mujoco.__version__,
            'mujoco_warp': importlib.metadata.version('mujoco-warp'),
            'warp_lang': importlib.metadata.version('warp-lang'),
        },
        'device': 'cpu',
        'model': {
            'physical_modules': 4,
            'elements_per_module': 3,
            'axial_slides': 12,
            'bending_stiffness_nm_per_rad_per_module': 0.2143,
            'other_parameters': 'RobotParameters defaults for four modules, 100 us timestep; motor control fixed at zero',
            'dt_s': DT,
            'duration_s': STEPS * DT,
            'steps': STEPS,
            'comparison_sample_every_steps': 10,
            'sampling': 'initial state plus every 10 physics steps (1 ms) and final state',
            'xml_sha256': hashlib.sha256(xml.encode()).hexdigest(),
            'baseline_initial_qpos_axial_m': float(base_model.qpos0[int(base_model.jnt_qposadr[next(iter(ids))])]),
        },
        'cases': cases,
    }
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2, allow_nan=False))

if __name__ == '__main__':
    main()
