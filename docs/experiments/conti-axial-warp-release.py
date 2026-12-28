from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'conti-axial-warp.py'
spec = importlib.util.spec_from_file_location('conti_axial_warp', SOURCE)
if spec is None or spec.loader is None:
    raise RuntimeError(f'Cannot load shared probe helpers from {SOURCE}')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

mujoco = probe.mujoco
mjw = probe.mjw
wp = probe.wp
np = probe.np

OUT = Path(tempfile.gettempdir()) / 'issue27_axial_release_probe.json'
DT = probe.DT
LOAD_STEPS = 1000
RELEASE_STEPS = 3000
TOTAL_STEPS = LOAD_STEPS + RELEASE_STEPS
MOTOR_TORQUE_NM = 0.010  # gear=-100 => 1 N cable tension per motor
FAR_EXTENSION_LIMIT_M = 0.1


def _build_model(xml: str, *, far_extension_limit: bool):
    model = mujoco.MjModel.from_xml_string(xml)
    axial_ids, axial_names = probe.axial_ids(model)
    if far_extension_limit:
        for joint_id in axial_ids:
            # Keep the compression stop; move only the qpos=0 extension stop.
            model.jnt_range[joint_id, 1] = FAR_EXTENSION_LIMIT_M
    return model, axial_ids, axial_names


def _capture(model, mj_data, wp_data, axial_ids, step):
    mj_rows = probe.active_rows_mujoco(model, mj_data, axial_ids)
    wp_rows = probe.active_rows_warp(model, wp_data, axial_ids)
    mj_state = probe.capture_mj(model, mj_data)
    wp_state = probe.capture_warp(model, wp_data)
    return {
        'step': step,
        'time_s': step * DT,
        'phase': 'load' if step <= LOAD_STEPS else 'release',
        'mujoco': mj_state,
        'warp': wp_state,
        'active_rows': {'mujoco': mj_rows, 'warp': wp_rows},
    }


def run_variant(*, xml: str, far_extension_limit: bool):
    model, axial_ids, axial_names = _build_model(xml, far_extension_limit=far_extension_limit)
    warp_model = mjw.put_model(model)
    mj_data = mujoco.MjData(model)
    wp_data = mjw.make_data(model, nworld=1)
    mujoco.mj_forward(model, mj_data)
    mjw.forward(warp_model, wp_data)
    wp.synchronize_device('cpu')

    if model.nu != 4:
        raise ValueError(f'Expected four tendon actuators, found {model.nu}.')
    if any(not (model.actuator_ctrlrange[i, 0] <= MOTOR_TORQUE_NM <= model.actuator_ctrlrange[i, 1])
           for i in range(model.nu)):
        raise ValueError('The 1 N cable command does not fit every actuator control range.')

    qpos_indices = [int(model.jnt_qposadr[jid]) for jid in sorted(axial_ids)]
    qpos_names = [axial_names[jid] for jid in sorted(axial_ids)]
    qpos0 = np.asarray(model.qpos0)[qpos_indices].copy()
    module_indices = []
    for module in range(1, 5):
        module_indices.append([
            index for index, name in enumerate(qpos_names)
            if name.startswith(f'seg{module}_elem')
        ])
    if any(len(indices) != 3 for indices in module_indices):
        raise RuntimeError('Expected three axial slides in each of four modules.')

    accel_z_index = int(model.sensor_adr[mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SENSOR, 'accel')]) + 2
    loaded_ctrl = np.full(model.nu, MOTOR_TORQUE_NM, dtype=np.float32)
    zero_ctrl = np.zeros(model.nu, dtype=np.float32)
    loaded_warp_ctrl = loaded_ctrl.reshape(1, -1)
    zero_warp_ctrl = zero_ctrl.reshape(1, -1)

    # Sensor and constraint comparison samples: 1 ms plus both sides of unload.
    sample_steps = set(range(0, TOTAL_STEPS + 1, 10))
    sample_steps.update(range(0, 21))
    sample_steps.update((LOAD_STEPS - 1, LOAD_STEPS, LOAD_STEPS + 1, TOTAL_STEPS))
    samples = []
    first_mismatch = {'load': None, 'release': None}
    max_rows = {
        backend: {phase: {'extension': 0, 'compression': 0}
                  for phase in ('load', 'release')}
        for backend in ('mujoco', 'warp')
    }

    load_end_qpos = None
    peak_slide = {
        backend: {'extension_from_load_end_m': 0.0, 'step': LOAD_STEPS, 'joint_name': None}
        for backend in ('mujoco', 'warp')
    }
    peak_module = {
        backend: {'extension_from_load_end_m': 0.0, 'step': LOAD_STEPS, 'module': None}
        for backend in ('mujoco', 'warp')
    }
    max_qpos = {
        backend: {'qpos_m': -float('inf'), 'step': None, 'joint_name': None}
        for backend in ('mujoco', 'warp')
    }
    min_qpos = {
        backend: {'qpos_m': float('inf'), 'step': None, 'joint_name': None}
        for backend in ('mujoco', 'warp')
    }

    for step in range(1, TOTAL_STEPS + 1):
        if step <= LOAD_STEPS:
            mj_data.ctrl[:] = loaded_ctrl
            wp_data.ctrl.assign(loaded_warp_ctrl)
        else:
            mj_data.ctrl[:] = zero_ctrl
            wp_data.ctrl.assign(zero_warp_ctrl)
        mujoco.mj_step(model, mj_data)
        mjw.step(warp_model, wp_data)

        mj_q = np.asarray(mj_data.qpos)[qpos_indices].copy()
        wp_q = wp_data.qpos.numpy().reshape(-1)[qpos_indices].copy()
        if step == LOAD_STEPS:
            load_end_qpos = {'mujoco': mj_q.copy(), 'warp': wp_q.copy()}
        if step >= LOAD_STEPS:
            for backend, qpos in (('mujoco', mj_q), ('warp', wp_q)):
                relative = qpos - load_end_qpos[backend]
                slide_index = int(np.argmax(relative))
                if float(relative[slide_index]) > peak_slide[backend]['extension_from_load_end_m']:
                    peak_slide[backend] = {
                        'extension_from_load_end_m': float(relative[slide_index]),
                        'step': step,
                        'joint_name': qpos_names[slide_index],
                    }
                for module, indices in enumerate(module_indices, start=1):
                    module_extension = float(np.sum(relative[indices]))
                    if module_extension > peak_module[backend]['extension_from_load_end_m']:
                        peak_module[backend] = {
                            'extension_from_load_end_m': module_extension,
                            'step': step,
                            'module': module,
                        }
        if step >= LOAD_STEPS:
            for backend, qpos in (('mujoco', mj_q), ('warp', wp_q)):
                max_index = int(np.argmax(qpos))
                min_index = int(np.argmin(qpos))
                if qpos[max_index] > max_qpos[backend]['qpos_m']:
                    max_qpos[backend] = {
                        'qpos_m': float(qpos[max_index]), 'step': step,
                        'joint_name': qpos_names[max_index],
                    }
                if qpos[min_index] < min_qpos[backend]['qpos_m']:
                    min_qpos[backend] = {
                        'qpos_m': float(qpos[min_index]), 'step': step,
                        'joint_name': qpos_names[min_index],
                    }

        if step in sample_steps:
            mujoco.mj_forward(model, mj_data)
            mjw.forward(warp_model, wp_data)
            wp.synchronize_device('cpu')
            item = _capture(model, mj_data, wp_data, axial_ids, step)
            rows_mj = item['active_rows']['mujoco']
            rows_wp = item['active_rows']['warp']
            ids_mj = sorted(row['joint_name'] for row in rows_mj)
            ids_wp = sorted(row['joint_name'] for row in rows_wp)
            phase = item['phase']
            if ids_mj != ids_wp and first_mismatch[phase] is None:
                first_mismatch[phase] = {
                    'step': step, 'time_s': step * DT,
                    'mujoco': rows_mj, 'warp': rows_wp,
                }
            for backend, rows in (('mujoco', rows_mj), ('warp', rows_wp)):
                for side in ('extension', 'compression'):
                    count = sum(row['side'] == side for row in rows)
                    max_rows[backend][phase][side] = max(
                        max_rows[backend][phase][side], count)
            samples.append(item)

    load_end_sample = next(sample for sample in samples if sample['step'] == LOAD_STEPS)
    first_release_sample = next(sample for sample in samples if sample['step'] == LOAD_STEPS + 1)
    release_samples = [sample for sample in samples if sample['step'] >= LOAD_STEPS + 1]
    accel_diffs = [abs(float(sample['mujoco']['sensordata'][accel_z_index])
                       - float(sample['warp']['sensordata'][accel_z_index]))
                   for sample in release_samples]
    max_release_index = int(np.argmax(accel_diffs))
    max_release_sample = release_samples[max_release_index]
    lower = float(np.min(model.jnt_range[list(axial_ids), 0]))
    upper = float(np.max(model.jnt_range[list(axial_ids), 1]))
    peak_qpos = max(max_qpos['mujoco']['qpos_m'], max_qpos['warp']['qpos_m'])
    min_all_qpos = min(min_qpos['mujoco']['qpos_m'], min_qpos['warp']['qpos_m'])

    return {
        'upper_limit_variant': 'far' if far_extension_limit else 'normal',
        'effective_axial_limits_m': {'lower_compression': lower, 'upper_extension': upper},
        'load': {
            'duration_s': LOAD_STEPS * DT,
            'motor_control_nm_each': MOTOR_TORQUE_NM,
            'nominal_tendon_tension_n_each': 1.0,
            'gear_each': float(model.actuator_gear[0, 0]),
        },
        'release': {'duration_s': RELEASE_STEPS * DT, 'motor_control_nm_each': 0.0},
        'accel_z_difference_m_s2': {
            'sensor_channel': 'accel.z',
            'sensor_index': accel_z_index,
            'at_load_end_step_1000': abs(
                float(load_end_sample['mujoco']['sensordata'][accel_z_index])
                - float(load_end_sample['warp']['sensordata'][accel_z_index])),
            'first_zero_control_step_1001': abs(
                float(first_release_sample['mujoco']['sensordata'][accel_z_index])
                - float(first_release_sample['warp']['sensordata'][accel_z_index])),
            'max_during_release': float(accel_diffs[max_release_index]),
            'max_during_release_step': int(max_release_sample['step']),
            'max_during_release_time_since_load_end_s': float(
                (max_release_sample['step'] - LOAD_STEPS) * DT),
            'sample_interval_s': 10 * DT,
        },
        'extension_after_load_end': {
            'max_single_slide_increase_m_by_backend': peak_slide,
            'max_module_total_increase_m_by_backend': peak_module,
            'maximum_axial_qpos_m_by_backend': max_qpos,
            'minimum_axial_qpos_m_by_backend': min_qpos,
            'max_qpos_above_original_extension_boundary_m': float(max(0.0, peak_qpos)),
            'compression_limit_reached': bool(min_all_qpos <= lower + 1e-8),
            'effective_extension_limit_reached': bool(peak_qpos >= upper - 1e-8),
        },
        'axial_constraint_rows': {
            'first_active_set_mismatch_by_phase': first_mismatch,
            'max_active_rows_by_backend_and_phase': max_rows,
            'sample_interval_s': 10 * DT,
        },
        'sampled_state_count': len(samples),
    }


def main():
    xml = probe.make_reference_xml()
    variants = [
        run_variant(xml=xml, far_extension_limit=False),
        run_variant(xml=xml, far_extension_limit=True),
    ]
    report = {
        'status': 'complete',
        'versions': {
            'mujoco': mujoco.__version__,
            'mujoco_warp': probe.importlib.metadata.version('mujoco-warp'),
            'warp_lang': probe.importlib.metadata.version('warp-lang'),
        },
        'device': 'cpu',
        'model': {
            'physical_modules': 4,
            'elements_per_module': 3,
            'bending_stiffness_nm_per_rad_per_module': 0.2143,
            'initial_axial_qpos_m_per_slide': -0.0002,
            'dt_s': DT,
            'xml_sha256': hashlib.sha256(xml.encode()).hexdigest(),
            'load_then_release_steps': [LOAD_STEPS, RELEASE_STEPS],
            'load_boundary_step': LOAD_STEPS,
        },
        'variants': variants,
    }
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
