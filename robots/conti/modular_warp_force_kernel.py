"""Warp kernel for profiles with different module discretizations/parameters."""

from __future__ import annotations

import numpy as np


def make_modular_force_kernel(wp, model, profile, device):
    slide_qpos, slide_dof, bend_qpos, bend_dof = [], [], [], []
    slide_offsets, bend_offsets = [0], [0]
    for slides, bends in zip(profile._slide_coordinates, profile._bend_coordinates, strict=True):
        slide_qpos.extend(q for q, _ in slides)
        slide_dof.extend(dof for _, dof in slides)
        bend_qpos.extend(q for q, _, _ in bends)
        bend_dof.extend(dof for _, dof, _ in bends)
        slide_offsets.append(len(slide_qpos))
        bend_offsets.append(len(bend_qpos))
    qpos0 = wp.array(np.asarray(model.qpos0, dtype=np.float32), dtype=wp.float32, device=device)
    slide_qpos_dev = wp.array(np.asarray(slide_qpos, dtype=np.int32), dtype=wp.int32, device=device)
    slide_dof_dev = wp.array(np.asarray(slide_dof, dtype=np.int32), dtype=wp.int32, device=device)
    bend_qpos_dev = wp.array(np.asarray(bend_qpos, dtype=np.int32), dtype=wp.int32, device=device)
    bend_dof_dev = wp.array(np.asarray(bend_dof, dtype=np.int32), dtype=wp.int32, device=device)
    slide_offsets_dev = wp.array(np.asarray(slide_offsets, dtype=np.int32), dtype=wp.int32, device=device)
    bend_offsets_dev = wp.array(np.asarray(bend_offsets, dtype=np.int32), dtype=wp.int32, device=device)
    params = {
        name: wp.array(np.asarray(profile.module_values(name), dtype=np.float32),
                       dtype=wp.float32, device=device)
        for name in (
            "axial_cubic_stiffness_n_per_m3", "axial_knee_m", "bending_k0_nm_per_rad",
            "bending_kinf_nm_per_rad", "bending_theta0_rad",
        )
    }

    @wp.kernel
    def apply_forces(qpos: wp.array2d(dtype=wp.float32),
                     qfrc_applied: wp.array2d(dtype=wp.float32),
                     qpos0_dev: wp.array(dtype=wp.float32),
                     slide_qpos_idx: wp.array(dtype=wp.int32),
                     slide_dof_idx: wp.array(dtype=wp.int32),
                     bend_qpos_idx: wp.array(dtype=wp.int32),
                     bend_dof_idx: wp.array(dtype=wp.int32),
                     slide_offsets_idx: wp.array(dtype=wp.int32),
                     bend_offsets_idx: wp.array(dtype=wp.int32),
                     axial_cubic: wp.array(dtype=wp.float32),
                     axial_knee: wp.array(dtype=wp.float32),
                     bending_k0: wp.array(dtype=wp.float32),
                     bending_kinf: wp.array(dtype=wp.float32),
                     bending_theta0: wp.array(dtype=wp.float32),
                     nv: int, module_count: int):
        world = wp.tid()
        for dof in range(nv):
            qfrc_applied[world, dof] = 0.0
        for module in range(module_count):
            slide_start = slide_offsets_idx[module]
            slide_end = slide_offsets_idx[module + 1]
            extension = wp.float32(0.0)
            for index in range(slide_start, slide_end):
                qindex = slide_qpos_idx[index]
                extension += qpos[world, qindex] - qpos0_dev[qindex]
            over_knee = wp.max(wp.abs(extension) - axial_knee[module], 0.0)
            axial_correction = wp.float32(0.0)
            if over_knee > 0.0:
                direction = wp.float32(1.0) if extension > 0.0 else wp.float32(-1.0)
                axial_correction = -direction * axial_cubic[module] * over_knee * over_knee * over_knee
            for index in range(slide_start, slide_end):
                dof = slide_dof_idx[index]
                qfrc_applied[world, dof] = qfrc_applied[world, dof] + axial_correction
            bend_start = bend_offsets_idx[module]
            bend_end = bend_offsets_idx[module + 1]
            elements = slide_end - slide_start
            for index in range(bend_start, bend_end):
                qindex = bend_qpos_idx[index]
                dof = bend_dof_idx[index]
                theta = wp.float32(elements) * (qpos[world, qindex] - qpos0_dev[qindex])
                correction = -(bending_k0[module] - bending_kinf[module]) * bending_theta0[module] * \
                    wp.tanh(theta / bending_theta0[module])
                qfrc_applied[world, dof] = qfrc_applied[world, dof] + correction

    def launch(data, worlds: int):
        wp.launch(
            apply_forces, dim=worlds,
            inputs=[
                data.qpos, data.qfrc_applied, qpos0,
                slide_qpos_dev, slide_dof_dev, bend_qpos_dev, bend_dof_dev,
                slide_offsets_dev, bend_offsets_dev,
                params["axial_cubic_stiffness_n_per_m3"], params["axial_knee_m"],
                params["bending_k0_nm_per_rad"], params["bending_kinf_nm_per_rad"],
                params["bending_theta0_rad"], model.nv, profile.module_count,
            ], device=device,
        )

    return launch
