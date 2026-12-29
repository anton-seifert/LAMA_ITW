"""Device-resident nonlinear generalized-force kernel for the Conti profile.

This module imports no Warp package at module load. Pass the imported ``warp``
module to ``make_profile_force_kernel`` from an optional Warp entry point.
"""

from __future__ import annotations

import numpy as np


PROFILE_C2_REPORT_SCHEMA = 2


def profile_force_identity(profile) -> dict:
    """Describe the nonlinear force law used by this kernel and C1 runner."""
    return {
        "applied_each_physics_step": True,
        "native_mjcf_linear_forces_preserved": True,
        "axial_correction": "odd_cubic_extension_over_knee",
        "axial_cubic_stiffness_n_per_m3": float(profile.axial_cubic_stiffness_n_per_m3),
        "axial_knee_m": float(profile.axial_knee_m),
        "bending_correction": "degressive_tanh_moment",
        "bending_k0_nm_per_rad": float(profile.bending_k0_nm_per_rad),
        "bending_kinf_nm_per_rad": float(profile.bending_kinf_nm_per_rad),
        "bending_theta0_rad": float(profile.bending_theta0_rad),
    }


def make_profile_force_kernel(wp, model, profile, device):
    """Build persistent index arrays and a device kernel for one profile.

    Each kernel thread owns one world and writes the full generalized-force
    vector. It performs no host copies and is safe to capture inside a Warp
    CUDA graph together with ``mujoco_warp.step``.
    """
    slide_qpos, slide_dof = [], []
    bend_qpos, bend_dof = [], []
    for module in range(profile.module_count):
        slides = profile._slide_coordinates[module]
        bends = profile._bend_coordinates[module]
        if len(slides) != profile.elements_per_module or len(bends) != 2 * profile.elements_per_module:
            raise ValueError("profile coordinate map has unexpected module dimensions")
        slide_qpos.extend(q for q, _ in slides)
        slide_dof.extend(dof for _, dof in slides)
        bend_qpos.extend(q for q, _, _ in bends)
        bend_dof.extend(dof for _, dof, _ in bends)

    qpos0 = wp.array(np.asarray(model.qpos0, dtype=np.float32), dtype=wp.float32, device=device)
    slide_qpos_dev = wp.array(np.asarray(slide_qpos, dtype=np.int32), dtype=wp.int32, device=device)
    slide_dof_dev = wp.array(np.asarray(slide_dof, dtype=np.int32), dtype=wp.int32, device=device)
    bend_qpos_dev = wp.array(np.asarray(bend_qpos, dtype=np.int32), dtype=wp.int32, device=device)
    bend_dof_dev = wp.array(np.asarray(bend_dof, dtype=np.int32), dtype=wp.int32, device=device)

    @wp.kernel
    def apply_forces(qpos: wp.array2d(dtype=wp.float32),
                     qfrc_applied: wp.array2d(dtype=wp.float32),
                     qpos0_dev: wp.array(dtype=wp.float32),
                     slide_qpos_idx: wp.array(dtype=wp.int32),
                     slide_dof_idx: wp.array(dtype=wp.int32),
                     bend_qpos_idx: wp.array(dtype=wp.int32),
                     bend_dof_idx: wp.array(dtype=wp.int32),
                     nv: int,
                     module_count: int,
                     elements: int,
                     axial_cubic_stiffness: float,
                     axial_knee: float,
                     bending_k0: float,
                     bending_kinf: float,
                     bending_theta0: float):
        world = wp.tid()
        for dof in range(nv):
            qfrc_applied[world, dof] = 0.0
        for module in range(module_count):
            extension = wp.float32(0.0)
            for element in range(elements):
                index = module * elements + element
                qindex = slide_qpos_idx[index]
                extension += qpos[world, qindex] - qpos0_dev[qindex]
            over_knee = wp.max(wp.abs(extension) - axial_knee, 0.0)
            axial_correction = wp.float32(0.0)
            if over_knee > 0.0:
                direction = wp.float32(1.0) if extension > 0.0 else wp.float32(-1.0)
                axial_correction = -direction * axial_cubic_stiffness * over_knee * over_knee * over_knee
            for element in range(elements):
                index = module * elements + element
                dof = slide_dof_idx[index]
                qfrc_applied[world, dof] = qfrc_applied[world, dof] + axial_correction
            for element_axis in range(2 * elements):
                index = module * 2 * elements + element_axis
                qindex = bend_qpos_idx[index]
                dof = bend_dof_idx[index]
                theta = wp.float32(elements) * (qpos[world, qindex] - qpos0_dev[qindex])
                bending_correction = -(bending_k0 - bending_kinf) * bending_theta0 * wp.tanh(theta / bending_theta0)
                qfrc_applied[world, dof] = qfrc_applied[world, dof] + bending_correction

    def launch(data, worlds: int):
        wp.launch(
            apply_forces,
            dim=worlds,
            inputs=[
                data.qpos, data.qfrc_applied, qpos0,
                slide_qpos_dev, slide_dof_dev, bend_qpos_dev, bend_dof_dev,
                model.nv, profile.module_count, profile.elements_per_module,
                profile.axial_cubic_stiffness_n_per_m3, profile.axial_knee_m,
                profile.bending_k0_nm_per_rad, profile.bending_kinf_nm_per_rad,
                profile.bending_theta0_rad,
            ],
            device=device,
        )

    return launch
