"""Optional backend contract for the four-module glass trial profile.

This module deliberately does not alter the standard continuum environment or
the five-module trial. It exposes the same compiled profile model to CPU
MuJoCo and MuJoCo-Warp, applies profile-specific nonlinear forces before every
physics substep, and publishes the state/control/sensor fields needed by later
GPU-resident policy batching.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np


DEFAULT_PROFILE_SOURCE = Path(__file__).with_name("experimental_profile.py")
POLICY_PERIOD_S = 0.01


def load_profile_api(path: str | Path):
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"four-module profile source does not exist: {source}")
    spec = importlib.util.spec_from_file_location("conti_four_module_contract_profile", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load four-module profile source: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class ProfileModelIdentity:
    profile_id: str
    module_count: int
    xml_sha256: str
    timestep_s: float
    nq: int
    nv: int
    nu: int


def load_four_module_model(profile_source: str | Path = DEFAULT_PROFILE_SOURCE):
    """Compile exactly the existing four_module_glass_trial MJCF once."""
    import mujoco

    api = load_profile_api(profile_source)
    model, _first_data, profile = api.make_model()
    if profile.profile_id != "four_module_glass_trial" or profile.module_count != 4:
        raise ValueError("backend contract is restricted to four_module_glass_trial")
    if profile.axial_limits_enabled:
        raise ValueError("four_module_glass_trial must keep its axial stops disabled")
    xml = api.generate_profile_xml(profile)
    # Recompile from the canonical generated string so every backend receives
    # the exact same MJCF object and hash.
    model = mujoco.MjModel.from_xml_string(xml)
    api._bind_coordinates(model, profile)
    xml_sha = hashlib.sha256(xml.encode("utf-8")).hexdigest()
    identity = ProfileModelIdentity(
        profile_id=profile.profile_id,
        module_count=profile.module_count,
        xml_sha256=xml_sha,
        timestep_s=float(model.opt.timestep),
        nq=int(model.nq), nv=int(model.nv), nu=int(model.nu),
    )
    if not math.isclose(identity.timestep_s, 1e-4, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("four_module_glass_trial requires its existing 100 us physics step")
    return api, model, profile, identity


def load_modular_model(profile_path: str | Path, *,
                       imu_boundary: int | None = None):
    """Compile an opt-in JSON profile without relaxing the reference loader."""
    from robots.conti import modular_profile as api

    model, _first_data, profile = api.make_model(
        profile_path, imu_boundary=imu_boundary)
    xml = api.generate_profile_xml(profile)
    identity = ProfileModelIdentity(
        profile_id=profile.profile_id,
        module_count=profile.module_count,
        xml_sha256=hashlib.sha256(xml.encode("utf-8")).hexdigest(),
        timestep_s=float(model.opt.timestep),
        nq=int(model.nq), nv=int(model.nv), nu=int(model.nu),
    )
    if model.nu != 4:
        raise ValueError("modular continuum profiles retain exactly four tendon motors")
    return api, model, profile, identity


def _validate_world_index(world: int, worlds: int) -> int:
    if isinstance(world, bool) or not isinstance(world, int) or not 0 <= world < worlds:
        raise IndexError(f"world index must be in [0, {worlds})")
    return world


def _validate_controls(model, controls, worlds: int) -> np.ndarray:
    values = np.asarray(controls, dtype=np.float32)
    expected = (worlds, int(model.nu))
    if values.shape != expected:
        raise ValueError(f"controls must have shape {expected}")
    if not np.isfinite(values).all():
        raise ValueError("controls must be finite")
    limits = np.asarray(model.actuator_ctrlrange, dtype=np.float32)
    if np.any(values < limits[:, 0]) or np.any(values > limits[:, 1]):
        raise ValueError("controls are outside the profile actuator_ctrlrange")
    return values


def _select_warp_device(wp, device: str) -> str:
    if device != "cpu" and not (device.startswith("cuda:") and device[5:].isdigit()):
        raise ValueError("device must be 'cpu' or an explicit CUDA device such as 'cuda:0'")
    wp.init()
    if device.startswith("cuda:"):
        available = {str(candidate) for candidate in wp.get_cuda_devices()}
        if device not in available:
            found = ", ".join(sorted(available)) or "none"
            raise RuntimeError(f"requested Warp device {device!r} is unavailable; detected {found}")
    try:
        wp.set_device(device)
    except Exception as error:
        raise RuntimeError(f"could not select Warp device {device!r}") from error
    selected = str(wp.get_device())
    if selected != device:
        raise RuntimeError(f"requested Warp device {device!r} but selected {selected!r}")
    return selected


def policy_substeps(model, policy_period_s: float = POLICY_PERIOD_S, *,
                    reference_contract: bool = True) -> int:
    if not math.isfinite(policy_period_s) or policy_period_s <= 0:
        raise ValueError("policy period must be finite and positive")
    if reference_contract and not math.isclose(policy_period_s, POLICY_PERIOD_S,
                                               rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("four-module backend contract uses a fixed 10 ms policy period")
    value = policy_period_s / float(model.opt.timestep)
    count = int(round(value))
    if count < 1 or not math.isclose(value, count, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("policy period must be an integer number of model timesteps")
    return count


def snapshot_fields(qpos, qvel, ctrl, sensordata, time, qfrc_applied) -> dict:
    """Return independent host arrays with a stable common field contract."""
    return {
        "qpos": np.asarray(qpos).copy(),
        "qvel": np.asarray(qvel).copy(),
        "ctrl": np.asarray(ctrl).copy(),
        "sensordata": np.asarray(sensordata).copy(),
        "time": np.asarray(time).copy(),
        "qfrc_applied": np.asarray(qfrc_applied).copy(),
    }


class MujocoCpuBackend:
    """Reference backend: one MuJoCo MjData per world, stepped on CPU.

    Each world control is four motor torques in N·m and is held for the
    contract's 10 ms policy period.
    """

    backend_name = "mujoco-cpu"

    def __init__(self, api, model, profile, identity: ProfileModelIdentity,
                 worlds: int = 6, policy_period_s: float = POLICY_PERIOD_S,
                 generalized_policy: bool = False):
        import mujoco

        if isinstance(worlds, bool) or not isinstance(worlds, int) or worlds < 1:
            raise ValueError("worlds must be a positive integer")
        self.mujoco = mujoco
        self.api = api
        self.model = model
        self.profile = profile
        self.identity = identity
        self.worlds = worlds
        self.policy_period_s = float(policy_period_s)
        self.substeps = policy_substeps(model, self.policy_period_s,
                                        reference_contract=not generalized_policy)
        self.data = [mujoco.MjData(model) for _ in range(worlds)]
        self.step_count = 0
        for world in range(worlds):
            self.reset_world(world, np.zeros(model.nu, dtype=np.float32))

    def _checked_control(self, control) -> np.ndarray:
        values = np.asarray(control, dtype=np.float32)
        if values.shape != (self.model.nu,) or not np.isfinite(values).all():
            raise ValueError(f"world control must contain {self.model.nu} finite torques")
        limits = np.asarray(self.model.actuator_ctrlrange, dtype=np.float32)
        if np.any(values < limits[:, 0]) or np.any(values > limits[:, 1]):
            raise ValueError("control is outside the profile actuator_ctrlrange")
        return values

    def reset_world(self, world: int, control=None) -> dict:
        world = _validate_world_index(world, self.worlds)
        values = self._checked_control(
            np.zeros(self.model.nu, dtype=np.float32) if control is None else control)
        data = self.data[world]
        self.mujoco.mj_resetData(self.model, data)
        data.ctrl[:] = values
        self.api.apply_profile_forces(self.model, data, self.profile)
        self.mujoco.mj_forward(self.model, data)
        return self.snapshot()

    def apply_forces(self) -> np.ndarray:
        for data in self.data:
            self.api.apply_profile_forces(self.model, data, self.profile)
        return np.stack([data.qfrc_applied.copy() for data in self.data])

    def step_policy(self, controls) -> dict:
        values = _validate_controls(self.model, controls, self.worlds)
        for world, data in enumerate(self.data):
            data.ctrl[:] = values[world]
        # Recompute nonlinear profile forces before every physics substep.
        for _ in range(self.substeps):
            for data in self.data:
                self.api.apply_profile_forces(self.model, data, self.profile)
                self.mujoco.mj_step(self.model, data)
        # Publish one coherent post-integration state: forces and sensors are
        # recomputed from the final qpos/qvel, not left at the pre-step state.
        for data in self.data:
            self.api.apply_profile_forces(self.model, data, self.profile)
            self.mujoco.mj_forward(self.model, data)
        self.step_count += self.substeps
        return self.snapshot()

    def snapshot(self) -> dict:
        return snapshot_fields(
            np.stack([data.qpos for data in self.data]),
            np.stack([data.qvel for data in self.data]),
            np.stack([data.ctrl for data in self.data]),
            np.stack([data.sensordata for data in self.data]),
            np.asarray([data.time for data in self.data]),
            np.stack([data.qfrc_applied for data in self.data]),
        )


class WarpBatchBackend:
    """Batched MuJoCo-Warp backend with eager or optional CUDA-Graph stepping."""

    backend_name = "mujoco-warp-batch"

    def __init__(self, api, model, profile, identity: ProfileModelIdentity,
                 worlds: int = 6, device: str = "cpu", cuda_graph: bool = False,
                 policy_period_s: float = POLICY_PERIOD_S,
                 generalized_policy: bool = False, force_kernel_factory=None):
        import mujoco_warp as mjw
        import warp as wp

        if isinstance(worlds, bool) or not isinstance(worlds, int) or worlds < 1:
            raise ValueError("worlds must be a positive integer")
        if cuda_graph and not device.startswith("cuda:"):
            raise ValueError("CUDA Graph mode requires an explicit cuda:N device")
        if model.na or model.neq or model.nuserdata:
            raise ValueError("this profile contract currently expects no activation, equality, or userdata state")
        if force_kernel_factory is None:
            from robots.conti.warp_profile_force_kernel import make_profile_force_kernel
            force_kernel_factory = make_profile_force_kernel

        self.api = api
        self.model = model
        self.profile = profile
        self.identity = identity
        self.worlds = worlds
        self.device = _select_warp_device(wp, device)
        self.cuda_graph = bool(cuda_graph)
        self.policy_period_s = float(policy_period_s)
        self.substeps = policy_substeps(model, self.policy_period_s,
                                        reference_contract=not generalized_policy)
        self.mjw = mjw
        self.wp = wp
        self.warp_model = mjw.put_model(model)
        self.data = mjw.make_data(model, nworld=worlds)
        self.force_launch = force_kernel_factory(wp, model, profile, self.device)
        self._graph = None
        self._graph_substeps = None
        self.step_count = 0
        self.force_kernel_launch_count = 0
        self.graph_capture_warmup_steps = 0
        self.graph_capture_body_steps = 0
        self.snapshot_force_refresh_count = 0
        self._torch_state_views = None
        self._make_reset_kernel()
        self.data.ctrl.assign(np.zeros((worlds, model.nu), dtype=np.float32))
        self.force_launch(self.data, worlds)
        mjw.forward(self.warp_model, self.data)
        wp.synchronize_device(self.device)

    def _make_reset_kernel(self) -> None:
        wp = self.wp
        model = self.model
        baseline = self.mjw.make_data(model, nworld=1)
        mocap_pos = np.asarray(baseline.mocap_pos.numpy()[0], dtype=np.float32)
        mocap_quat = np.asarray(baseline.mocap_quat.numpy()[0], dtype=np.float32)
        self._qpos0 = wp.array(np.asarray(model.qpos0, dtype=np.float32),
                               dtype=wp.float32, device=self.device)
        self._mocap_pos0 = wp.array(mocap_pos, shape=(model.nmocap,),
                                    dtype=wp.vec3, device=self.device)
        self._mocap_quat0 = wp.array(mocap_quat, shape=(model.nmocap,),
                                     dtype=wp.quat, device=self.device)

        @wp.kernel
        def reset_selected_world(qpos: wp.array2d(dtype=wp.float32),
                                 qvel: wp.array2d(dtype=wp.float32),
                                 time: wp.array(dtype=wp.float32),
                                 ctrl: wp.array2d(dtype=wp.float32),
                                 qacc_warmstart: wp.array2d(dtype=wp.float32),
                                 qfrc_applied: wp.array2d(dtype=wp.float32),
                                 mocap_pos: wp.array2d(dtype=wp.vec3),
                                 mocap_quat: wp.array2d(dtype=wp.quat),
                                 qpos0: wp.array(dtype=wp.float32),
                                 mocap_pos0: wp.array(dtype=wp.vec3),
                                 mocap_quat0: wp.array(dtype=wp.quat),
                                 controls: wp.array(dtype=wp.float32),
                                 target: int, nq: int, nv: int, nu: int,
                                 nmocap: int):
            index = wp.tid()
            if index < nq:
                qpos[target, index] = qpos0[index]
            if index < nv:
                qvel[target, index] = 0.0
                qacc_warmstart[target, index] = 0.0
                qfrc_applied[target, index] = 0.0
            if index < nu:
                ctrl[target, index] = controls[index]
            if index < nmocap:
                mocap_pos[target, index] = mocap_pos0[index]
                mocap_quat[target, index] = mocap_quat0[index]
            if index == 0:
                time[target] = 0.0

        self._reset_selected_world = reset_selected_world

    def _checked_controls(self, controls) -> np.ndarray:
        return _validate_controls(self.model, controls, self.worlds)

    def _advance_substep(self) -> None:
        self.force_launch(self.data, self.worlds)
        self.force_kernel_launch_count += 1
        self.mjw.step(self.warp_model, self.data)

    def _copy_capture_state(self, source, destination) -> None:
        """Copy the mutable integration state device-to-device, including ctrl."""
        for name in ("qpos", "qvel", "act", "time", "qacc_warmstart",
                     "mocap_pos", "mocap_quat", "userdata", "eq_active", "ctrl"):
            source_array = getattr(source, name, None)
            destination_array = getattr(destination, name, None)
            if source_array is None or destination_array is None:
                continue
            if not hasattr(source_array, "shape") or not hasattr(destination_array, "shape"):
                continue
            if source_array.shape != destination_array.shape:
                raise ValueError(f"cannot align Warp capture state field {name}: shapes differ")
            if any(size == 0 for size in source_array.shape):
                continue
            self.wp.copy(destination_array, source_array)

    def _capture_policy_graph(self, controls: np.ndarray) -> None:
        backup = self.mjw.make_data(self.model, nworld=self.worlds)
        self.data.ctrl.assign(controls)
        self._copy_capture_state(self.data, backup)
        # Compile force, forward, solver, and step kernels before entering
        # ScopedCapture. Restoring the saved state makes this warmup invisible
        # to the first policy transition.
        for _ in range(2):
            self._advance_substep()
        self.mjw.forward(self.warp_model, self.data)
        self.wp.synchronize_device(self.device)
        self.graph_capture_warmup_steps += 2
        self._copy_capture_state(backup, self.data)
        self.force_launch(self.data, self.worlds)
        self.mjw.forward(self.warp_model, self.data)
        self.wp.synchronize_device(self.device)
        with self.wp.ScopedCapture(device=self.device) as capture:
            for _ in range(self.substeps):
                self._advance_substep()
        self.wp.synchronize_device(self.device)
        self._graph = capture.graph
        self._graph_substeps = self.substeps
        self.graph_capture_body_steps += self.substeps
        self._copy_capture_state(backup, self.data)
        self.force_launch(self.data, self.worlds)
        self.mjw.forward(self.warp_model, self.data)
        self.wp.synchronize_device(self.device)

    def reset_world(self, world: int, control=None) -> dict:
        world = _validate_world_index(world, self.worlds)
        values = _validate_controls(
            self.model,
            np.asarray(control if control is not None else np.zeros(self.model.nu),
                       dtype=np.float32)[None, :],
            1,
        )[0]
        controls_device = self.wp.array(values, dtype=self.wp.float32, device=self.device)
        dim = max(self.model.nq, self.model.nv, self.model.nu, self.model.nmocap, 1)
        self.wp.launch(
            self._reset_selected_world,
            dim=dim,
            inputs=[
                self.data.qpos, self.data.qvel, self.data.time, self.data.ctrl,
                self.data.qacc_warmstart, self.data.qfrc_applied,
                self.data.mocap_pos, self.data.mocap_quat,
                self._qpos0, self._mocap_pos0, self._mocap_quat0,
                controls_device, world, self.model.nq, self.model.nv,
                self.model.nu, self.model.nmocap,
            ],
            device=self.device,
        )
        views = self.torch_state_views()
        views["target_xyz"][world].zero_()
        self.refresh()
        return self.snapshot()

    def apply_forces(self) -> np.ndarray:
        self.force_launch(self.data, self.worlds)
        self.wp.synchronize_device(self.device)
        return np.asarray(self.data.qfrc_applied.numpy()).copy()

    def step_policy(self, controls) -> dict:
        values = self._checked_controls(controls)
        self.data.ctrl.assign(values)
        if self.cuda_graph:
            if self._graph is None:
                self._capture_policy_graph(values)
            elif self._graph_substeps != self.substeps:
                raise RuntimeError("captured graph does not match the policy substep count")
            self.data.ctrl.assign(values)
            self.wp.capture_launch(self._graph)
            self.force_kernel_launch_count += self.substeps
        else:
            for _ in range(self.substeps):
                self._advance_substep()
        # As with CPU MuJoCo, expose forces and sensors after the final
        # integration at the same policy boundary on every Warp mode.
        self.step_count += self.substeps
        self.refresh()
        return self.snapshot()

    def torch_state_views(self) -> dict:
        """Return zero-copy Torch aliases of the live device-resident Warp state."""
        if self._torch_state_views is None:
            import torch

            names = (
                "qpos", "qvel", "ctrl", "sensordata", "time",
                "actuator_length", "actuator_velocity", "site_xpos", "site_xmat",
                "qfrc_applied", "qacc_warmstart", "mocap_pos", "mocap_quat",
            )
            self._torch_state_views = {
                name: self.wp.to_torch(getattr(self.data, name)) for name in names
            }
            self._torch_state_views["contact_geom"] = self.wp.to_torch(self.data.contact.geom)
            self._torch_state_views["contact_worldid"] = self.wp.to_torch(self.data.contact.worldid)
            self._torch_state_views["contact_count"] = self.wp.to_torch(self.data.nacon)
            self._torch_state_views["target_xyz"] = torch.zeros(
                (self.worlds, 3), dtype=torch.float32, device=self.device)
            self._torch_state_views["module_bend_angles"] = torch.zeros(
                (self.worlds, self.profile.module_count, 2),
                dtype=torch.float32, device=self.device)
            self._torch_state_views["module_bend_magnitude"] = torch.zeros(
                (self.worlds, self.profile.module_count),
                dtype=torch.float32, device=self.device)
            self._module_bend_indices = []
            qpos0 = np.asarray(self.model.qpos0, dtype=np.float32)
            self._module_bend_reference = []
            for coordinates in self.profile._bend_coordinates:
                axes = []
                references = []
                for axis in ("x", "y"):
                    indices = [qpos for qpos, _dof, item_axis in coordinates
                               if item_axis == axis]
                    if not indices:
                        raise ValueError(f"module bend map is missing axis {axis}")
                    axes.append(torch.as_tensor(indices, dtype=torch.int64, device=self.device))
                    references.append(torch.as_tensor(qpos0[indices], dtype=torch.float32,
                                                      device=self.device))
                self._module_bend_indices.append(tuple(axes))
                self._module_bend_reference.append(tuple(references))
            self._refresh_module_bend_views(self._torch_state_views)
        return self._torch_state_views

    def _refresh_module_bend_views(self, views: dict) -> None:
        """Update per-module x/y bend angles (radians) from qpos on device."""
        import torch

        qpos = views["qpos"]
        modules = []
        for indices, references in zip(self._module_bend_indices,
                                       self._module_bend_reference):
            axes = []
            for axis_indices, axis_reference in zip(indices, references):
                axes.append((qpos.index_select(1, axis_indices) - axis_reference).sum(dim=1))
            modules.append(torch.stack(axes, dim=1))
        angles = torch.stack(modules, dim=1)
        views["module_bend_angles"].copy_(angles)
        views["module_bend_magnitude"].copy_(torch.linalg.vector_norm(angles, dim=-1))

    def refresh(self) -> dict:
        """Recompute profile forces and sensors; return current zero-copy Torch views."""
        self.force_launch(self.data, self.worlds)
        self.mjw.forward(self.warp_model, self.data)
        self.force_kernel_launch_count += 1
        self.snapshot_force_refresh_count += 1
        self.wp.synchronize_device(self.device)
        views = self.torch_state_views()
        self._refresh_module_bend_views(views)
        return views

    def forward(self) -> dict:
        """Alias for ``refresh`` after callers edit live device state."""
        return self.refresh()

    def set_world_states(self, mask, qpos, qvel, ctrl, target_xyz=None) -> dict:
        """Masked device-side reset from measured states, then refresh once.

        ``mask`` has shape ``(worlds,)`` and dtype bool. ``qpos``, ``qvel`` and
        ``ctrl`` are float32 tensors shaped ``(worlds,nq)``, ``(worlds,nv)``
        and ``(worlds,nu)`` on this backend's device. Optional ``target_xyz``
        is task data in world-frame metres with shape ``(worlds,3)``; it is
        stored in the returned Torch views and does not alter MJCF physics.
        Selected worlds have time, qacc warmstart, and applied-force state
        cleared before profile forces and sensors are recomputed.
        """
        import torch

        device = torch.device(self.device)
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise TypeError("mask must be a bool Torch tensor")
        if tuple(mask.shape) != (self.worlds,) or mask.device != device:
            raise ValueError(f"mask must have shape ({self.worlds},) on {device}")
        expected = {
            "qpos": (self.worlds, int(self.model.nq)),
            "qvel": (self.worlds, int(self.model.nv)),
            "ctrl": (self.worlds, int(self.model.nu)),
        }
        for name, value in (("qpos", qpos), ("qvel", qvel), ("ctrl", ctrl)):
            if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
                raise TypeError(f"{name} must be a float32 Torch tensor")
            if tuple(value.shape) != expected[name] or value.device != device:
                raise ValueError(f"{name} must have shape {expected[name]} on {device}")
            if not bool(torch.isfinite(value).all().item()):
                raise ValueError(f"{name} must contain only finite values")
        ctrlrange = torch.as_tensor(np.asarray(self.model.actuator_ctrlrange, dtype=np.float32),
                                    dtype=torch.float32, device=device)
        if bool(((ctrl < ctrlrange[:, 0]) | (ctrl > ctrlrange[:, 1])).any().item()):
            raise ValueError("ctrl is outside the profile actuator_ctrlrange")
        if target_xyz is not None:
            if not isinstance(target_xyz, torch.Tensor) or target_xyz.dtype != torch.float32:
                raise TypeError("target_xyz must be a float32 Torch tensor")
            if tuple(target_xyz.shape) != (self.worlds, 3) or target_xyz.device != device:
                raise ValueError(f"target_xyz must have shape ({self.worlds}, 3) on {device}")
            if not bool(torch.isfinite(target_xyz).all().item()):
                raise ValueError("target_xyz must contain only finite values")

        views = self.torch_state_views()
        selected = mask[:, None]
        for name, source in (("qpos", qpos), ("qvel", qvel), ("ctrl", ctrl)):
            views[name].copy_(torch.where(selected, source, views[name]))
        for name in ("qacc_warmstart", "qfrc_applied"):
            views[name].masked_fill_(selected, 0.0)
        views["time"].masked_fill_(mask, 0.0)
        if target_xyz is not None:
            views["target_xyz"].copy_(torch.where(selected, target_xyz, views["target_xyz"]))
        return self.refresh()

    def floor_contact_mask(self, floor_geom_id: int):
        """Return a device bool mask `(worlds,)` for active contacts with a geom.

        MuJoCo-Warp stores contacts in flat arrays: `contact_geom` is
        `(naconmax,2)`, `contact_worldid` is `(naconmax,)`, and
        `contact_count` is `(1,)`, the total active contact count across worlds.
        Only entries below that count are valid.
        """
        import torch

        views = self.torch_state_views()
        geom = views["contact_geom"]
        worldid = views["contact_worldid"].to(torch.int64)
        count = views["contact_count"][0].to(torch.int64)
        active = torch.arange(worldid.shape[0], device=worldid.device) < count
        has_floor = (geom == int(floor_geom_id)).any(dim=1) & active
        valid_world = (worldid >= 0) & (worldid < self.worlds)
        values = (has_floor & valid_world).to(torch.int32)
        indices = worldid.clamp(min=0, max=self.worlds - 1)
        result = torch.zeros(self.worlds, dtype=torch.int32, device=worldid.device)
        result.scatter_reduce_(0, indices, values, reduce="amax", include_self=True)
        return result.bool()

    def _capture_policy_graph_from_device_ctrl(self) -> None:
        """Capture the fixed interval without copying the live controls to host."""
        backup = self.mjw.make_data(self.model, nworld=self.worlds)
        self._copy_capture_state(self.data, backup)
        for _ in range(2):
            self._advance_substep()
        self.mjw.forward(self.warp_model, self.data)
        self.wp.synchronize_device(self.device)
        self.graph_capture_warmup_steps += 2

        def restore_saved_state() -> None:
            self._copy_capture_state(backup, self.data)
            self.force_launch(self.data, self.worlds)
            self.mjw.forward(self.warp_model, self.data)
            self.wp.synchronize_device(self.device)

        restore_saved_state()
        with self.wp.ScopedCapture(device=self.device) as capture:
            for _ in range(self.substeps):
                self._advance_substep()
        self.wp.synchronize_device(self.device)
        self._graph = capture.graph
        self._graph_substeps = self.substeps
        self.graph_capture_body_steps += self.substeps
        restore_saved_state()

    def step_policy_torch(self, controls):
        """Step from a Torch tensor, writing ctrl without a NumPy state roundtrip.

        ``controls`` is already in N·m and must live on this backend's device.
        Returns the cached zero-copy state views after completing the policy step.
        """
        import torch

        if not isinstance(controls, torch.Tensor):
            raise TypeError("Torch controls must be a torch.Tensor")
        expected = (self.worlds, int(self.model.nu))
        if tuple(controls.shape) != expected or controls.dtype != torch.float32:
            raise ValueError(f"Torch controls must be float32 with shape {expected}")
        expected_device = torch.device(self.device)
        if controls.device != expected_device:
            raise ValueError(f"Torch controls must be on {expected_device}")
        if not controls.is_contiguous():
            raise ValueError("Torch controls must be contiguous")
        if not bool(torch.isfinite(controls).all().item()):
            raise ValueError("Torch controls must be finite")
        ctrlrange = torch.as_tensor(
            np.asarray(self.model.actuator_ctrlrange, dtype=np.float32),
            dtype=torch.float32, device=controls.device)
        if bool(((controls < ctrlrange[:, 0]) | (controls > ctrlrange[:, 1])).any().item()):
            raise ValueError("Torch controls are outside the profile actuator_ctrlrange")
        views = self.torch_state_views()
        views["ctrl"].copy_(controls)
        if controls.is_cuda:
            torch.cuda.synchronize(controls.device)
        if self.cuda_graph:
            if self._graph is None:
                self._capture_policy_graph_from_device_ctrl()
            elif self._graph_substeps != self.substeps:
                raise RuntimeError("captured graph does not match the policy substep count")
            self.wp.capture_launch(self._graph)
            self.force_kernel_launch_count += self.substeps
        else:
            for _ in range(self.substeps):
                self._advance_substep()
        self.force_launch(self.data, self.worlds)
        self.mjw.forward(self.warp_model, self.data)
        self.force_kernel_launch_count += 1
        self.snapshot_force_refresh_count += 1
        self.wp.synchronize_device(self.device)
        self.step_count += self.substeps
        return views

    def snapshot(self) -> dict:
        return snapshot_fields(
            self.data.qpos.numpy(), self.data.qvel.numpy(), self.data.ctrl.numpy(),
            self.data.sensordata.numpy(), self.data.time.numpy(),
            self.data.qfrc_applied.numpy(),
        )

    @property
    def device_state(self):
        """Return the live Warp data for future GPU-resident consumers."""
        return self.data


def create_backends(profile_source: str | Path = DEFAULT_PROFILE_SOURCE,
                    worlds: int = 6, warp_device: str = "cpu",
                    cuda_graph: bool = False):
    api, model, profile, identity = load_four_module_model(profile_source)
    return (
        MujocoCpuBackend(api, model, profile, identity, worlds=worlds),
        WarpBatchBackend(api, model, profile, identity, worlds=worlds,
                         device=warp_device, cuda_graph=cuda_graph),
    )


def create_modular_backends(profile_path: str | Path, *, worlds: int = 6,
                            warp_device: str = "cpu", cuda_graph: bool = False,
                            policy_period_s: float = POLICY_PERIOD_S,
                            imu_boundary: int | None = None):
    """Create optional generic CPU/Warp backends from a JSON module profile."""
    from robots.conti.modular_warp_force_kernel import make_modular_force_kernel

    api, model, profile, identity = load_modular_model(
        profile_path, imu_boundary=imu_boundary)
    return (
        MujocoCpuBackend(api, model, profile, identity, worlds=worlds,
                         policy_period_s=policy_period_s, generalized_policy=True),
        WarpBatchBackend(api, model, profile, identity, worlds=worlds,
                         device=warp_device, cuda_graph=cuda_graph,
                         policy_period_s=policy_period_s, generalized_policy=True,
                         force_kernel_factory=make_modular_force_kernel),
    )
