"""Model and state contracts for the opt-in constrained Conti sweep."""

from dataclasses import dataclass
import hashlib
import re

import mujoco as mj
import numpy as np

from robots.conti import experimental_profile
from robots.conti.model_generator import RobotParameters, generate_xml

MODEL_NAMES = ("four-local-axial", "five-v35")
CONTROL_PERIOD_S = 0.01
INTEGRATION = mj.mjtState.mjSTATE_INTEGRATION


def _five_v35_xml() -> str:
    parameters = RobotParameters(
        timestep_s=0.0001,
        elements_per_segment=[3] * 5,
        bending_stiffness_nm_per_rad=[0.8307888029396937] * 5,
        bending_damping_nm_s_per_rad=[0.1] * 5,
    )
    return generate_xml(parameters, operating_limit_nm=0.2)


@dataclass(frozen=True)
class SweepSample:
    tcp_m: np.ndarray
    module_bend_deg: np.ndarray
    finite: bool


class SweepModel:
    """Resolve model geometry and provide a shared integration-state interface."""

    def __init__(self, variant: str):
        self.profile = None
        if variant == "four-local-axial":
            model, data, self.profile = experimental_profile.make_four_local_axial_model()
            self.control_limit_nm = self.profile.operating_limit_nm
        elif variant == "five-v35":
            model = mj.MjModel.from_xml_string(_five_v35_xml())
            data = mj.MjData(model)
            self.control_limit_nm = float(model.numeric("operating_limit_nm").data[0])
        else:
            raise ValueError(f"Unknown sweep model {variant!r}")

        self.variant = variant
        self.model = model
        self.data = data
        self.scratch = mj.MjData(model)
        self.dt = model.opt.timestep
        self.control_steps = round(CONTROL_PERIOD_S / self.dt)
        if not np.isclose(self.control_steps * self.dt, CONTROL_PERIOD_S, rtol=0, atol=1e-12):
            raise ValueError("The control period must be an integer number of physics steps")

        boundaries = {}
        for site in range(model.nsite):
            match = re.fullmatch(r"boundary_(\d+)_center", model.site(site).name)
            if match:
                boundaries[int(match[1])] = site
        if len(boundaries) < 2 or set(boundaries) != set(range(len(boundaries))):
            raise ValueError("Expected contiguous module boundary sites starting with boundary_0_center")
        self.boundaries = np.array([boundaries[index] for index in range(len(boundaries))])
        self.tcp_id = model.site("tcp").id
        self.floor_id = model.geom("floor").id
        self.control_bounds = model.actuator_ctrlrange.copy()
        self.force_bounds = model.actuator_forcerange.copy()
        slide = model.jnt_type == mj.mjtJoint.mjJNT_SLIDE
        self.axial_dofs = model.jnt_dofadr[slide]
        self.bend_dofs = np.setdiff1d(np.arange(model.nv), self.axial_dofs)
        self.state_size = mj.mj_stateSize(model, INTEGRATION)
        self.reset()

        self.scratch.qpos[:] = model.qpos_spring
        mj.mj_kinematics(model, self.scratch)
        self.length_m = float(np.linalg.norm(
            self.scratch.site_xpos[self.tcp_id] - self.scratch.site_xpos[self.boundaries[0]]))

    def model_sha256(self) -> str:
        contents = np.empty(mj.mj_sizeModel(self.model), dtype=np.uint8)
        mj.mj_saveModel(self.model, None, contents)
        return hashlib.sha256(contents).hexdigest()

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        self.origin = self.data.site_xpos[self.boundaries[0]].copy()

    def checkpoint(self) -> np.ndarray:
        state = np.empty(self.state_size)
        mj.mj_getState(self.model, self.data, state, INTEGRATION)
        return state

    def restore(self, state: np.ndarray):
        mj.mj_resetData(self.model, self.data)
        mj.mj_setState(self.model, self.data, state, INTEGRATION)

    def advance(self):
        if self.profile is None:
            mj.mj_step(self.model, self.data)
        else:
            experimental_profile.step_four_local_axial(self.model, self.data, self.profile, nstep=1)

    def sample(self) -> SweepSample:
        # mj_step leaves derived kinematics at the start of the physics step.
        self.scratch.qpos[:] = self.data.qpos
        mj.mj_kinematics(self.model, self.scratch)
        tcp = self.scratch.site_xpos[self.tcp_id] - self.origin
        axes = self.scratch.site_xmat[self.boundaries, 2::3]
        cosine = np.einsum("ij,ij->i", axes[:-1], axes[1:])
        bends = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
        finite = all(np.isfinite(values).all() for values in (self.data.qpos, self.data.qvel, tcp, bends))
        return SweepSample(tcp, bends, finite)

    def floor_contact(self, data: mj.MjData) -> bool:
        return any(self.floor_id in (contact.geom1, contact.geom2) for contact in data.contact)
