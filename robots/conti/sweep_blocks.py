"""Compiled block stepping for the opt-in sweep search."""

import ctypes
from pathlib import Path
import subprocess

import mujoco
import numpy as np


def build_kernel(destination: Path) -> Path:
    package = Path(mujoco.__file__).resolve().parent
    library = package / f"libmujoco.so.{mujoco.__version__}"
    target = destination / "sweep_kernel.so"
    subprocess.run(
        ["cc", "-O3", "-fPIC", "-shared", "-ffp-contract=off", "-fno-builtin-pow",
         "-I", str(package / "include"), str(Path(__file__).with_name("sweep_kernel.c")),
         str(library), f"-Wl,-rpath,{package}", "-lm", "-o", str(target)],
        check=True,
    )
    return target


class SweepBlocks:
    def __init__(self, simulation, kernel: Path):
        self.simulation = simulation
        self.library = ctypes.CDLL(str(kernel))
        pointer = ctypes.c_void_p
        integer = ctypes.c_int
        double = ctypes.c_double
        self.library.advance.argtypes = [
            pointer, pointer, pointer, pointer, integer, double, double, pointer,
            integer, integer, integer, pointer, pointer, integer, integer, integer,
            double, pointer, pointer, pointer,
        ]
        self.library.advance.restype = integer
        self.library.calibrate_load.argtypes = [
            pointer, pointer, pointer, pointer, integer, double, double, pointer,
            integer, integer, integer, pointer, pointer, integer, pointer, pointer,
        ]
        self.library.calibrate_load.restype = integer

        self.sites = np.asarray(simulation.boundaries, dtype=np.int32)
        profile = simulation.profile
        self.slides = np.empty((0, 2), dtype=np.int32)
        self.knee = self.cubic = 0.0
        if profile is not None:
            self.slides = np.array([pair for group in profile._slide_coordinates for pair in group],
                                   dtype=np.int32)
            self.knee = profile.axial_knee_m
            self.cubic = profile.axial_cubic_stiffness_n_per_m3
        self.xyz = np.empty((simulation.control_steps, 3))
        self.axes = np.empty((simulation.control_steps, len(self.sites), 3))
        self.flags = np.zeros(simulation.control_steps, dtype=np.uint8)

    def advance(self, command, count, *, angle_guard=True):
        """Return each physics sample in the block, stopping at an invalid sample."""
        sim = self.simulation
        controls = np.ascontiguousarray(command, dtype=np.float64)
        if controls.shape != (sim.model.nu,) or not np.isfinite(controls).all():
            raise ValueError("Expected one finite command per actuator")
        if not 1 <= count <= len(self.flags):
            raise ValueError("Block must fit in one control period")
        used = self.library.advance(
            sim.model._address, sim.data._address, sim.scratch._address,
            self.slides.ctypes.data, len(self.slides), self.knee, self.cubic,
            self.sites.ctypes.data, len(self.sites), sim.tcp_id, sim.floor_id,
            sim.origin.ctypes.data, controls.ctypes.data, count, False, True,
            np.deg2rad(180 - 1e-8) if angle_guard else 0.0,
            self.xyz.ctypes.data, self.axes.ctypes.data, self.flags.ctypes.data,
        )
        axes = self.axes[:used]
        dots = np.einsum("sij,sij->si", axes[:, :-1], axes[:, 1:])
        angles = np.rad2deg(np.arccos(np.clip(dots, -1, 1)))
        return self.xyz[:used].copy(), angles, self.flags[:used].copy()

    def calibrate_load(self, torque):
        sim = self.simulation
        sim.reset()
        sim.data.ctrl[:] = torque
        speed_limits = np.full(sim.model.nv, .05)
        speed_limits[sim.axial_dofs] = .001
        ring = np.empty((round(.1 / sim.dt) + 1, 3))
        result = np.empty(3)
        passed = self.library.calibrate_load(
            sim.model._address, sim.data._address, sim.scratch._address,
            self.slides.ctypes.data, len(self.slides), self.knee, self.cubic,
            self.sites.ctypes.data, len(self.sites), sim.tcp_id, sim.floor_id,
            sim.origin.ctypes.data, speed_limits.ctypes.data, sim.control_steps,
            ring.ctypes.data, result.ctypes.data,
        )
        return dict(passed=bool(passed), peak_angle_sum_deg=float(result[0]),
                    duration_s=float(result[1]),
                    minimum_mm=float(result[2]) * 1000 if np.isfinite(result[2]) else None)
