"""Per-module bending from MuJoCo frame orientations, independent of joint limits."""

import re

import mujoco
import numpy as np


def _boundary_frames(model):
    """Prefer generated segment boundaries, then the nominal ball-joint chain."""
    sites = {}
    for i in range(model.nsite):
        match = re.fullmatch(r"boundary_(\d+)_center", model.site(i).name)
        if match:
            sites[int(match[1])] = i
    if sites:
        if len(sites) < 2 or set(sites) != set(range(len(sites))):
            raise ValueError("Expected contiguous boundary_<i>_center sites starting at 0.")
        return "site_xmat", [sites[i] for i in range(len(sites))]

    # In the nominal and spring XMLs each spine body represents one module.
    bodies = {model.body(i).name: i for i in range(model.nbody)}
    spines = sum(bool(re.fullmatch(r"spine\d+", name)) for name in bodies)
    if "base" not in bodies or not spines:
        return "xmat", []
    frames = [bodies["base"]]
    for i in range(1, spines + 1):
        body = bodies.get(f"spine{i}")
        if body is None or model.body_parentid[body] != frames[-1]:
            raise ValueError("Expected a continuous base, spine1, ..., spineN chain.")
        joints = model.jnt_type[model.jnt_bodyid == body]
        if mujoco.mjtJoint.mjJNT_BALL not in joints:
            raise ValueError(f"Expected a ball joint on spine{i}.")
        frames.append(body)
    return "xmat", frames


class ModuleBending:
    """Angle between the local +Z axes at each module's start and end.

    Pure twist leaves this angle unchanged. S-bends within one module can cancel,
    while opposite bends in separate modules incur independent penalties.
    """

    def __init__(self, model, limit_deg, weight):
        if not np.isfinite(limit_deg) or not 0 <= limit_deg <= 180:
            raise ValueError("limit_deg must be finite and in [0, 180].")
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("weight must be finite and nonnegative.")
        self.limit_rad = np.deg2rad(limit_deg)
        self.weight = float(weight)
        try:
            self._matrices, self._frames = _boundary_frames(model)
        except ValueError:
            if self.weight:
                raise
            self._matrices, self._frames = "xmat", []
        if not self._frames and self.weight:
            raise ValueError("Bending reward requires boundary_<i>_center sites or a base/spine chain.")

    def measure(self, data):
        """Return angles in degrees and the negative weighted squared excess in rad²."""
        if not self._frames:
            return np.empty(0), 0.0
        # MuJoCo stores row-major world rotations. Column 2 is the local +Z axis.
        axes = getattr(data, self._matrices)[self._frames, 2::3]
        start, end = axes[:-1], axes[1:]
        # atan2 remains accurate close to straight and fully folded poses.
        sine = np.linalg.norm(np.cross(start, end), axis=1)
        cosine = np.einsum("ij,ij->i", start, end)
        angles = np.arctan2(sine, cosine)
        excess = np.maximum(angles - self.limit_rad, 0.0)
        return np.rad2deg(angles), -self.weight * float(excess @ excess)
