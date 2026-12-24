"""GLFW setup for command-line viewers. Call before importing MuJoCo."""

import os
import sys


def prefer_x11():
    # Native Wayland GLFW can crash in mjr_makeContext. Respect explicit overrides.
    if (sys.platform == "linux" and os.environ.get("XDG_SESSION_TYPE") == "wayland"
            and os.environ.get("DISPLAY")):
        os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")


def require_display():
    # launch_passive starts a thread and can block forever when glfw.init fails.
    if sys.platform == "linux" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise ValueError("No graphical display. For an offline replay use MUJOCO_GL=egl and --mode timeline.")
