"""Replay a single Conti episode with the checkpoint's model and normalization."""

from contextlib import ExitStack
import time

import matplotlib.pyplot as plt
import numpy as np

from robots.conti.runtime import episode, load_checkpoint_config, open_policy
from shared.models import result_directory


def plot_trace(path, times, torque, delta, distance, radius):
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
    try:
        labels = ["+X", "+Y", "−X", "−Y"]
        axes[0].plot(times, torque, label=labels)
        axes[0].legend(ncols=4)
        axes[0].set_ylabel("Motor command [N m]")
        axes[1].plot(times, delta)
        axes[1].set_ylabel("Change per step [N m]")
        axes[2].plot(times, np.array(distance) * 1000)
        axes[2].axhline(radius * 1000, ls="--", color="tab:green", label="Goal radius")
        axes[2].legend()
        axes[2].set_ylabel("TCP error [mm]")
        axes[2].set_xlabel("Simulation time [s]")
        for axis in axes:
            axis.grid(alpha=.25)
        fig.savefig(path, dpi=140)
    finally:
        plt.close(fig)


def replay(model_path, case=None, mode="human", speed=1.0):
    """Render the actual simulated state, including the terminal step exactly once."""
    if mode not in ("human", "video", "timeline") or not np.isfinite(speed) or speed <= 0:
        raise ValueError("Use human, video or timeline mode and a positive, finite playback speed.")
    config = load_checkpoint_config(model_path)
    times, torque, delta, distance = [], [], [], []
    with ExitStack() as stack:
        model, env = stack.enter_context(open_policy(model_path, config))
        robot = env.venv.envs[0].unwrapped
        dt = robot.control_timestep
        report = result_directory(model_path, "replay")
        if mode == "timeline":
            from robots.conti.timeline import Timeline
            timeline = Timeline(robot, case, speed)
            robot.render_mode = "rgb_array"
        elif mode == "video":
            import imageio.v2 as imageio
            writer = stack.enter_context(imageio.get_writer(str(report / "replay.mp4"), fps=speed / dt))
            robot.render_mode = "rgb_array"
        else:
            robot.render_mode = "human"
        start = None
        for _, info in episode(model, env, case, include_reset=mode == "timeline"):
            step = info["steps_passed"]
            times.append(step * dt)
            torque.append(info["motor_torque_nm"])
            delta.append(info["delta_torque_nm"])
            distance.append(info["distance"])
            if mode == "timeline":
                timeline.capture(robot)
            elif mode == "video":
                writer.append_data(robot.render())
            else:
                robot.render()
                if robot.viewer is not None and not robot.viewer.is_running():
                    break
                if start is None:
                    start = time.monotonic()
                # Wall-clock pacing never changes physics or action timing.
                time.sleep(max(0, start + step * dt / speed - time.monotonic()))
        if mode == "timeline":
            timeline.save(report, times, torque, delta, distance)
    plot_trace(report / "render_plot.png", times, torque, delta, distance, config["goal_distance"])
    print(f"Replay: {step} steps, final error {distance[-1]*1000:.1f} mm, output {report}")
    return report
