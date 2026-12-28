"""Export a complete, self-contained timeline from one deterministic policy rollout."""

from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from robots.conti.settings import REWARD_WEIGHTS


class Timeline:
    """Capture each rendered pose and the corresponding MuJoCo integration state."""

    def __init__(self, robot, case, speed, config):
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.states = []
        self.frames = []
        self.rewards = []
        self.components = []
        self.settings = {
            "caseId": None if case is None else case["case_id"],
            "dt": robot.control_timestep,
            "radius": robot.goal_distance,
            "speed": speed,
            "weights": {name: float(config[key]) for name, key in REWARD_WEIGHTS.items() if key in config},
        }

    def capture(self, robot, reward, info):
        if info["steps_passed"] != len(self.frames):
            raise ValueError("Timeline needs one frame per step starting at reset.")
        # The reset has no action or reward. Keep a zero row for frame alignment.
        self.rewards.append(float(reward))
        self.components.append(dict(info["rewards"]) if self.frames else {})
        state = np.empty(mujoco.mj_stateSize(robot.model, self.spec))
        mujoco.mj_getState(robot.model, robot.data, state, self.spec)
        self.states.append(state)
        with BytesIO() as stream:
            Image.fromarray(robot.render()).save(stream, "JPEG", quality=88, subsampling=0)
            self.frames.append(b64encode(stream.getvalue()).decode("ascii"))

    def save(self, folder, times, torque, delta, distance):
        if len(self.frames) < 2:
            raise ValueError("Timeline needs a reset and at least one control step.")
        names = list(self.components[1])
        components = np.asarray([[0.] * len(names)] + [
            [row[name] for name in names] for row in self.components[1:]
        ], dtype=float)
        metrics = {
            "reward": np.asarray(self.rewards),
            "episode_return": np.cumsum(self.rewards),
            "reward_components": components,
            "time_s": np.asarray(times),
            "torque_nm": np.asarray(torque),
            "delta_nm": np.asarray(delta),
            "distance_m": np.asarray(distance),
        }
        if not all(len(values) == len(self.frames) for values in metrics.values()):
            raise ValueError("Timeline frames and measurements must stay aligned.")
        np.savez_compressed(folder / "trajectory.npz", **metrics, state=self.states, reward_names=names,
                            state_spec=int(self.spec))
        payload = dict(self.settings, frames=self.frames, reward_names=names,
                       **{key: values.tolist() for key, values in metrics.items()})
        # Keep file:// playback independent of a server, network or local Python process.
        encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
        page = folder / "timeline.html"
        page.write_text(template.replace("__TRACE_JSON__", encoded), encoding="utf-8")
        print(f"Open replay: {page.resolve().as_uri()}")
