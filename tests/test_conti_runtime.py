"""Eval/replay parity, case selection and reset accounting, independent of the holdout."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

import mujoco
import numpy as np

from robots.conti.config_baseline import get_config
from robots.conti.env import ResetError, RobotWorldEnv
from robots.conti.runtime import episode, make_envs, snapshot_xml
from robots.conti.testing import bending_counts, evaluate_case, passed, select_cases, summarize
from shared.viewer import prefer_x11, require_display


CASE = {"case_id": 42, "seed": 719, "start_torque": [.04, 0, .02, 0],
        "target_pos": [.15, .16, .43]}


class ContiRuntimeTests(unittest.TestCase):
    def test_native_viewer_cannot_change_policy_state(self):
        screen = MagicMock()
        with RobotWorldEnv(get_config(), render_mode="human") as robot, \
                patch("robots.conti.env.require_display"), \
                patch("robots.conti.env.viewer.launch_passive", return_value=screen) as launch:
            robot.reset(options=CASE)
            robot.render()
            display_model, display_data = launch.call_args.args
            self.assertIsNot(display_model, robot.model)
            self.assertIsNot(display_data, robot.data)

            def slider_and_mouse_input():
                display_data.ctrl[:] = 0.
                display_data.xfrc_applied[:] = 12.
                display_model.opt.gravity[:] = 0.
                display_data.qpos[:] = 0.

            screen.sync.side_effect = slider_and_mouse_input
            robot.step(np.ones(4))
            before = robot.data.qpos.copy()
            robot.render()
            np.testing.assert_array_equal(robot.data.qpos, before)
            np.testing.assert_array_equal(robot.data.ctrl, [.1] * 4)
            self.assertFalse(robot.data.xfrc_applied.any())
            self.assertLess(robot.model.opt.gravity[2], 0.)
            screen.sync.side_effect = None
            robot.render()
            np.testing.assert_array_equal(display_data.qpos, robot.data.qpos)
            np.testing.assert_array_equal(display_data.ctrl, robot.data.ctrl)
            np.testing.assert_array_equal(display_data.mocap_pos, robot.data.mocap_pos)
            np.testing.assert_array_equal(display_data.site("tcp").xpos, robot.data.site("tcp").xpos)
            self.assertFalse(display_data.xfrc_applied.any())
        screen.close.assert_called_once()

    def test_viewer_backend_respects_explicit_and_wayland_only_sessions(self):
        with patch("shared.viewer.sys.platform", "linux"), patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "timeline"):
                require_display()
            os.environ.update(XDG_SESSION_TYPE="wayland", WAYLAND_DISPLAY="wayland-0")
            prefer_x11()
            self.assertNotIn("PYGLFW_LIBRARY_VARIANT", os.environ)
            os.environ["DISPLAY"] = ":0"
            prefer_x11()
            self.assertEqual(os.environ["PYGLFW_LIBRARY_VARIANT"], "x11")
            os.environ["PYGLFW_LIBRARY_VARIANT"] = "wayland"
            prefer_x11()
            self.assertEqual(os.environ["PYGLFW_LIBRARY_VARIANT"], "wayland")

    def test_timeline_contains_reset_and_final_pose_from_one_rollout(self):
        from robots.conti.timeline import Timeline

        config = dict(get_config(), max_steps=3, energy_reward=2)
        env = make_envs(config)
        self.addCleanup(env.close)
        robot = env.venv.envs[0].unwrapped
        robot.render = Mock(return_value=np.full((12, 16, 3), 70, dtype=np.uint8))
        policy = Mock()
        policy.predict.side_effect = [(np.full(4, value), None) for value in (0., .5, -.5)]
        timeline = Timeline(robot, CASE, .25, config)
        rows, rewards = [], []
        for reward, info in episode(policy, env, CASE, include_reset=True):
            rows.append(info)
            rewards.append(reward)
            timeline.capture(robot, reward, info)
        self.assertEqual(policy.predict.call_count, 3)
        self.assertEqual(robot.render.call_count, 4)
        self.assertEqual([r["steps_passed"] for r in rows], list(range(4)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            timeline.save(path, np.arange(4) * robot.control_timestep,
                          [r["motor_torque_nm"] for r in rows], [r["delta_torque_nm"] for r in rows],
                          [r["distance"] for r in rows])
            html = (path / "timeline.html").read_text()
            trace = json.loads(html.split('type="application/json">')[1].split('</script>')[0])
            self.assertEqual(len(trace["frames"]), 4)
            self.assertEqual(trace["caseId"], 42)
            self.assertEqual(trace["speed"], .25)
            self.assertIn('<details id="rewards"', html)
            self.assertEqual(trace["weights"]["energy_reward"], 2)
            names = trace["reward_names"]
            self.assertEqual(set(names), set(rows[1]["rewards"]))
            self.assertEqual(set(names), set(trace["weights"]))
            self.assertTrue(any(row["rewards"]["energy_reward"] for row in rows[1:]))
            np.testing.assert_array_equal(trace["reward_components"][0], np.zeros(len(names)))
            np.testing.assert_array_equal(trace["reward"], rewards)
            np.testing.assert_array_equal(trace["episode_return"], np.cumsum(rewards))
            for i, row in enumerate(rows[1:], 1):
                self.assertEqual(dict(zip(names, trace["reward_components"][i])), row["rewards"])
                self.assertAlmostEqual(sum(trace["reward_components"][i]), rewards[i])
            np.testing.assert_array_equal(trace["torque_nm"][0], CASE["start_torque"])
            np.testing.assert_array_equal(trace["delta_nm"][0], np.zeros(4))
            np.testing.assert_allclose(np.diff(trace["torque_nm"], axis=0), trace["delta_nm"][1:])
            data = mujoco.MjData(robot.model)
            with np.load(path / "trajectory.npz") as saved:
                for key in ("reward", "reward_components", "episode_return", "reward_names"):
                    np.testing.assert_array_equal(saved[key], trace[key])
                # Restore out of order. Seeking never invokes reset() or predict().
                for step in (3, 0, 2, 1):
                    mujoco.mj_setState(robot.model, data, saved["state"][step], int(saved["state_spec"]))
                    mujoco.mj_forward(robot.model, data)
                    np.testing.assert_array_equal(data.ctrl, trace["torque_nm"][step])
                    error = np.linalg.norm(data.site("tcp").xpos - CASE["target_pos"])
                    self.assertAlmostEqual(error, trace["distance_m"][step])

    def test_same_states_inputs_and_terminal_frame(self):
        config = dict(get_config(), max_steps=4)
        with ExitStack() as stack:
            path = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            train = make_envs(config, training=True, seed=CASE["seed"])
            stack.callback(train.close)
            train.env_method("set_reset_options", CASE)
            train.reset()
            train.save(str(path / "stats"))
            snapshot_xml(config, path / "robot.xml")
            evaluation = make_envs(config, stats=path / "stats")
            replay = make_envs(config, stats=path / "stats", render_mode="human")
            for env in (evaluation, replay):
                stack.callback(env.close)
                self.assertFalse(env.training or env.norm_reward)

            actions = np.random.default_rng(42).uniform(-1, 1, (4, 4)).astype(np.float32)
            def roll(env):
                policy = Mock()
                policy.predict.side_effect = [(a, None) for a in actions]
                count = env.obs_rms["agent"].count
                robot = env.venv.envs[0].unwrapped
                states = []
                for _, info in episode(policy, env, CASE):
                    states.append((robot._get_obs(), info["tcp"]))
                self.assertEqual(robot.steps_passed, 4)
                self.assertEqual(count, env.obs_rms["agent"].count)
                return states, [call.args[0] for call in policy.predict.call_args_list]

            measured, normalized = roll(evaluation)
            rendered, replay_inputs = roll(replay)
            self.assertEqual(len(measured), len(actions))
            for i, action in enumerate(actions):
                _, _, done, infos = train.step(action[None])
                if done[0]:
                    # VecNormalize normalizes terminal_observation with the just-updated
                    # training stats. Compare the raw terminal TCP independently.
                    self.assertEqual(i, len(actions) - 1)
                else:
                    for key, raw in train.get_original_obs().items():
                        np.testing.assert_array_equal(raw[0], measured[i][0][key])
                np.testing.assert_array_equal(measured[i][1], infos[0]["tcp"])
                np.testing.assert_array_equal(rendered[i][1], infos[0]["tcp"])
                for key in normalized[i]:
                    np.testing.assert_array_equal(normalized[i][key], replay_inputs[i][key])
                    np.testing.assert_array_equal(measured[i][0][key], rendered[i][0][key])

    def test_selection_is_by_id_not_offset(self):
        suite = {"cases": [{"case_id": 99}, CASE, {"case_id": 0}]}
        self.assertEqual(select_cases(suite, case_id=42), [CASE])
        self.assertEqual(select_cases(suite, limit=1), [{"case_id": 99}])
        self.assertEqual(select_cases(suite, case_id=0), [{"case_id": 0}])
        with self.assertRaises(ValueError):
            select_cases(suite, case_id=1)
        with self.assertRaises(ValueError):
            select_cases(suite, case_id=42, limit=1)

    def test_radius_error_and_module_peaks_include_terminal_step(self):
        config = dict(get_config(), max_steps=3)
        case = dict(CASE, start_tcp_m=[0., 0., .6], start_torque=[0.] * 4)
        actions = [np.array([1., 1., -1., -1.]), -np.ones(4), np.zeros(4)]
        policy = Mock()
        policy.predict.side_effect = [(a, None) for a in actions]
        with ExitStack() as stack:
            env = make_envs(config)
            stack.callback(env.close)
            row = evaluate_case(policy, env, case, config)
        with RobotWorldEnv(config) as robot:
            robot.reset(seed=case["seed"], options=case)
            frames = [robot.step(action)[-1] for action in actions]
        self.assertAlmostEqual(row["upper_saturation_fraction"], 1 / 3)
        self.assertAlmostEqual(row["target_radius_m"], np.linalg.norm(case["target_pos"]))
        self.assertAlmostEqual(row["final_radial_error_m"],
                               np.linalg.norm(frames[-1]["tcp"]) - row["target_radius_m"])
        self.assertAlmostEqual(row["first_step_drift_m"],
                               np.linalg.norm(frames[0]["tcp"] - case["start_tcp_m"]))
        expected = np.max([f["module_angles_deg"] for f in frames], axis=0)
        np.testing.assert_array_equal([row[f"peak_module_{i}_deg"] for i in range(1, 7)], expected)

    def test_bending_at_reset_is_separate_from_crossing_during_control(self):
        config = dict(get_config(), arm_profile="test", max_steps=1, bending_limit_deg=45.)
        step = dict(steps_passed=1, distance=.2, motor_torque_nm=np.zeros(4), delta_torque_nm=np.zeros(4),
                    module_angles_deg=np.array([46., 0.]), floor_crash=False, reached_target=False,
                    energy=0., is_success=False, settling_time_s=.4, tcp=np.array([0., .1, .2]),
                    truncated_distance=False, **{"TimeLimit.truncated": True})
        rows = []
        for angle in (50., 45., 20.):
            reset = dict(steps_passed=0, module_angles_deg=np.array([angle, 0.]))
            with patch("robots.conti.testing.episode", return_value=[(0., reset), (2., step)]):
                row = evaluate_case(None, None, CASE, config)
            self.assertEqual(row["return"], 2.)
            self.assertEqual(row["reset_max_bend_deg"], angle)
            self.assertEqual(row["over_limit_at_reset"], angle > 45.)
            self.assertEqual(row["crossed_limit_from_within"], angle <= 45.)
            rows.append(row)
        self.assertEqual(bending_counts([*rows, {"reset_failure": "timeout"}]),
                         dict(measured_episodes=3, over_limit_at_reset=1, crossed_limit_from_within=2))

    def test_sampling_groups_separate_geometry_from_minimum_distance(self):
        cases = [
            dict(CASE, case_id=1, start_tcp_m=[-.4, 0, .3], target_pos=[.4, 0, .3]),
            dict(CASE, case_id=2, start_tcp_m=[.4, 0, .3], target_pos=[.4, 0, .2]),
            dict(CASE, case_id=3, start_tcp_m=[-.4, 0, .3], target_pos=[.4, 0, .4]),
        ]
        with patch("robots.conti.testing.episode", side_effect=ResetError("timeout")):
            rows = [evaluate_case(None, None, case, get_config()) for case in cases]
        self.assertEqual([r["sampling_group"] for r in rows],
                         ["training_geometry", "short_start_distance", "outside_sector"])
        suite = {"version": 2, "seed": 1, "cases": cases}
        summary = summarize(rows, suite, __file__, Path(__file__))
        self.assertEqual(sum(r["cases"] for r in summary["sampling_groups"].values()), 3)
        self.assertEqual(summary["sampling_groups"]["outside_sector"]["success_rate"], 0)

    def test_failed_start_and_unreachable_case_are_separate(self):
        with patch("robots.conti.testing.episode", side_effect=ResetError("timeout")):
            failed = evaluate_case(None, None, CASE, get_config())
        self.assertEqual(failed["reset_failure"], "timeout")
        self.assertFalse(passed(failed))
        negative = dict(failed, negative_test=True, reset_failure="", case_id=20)
        self.assertTrue(passed(negative))
        self.assertFalse(passed(dict(negative, success=True)))
        self.assertFalse(passed(dict(negative, floor_collision=True)))
        suite = {"version": 2, "kind": "diagnostic", "seed": 1, "cases": [CASE, {"case_id": 20}]}
        result = summarize([failed, negative], suite, __file__, Path(__file__))
        self.assertEqual(result["cases"], 1)
        self.assertEqual(result["reset_failures"], 1)
        self.assertEqual(result["success_rate"], 0)
        self.assertEqual(result["negative_passed"], 1)
        self.assertFalse(result["benchmark_complete"])
        self.assertIsNone(result["average_final_distance_m"])

    def test_invalid_stats_and_nonfinite_observations(self):
        with self.assertRaisesRegex(ValueError, "frozen"):
            make_envs(get_config(), training=True, stats="anything")
        env = make_envs(dict(get_config(), max_steps=1))
        self.addCleanup(env.close)
        model = Mock()
        model.predict.return_value = (np.zeros(4, dtype=np.float32), None)
        with patch.object(env.venv.envs[0], "step", return_value=(
                {"agent": np.array([np.nan])}, 1, True, False, {})):
            with self.assertRaisesRegex(FloatingPointError, "observation"):
                list(episode(model, env, CASE))
