"""Shortcut selection, one-shot speed and watched evaluation without the holdout."""

import argparse
from contextlib import nullcontext, redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from robots.conti import shortcuts, testing
from robots.conti.config_baseline import get_config
from robots.conti.replay import ViewerPlayback
from robots.conti.runtime import make_envs, record_checkpoint
from robots.conti.test_set import physics_signature


class ShortcutTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(shortcuts, "session_folder", return_value=self.root / "state"))
        self.enterContext(patch.dict(os.environ, DISPLAY=":test"))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def invoke(self, *args):
        with patch.object(sys, "argv", list(args)):
            shortcuts.cli()

    def test_speed_shorthand_and_bad_values(self):
        for text, value in [("05", .5), ("025", .25), ("0.5", .5), ("0,5", .5), ("2", 2.)]:
            self.assertEqual(shortcuts.parse_speed(text), value)
        for text in ("0", "00", "-1", "nan", "inf", "no"):
            with self.assertRaises(argparse.ArgumentTypeError):
                shortcuts.parse_speed(text)

    def test_selection_persists_but_speed_override_is_local(self):
        model = self.root / "best_model.zip"
        with patch.object(shortcuts, "select_run", return_value=model) as select, \
                patch.object(shortcuts, "run_cases") as run:
            self.invoke("RR")
            self.invoke("speed", "05")
            self.invoke("dia", "12", "025")
            run.assert_called_with("dia", model, .25, 12)
            self.invoke("diagnostics")
            run.assert_called_with("diagnostics", model, .5, None)
            self.invoke("tests", "05")
            run.assert_called_with("tests", model, .5, None)
            self.invoke("score")
            run.assert_called_with("score", model, None, None)
            select.assert_called_once_with(None)
            for args in (("dia", "0"), ("dia", "21"), ("tests", "-1"), ("score", "05")):
                with self.assertRaises(SystemExit):
                    self.invoke(*args)
            self.assertEqual(run.call_count, 4)

    def test_latest_skips_missing_or_mismatched_checkpoint_and_keeps_explicit_choice(self):
        import pickle
        config = dict(get_config(), output_root=self.root, checkpoint_checksums=True)
        for i in range(1, 5):
            folder = self.root / f"20261224-12000{i}" / "checkpoint"
            folder.mkdir(parents=True)
            if i == 4:
                continue
            (folder / "config.pkl").write_bytes(pickle.dumps(config))
            for name in ("best_model.zip", "vec_normalize.pkl", "robot.xml"):
                (folder / name).write_bytes(b"fixture")
            record_checkpoint(folder)
            if i == 3:
                (folder / "robot.xml").write_bytes(b"changed")
        with patch("robots.conti.settings.get_config", return_value=config):
            self.assertEqual(shortcuts.select_run().parents[1].name, "20261224-120002")
            self.invoke("rr", "20261224-120001")
            with self.assertRaises(SystemExit):
                self.invoke("rr", "20261224-120003")
            self.assertIn("120001", (self.root / "state/run").read_text())

    def test_single_diagnostic_opens_case_timeline_using_saved_config(self):
        case = {"case_id": 12}
        with patch("robots.conti.runtime.load_checkpoint_config", return_value={"archived": True}), \
                patch("robots.conti.diagnostics.generate_diagnostics", return_value={"cases": [case]}) as generate, \
                patch("robots.conti.replay.replay", return_value=self.root) as replay, \
                patch("webbrowser.open_new_tab") as browser:
            shortcuts.run_cases("dia", "saved.zip", .5, 12)
            generate.assert_called_once_with({"archived": True})
            replay.assert_called_once_with("saved.zip", case=case, mode="timeline", speed=.5)
            browser.assert_called_once_with((self.root / "timeline.html").as_uri())

    def test_watch_and_score_match_and_closing_discards_incomplete_case(self):
        config = dict(get_config(), max_steps=2)
        cases = [{"case_id": i, "seed": 1, "start_torque": [0.] * 4,
                  "target_pos": [.15, .16, .43]} for i in range(2)]
        path = self.root / "cases.json"
        path.write_text(json.dumps({"cases": cases, "seed": 1, "version": 2,
                                    "physics": physics_signature(config)}))
        model = self.root / "checkpoint/best_model.zip"
        model.parent.mkdir()
        model.touch()
        policy = Mock()
        policy.predict.return_value = (np.zeros(4), None)
        env = make_envs(config)
        self.addCleanup(env.close)
        screen = MagicMock()
        with patch.object(testing, "load_checkpoint_config", return_value=config), \
                patch.object(testing, "open_policy", return_value=nullcontext((policy, env))), \
                patch("robots.conti.env.require_display"), \
                patch("robots.conti.env.viewer.launch_passive", return_value=screen) as launch:
            def evaluate(speed):
                return testing.test(trained_model_path=model, cases_path=path, viewer_speed=speed)
            plain = evaluate(None)
            launch.assert_not_called()
            watched = evaluate(2.)
            launch.assert_called_once()
            self.assertEqual(screen.sync.call_count, 6)
            self.assertEqual(screen.set_texts.call_count, 2)
            self.assertEqual((Path(plain["report_dir"]) / "episodes.csv").read_bytes(),
                             (Path(watched["report_dir"]) / "episodes.csv").read_bytes())
            screen.is_running.side_effect = lambda: screen.sync.call_count < 10
            partial = evaluate(2.)
            self.assertFalse(partial["benchmark_complete"])
            self.assertEqual(partial["cases"], 1)
            saved = json.loads((Path(partial["report_dir"]) / "cases.json").read_text())
            self.assertEqual(saved["cases"], cases[:1])
            self.assertIsNone(evaluate(2.))

    def test_pacing_subtracts_elapsed_time(self):
        robot = Mock(control_timestep=.01, viewer=None)
        with patch("robots.conti.replay.time") as clock:
            clock.monotonic.side_effect = [0., 0., .004, .02]
            playback = ViewerPlayback(robot, .5)
            playback.show(0)
            playback.show(1)
            clock.sleep.assert_called_once_with(.016)
