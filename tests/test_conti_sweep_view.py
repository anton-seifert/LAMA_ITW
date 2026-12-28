"""Legacy and V3.5 viewer path compatibility."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from robots.conti import sweep_view


class SweepViewTests(unittest.TestCase):
    def test_workspace_folder_uses_adjacent_recording_pointer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            workspace_dir = root / "workspace"
            raw = root / "recording"
            workspace_dir.mkdir()
            raw.mkdir()
            (workspace_dir / "workspace.json").write_text("{}")
            (workspace_dir / "recording.txt").write_text(str(raw))
            (raw / "sweep.json").write_text(json.dumps({"radius_m": .5, "physics": {}}))
            (raw / "robot.xml").write_text("<mujoco/>")
            self.assertEqual(sweep_view.recording(workspace_dir), raw)

    def test_legacy_default_can_find_arm_v2_without_a_workspace_pointer(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            arm_v2 = project / "logs/conti/arm-v2"
            arm_v2.mkdir(parents=True)
            (arm_v2 / "robot.xml").write_text("<mujoco/>")
            (arm_v2 / "sweep.json").write_text(json.dumps({"radius_m": .5, "physics": {}}))
            (arm_v2 / "full45.npz").write_bytes(b"trace")
            with patch("robots.conti.workspace_pipeline.last_map", side_effect=ValueError("none")), \
                 patch("shared.paths.project_path", return_value=project):
                self.assertEqual(sweep_view.recording(trace_name="full45"), arm_v2)

    def test_explicit_folder_does_not_fall_back_and_names_are_safe(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "sweep.json").write_text(json.dumps({"radius_m": .5, "physics": {}}))
            with patch("shared.paths.project_path", side_effect=AssertionError("fallback must not run")):
                with self.assertRaisesRegex(ValueError, "Keine Spur"):
                    sweep_view._trace(folder, "full45", allow_legacy_fallback=False)
                with self.assertRaisesRegex(ValueError, "Spurnamen"):
                    sweep_view._trace(folder, "../full45", allow_legacy_fallback=False)

    def test_trace_name_cannot_escape_folder(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "Spurnamen"):
                sweep_view._trace(Path(temp), "../outside", allow_legacy_fallback=False)

    def test_map_action_opens_the_cached_html_path(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "workspace.json"
            path.write_text("{}")
            card = path.with_name("map.html")
            card.write_text("<!doctype html>")
            with patch("robots.conti.workspace_pipeline.last_map", return_value=path), \
                 patch("webbrowser.open", return_value=True) as opened:
                result = sweep_view._show_map()
            self.assertEqual(result, card)
            opened.assert_called_once_with(card.resolve().as_uri())


if __name__ == "__main__":
    unittest.main()

