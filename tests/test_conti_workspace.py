"""Contracts for the arm workspace, disjoint holdouts and model selection."""
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np

from robots.conti.arm import arm_config
from robots.conti.config_baseline import get_config
from robots.conti.env import RobotWorldEnv
from robots.conti.selection import rank, VoxelValidation
from robots.conti.sweep import commands, rotate
from robots.conti.test_set import load_cases
from robots.conti.voxels import grid, mark, partition, proportional_partition
from robots.conti.workspace import attach, cases, final_suite


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        self.path = Path(__file__).resolve().parents[1] / "robots/conti/workspace_v1.json"
        self.ref = self.path.with_name("arm_reference.json")
        self.cfg = arm_config(get_config(), self.root / "robot.xml", parameters=self.ref)
        self.work = attach(self.cfg, self.path)

    def test_sweep_has_intermediate_values_high_preload_and_equal_rotated_pair_sums(self):
        c = commands("drive1", .01)
        self.assertTrue(np.all((c >= 0) & (c <= .01)))
        self.assertGreater(len(np.unique(c[(c[:, 1:] == .01).all(axis=1), 0])), 120)
        r0, r45 = commands("angle0"), commands("angle45")
        np.testing.assert_allclose(r0.sum(axis=1), r45.sum(axis=1), atol=1e-14)
        np.testing.assert_allclose(rotate([[1., 0, 3]], 90), [[0., 1., 3.]], atol=1e-14)
        angles = commands("arc")
        self.assertTrue((angles[:, 1] > angles[:, 0]).any())
        self.assertEqual(angles.shape, commands("reference").shape)

    def test_hemisphere_grid_tracks_transitions_and_excludes_lower_half(self):
        hemisphere, offset = grid(.5, .01)
        visited = np.zeros_like(hemisphere)
        path = np.array([[0, 0, .5], [-.001, 0, .45], [0, -.01, -.01], [.5, .1, 0]])
        self.assertEqual(mark(visited, offset, path, .01, .5), 2)
        self.assertEqual(visited.sum(), 2)
        self.assertFalse((visited & ~hemisphere).any())

    def test_splits_are_disjoint_connected_and_reproducible(self):
        splits = self.work["splits"]
        cells = [tuple(c) for group in splits.values() for c in group]
        self.assertEqual(len(set(cells)), self.work["occupied"])
        self.assertEqual(len(cells), self.work["occupied"])
        rebuilt = partition(cells, self.work["seed"], self.work["region_size"])
        self.assertEqual(json.loads(json.dumps(rebuilt)), splits)
        for key in ("test", "fixed", "random", "extended"):
            for group in np.array_split(splits[key], 4):
                reached = {0}
                for _ in group:
                    reached |= {i for i, v in enumerate(group) if
                                any(np.abs(v - group[j]).sum() == 1 for j in reached)}
                self.assertEqual(len(reached), 15)

    def test_compact_quadrant_retries_a_fragmented_first_placement(self):
        cells = [[x, y, 0] for x in range(-5, 5) for y in range(-5, 5)]
        split, sizes = proportional_partition(cells, 9)
        self.assertEqual(sizes, [5])
        self.assertEqual(len(split["train"]), 20)
        self.assertEqual(split, proportional_partition(cells, 9)[0])

    def test_cases_never_leave_their_split_and_visit_cells_evenly(self):
        for split, n in (("fixed", 20), ("random", 20), ("extended", 100), ("test", 500)):
            panel = cases(self.work, split, n, 1031)
            self.assertEqual(len(panel), n)
            self.assertEqual(panel, cases(self.work, split, n, 1031))
            counter = Counter()
            for item in panel:
                p = np.array(item["target_pos"])
                cell = np.floor(p/.01).astype(int).tolist()
                self.assertEqual(cell, item["voxel"])
                self.assertIn(cell, self.work["splits"][split])
                self.assertGreater(np.linalg.norm(p-item["start_tcp_m"]), .055)
                self.assertLessEqual(np.linalg.norm(p), .5)
                counter[tuple(cell)] += 1
            self.assertLessEqual(max(counter.values())-min(counter.values()), 1)
            self.assertEqual(len(counter), min(n, 60))

    def test_training_targets_cycle_before_repeat_and_replay_overrides_them(self):
        with RobotWorldEnv(self.cfg) as env:
            # Exercise the actual target-selection path without repeating 672 physical resets.
            with patch.object(env, "_reset_robot"):
                goals = [env.reset(seed=42 if i == 0 else None)[0]["target"]
                         for i in range(len(self.cfg["training_voxels"]))]
                cells = np.floor(np.array(goals)/.01).astype(int)
                self.assertCountEqual(cells.tolist(), self.cfg["training_voxels"])
                np.testing.assert_equal(env.reset(seed=42)[0]["target"], goals[0])
                out = env.reset(options={"start_torque": [0]*4, "target_pos": [0, 0, .43]})[0]
                np.testing.assert_equal(out["target"], [0, 0, .43])

    def test_three_validation_windows_cover_every_rotating_cell_once(self):
        windows = [cases(self.work, "random", 20, 1000 * (i + 1), round_index=i) for i in range(6)]
        for start in (0, 3):
            cells = [row["voxel"] for window in windows[start:start+3] for row in window]
            self.assertCountEqual(cells, self.work["splits"]["random"])
        self.assertNotEqual(windows[0], windows[3])

    def test_workspace_guards_model_and_supports_dual_imu(self):
        dual = arm_config(get_config(), self.root / "dual.xml", imu_boundary=3, parameters=self.ref)
        attach(dual, self.path)
        self.assertEqual(self.cfg["workspace_sha256"], dual["workspace_sha256"])
        bad = dict(self.cfg, max_control_torque_nm=.02)
        with self.assertRaises(ValueError):
            attach(bad, self.path)
        suite = final_suite(self.cfg, self.work)
        path = self.root / "test_cases.json"
        path.write_text(json.dumps(suite))
        self.assertEqual(load_cases(config=self.cfg), suite)
        with self.assertRaisesRegex(ValueError, "splits"):
            load_cases(config=dict(self.cfg, workspace_sha256="changed"))

    def test_validation_rotates_half_only_and_logs_both_rates(self):
        self.assertEqual((self.cfg["eval_freq"],self.cfg["n_eval_episodes"]), (30000, 40))
        run = Mock(disabled=False)
        cb = VoxelValidation(Mock(), self.cfg, self.work, self.root / "checkpoint", run)
        cb.model = Mock()
        fake_rows = [dict(success=True, steps=4, reset_failure="", final_distance_m=.01, **{"return": 1.})]*20
        failed = [dict(fake_rows[0], success=False, **{"return": 1000.})]*20
        self.assertGreater(rank(fake_rows), rank(failed))
        with patch("robots.conti.selection.sync_envs_normalization"), patch.object(cb, "save_candidate"), \
                patch.object(cb, "refresh"), patch("robots.conti.selection.evaluate",
                side_effect=[fake_rows, failed]*2) as evaluate:
            cb.validate()
            cb.validate()
        panels = [c.args[3] for c in evaluate.call_args_list]
        self.assertEqual([len(p) for p in panels], [20]*4)
        self.assertEqual(panels[0], panels[2])
        self.assertNotEqual(panels[1], panels[3])
        self.assertEqual(run.log.call_args.args[0]["validation/success_rate"], .5)
        self.assertEqual(run.log.call_args.args[0]["validation/fixed_success_rate"], 1.)
        self.assertEqual(run.log.call_args.args[0]["validation/random_success_rate"], 0.)

    def test_three_candidates_share_extended_panel_and_winner_uses_matching_pair(self):
        run = Mock(disabled=False)
        cb = VoxelValidation(Mock(), self.cfg, self.work, self.root / "checkpoint", run)
        cb.top = [((), step, self.root / str(step)) for step in (30, 60, 90)]
        def result(successes):
            return [dict(success=i < successes, steps=20, reset_failure="", final_distance_m=.05)
                    for i in range(100)]

        with patch.object(cb, "refresh"), patch("robots.conti.selection.load_checkpoint_config"), \
                patch("robots.conti.selection.open_policy", return_value=nullcontext((Mock(), Mock()))), \
                patch("robots.conti.selection.evaluate", side_effect=[result(42), result(58), result(51)]) as ev, \
                patch("robots.conti.selection.promote") as promote:
            cb._on_training_end()
        panels = [c.args[3] for c in ev.call_args_list]
        self.assertEqual([len(p) for p in panels], [100, 100, 100])
        self.assertEqual(panels, [panels[0]] * 3)
        for case in panels[0]:
            self.assertIn(case["voxel"], self.work["splits"]["extended"])
            self.assertNotIn(case["voxel"], self.work["splits"]["test"])
        promote.assert_called_once_with(self.root / "60", cb.checkpoint)
        report = json.loads((cb.directory / "selection.json").read_text())
        self.assertEqual(report["selected_transitions"], 60)
        run.summary.update.assert_called_once_with({"selection/success_rate": .58, "selection/transitions": 60})


if __name__ == "__main__":
    unittest.main()
