"""Contracts for exact, disjoint workspace split artifacts and selection."""

from collections import Counter
from contextlib import nullcontext
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robots.conti import arm_workspace, selection, workspace, workspace_artifact, workspace_validation
from robots.conti.arm import arm_config
from robots.conti.config_baseline import get_config
from robots.conti.env import RobotWorldEnv
from robots.conti.test_set import load_cases


ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "robots/conti/workspace_v1.json"


def reseal(document):
    document["split_id"] = hashlib.sha256(workspace_validation.canonical_bytes(document)).hexdigest()
    return document


class WorkspaceValidationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = arm_config(get_config(), self.root / "robot.xml",
                              parameters=ROOT / "robots/conti/arm_reference.json")
        self.work = workspace.attach(self.cfg, LEGACY)
        self.legacy = self.work["_legacy_split"]
        self.split = workspace_validation.from_legacy(self.work, self.legacy)

    def derived_workspace(self):
        measured = [[x, y, 20] for x in range(-10, 10) for y in range(-10, 10)]
        hull = [[10, y, 20] for y in range(-2, 2)]
        physics = workspace.mechanical_signature(self.cfg)
        source = {"run_id": "v35-test", "name": "burst", "model_sha256": physics["effective_xml_sha256"],
                  "manifest_sha256": "a" * 64, "trace_sha256": "b" * 64}
        return workspace_artifact.create(
            physics=physics, radius_m=.5, edge_m=.01, cells=measured, sample_count=100,
            starts=self.work["starts"]["poses"], goal_distance_m=self.cfg["goal_distance"],
            total_cells=10000, growth={}, sweep_version=3, hull_cells=hull,
            derivation={"method": "test-hull", "source_runs": [source],
                        "length_reference": {"length_mm": 500,
                                             "basis": "qpos_spring_zero_gravity"}})

    def test_legacy_split_is_preserved_in_a_separate_exact_sidecar(self):
        self.assertNotIn("splits", workspace_artifact.document(self.work))
        self.assertEqual(self.split["method"], "preserved_legacy_v1")
        self.assertEqual(self.split["workspace_id"], self.work["workspace_id"])
        self.assertEqual(self.split["source_legacy_workspace_sha256"], self.legacy["workspace_sha256"])
        self.assertEqual(self.split["splits"], self.legacy["splits"])
        self.assertEqual(sum(self.split["counts"].values()), len(self.work["occupancy"]["measured_cells"]))

    def test_generated_sidecar_is_deterministic_disjoint_and_complete(self):
        work = workspace_artifact.document(self.work)
        first = workspace_validation.create(work, seed=613, region_size=15)
        second = workspace_validation.create(work, seed=613, region_size=15)
        self.assertEqual(first, second)
        self.assertEqual(first["workspace_id"], work["workspace_id"])
        groups = first["splits"]
        cells = [tuple(cell) for name in workspace_validation.SPLIT_NAMES for cell in groups[name]]
        self.assertEqual(len(cells), len(set(cells)))
        self.assertEqual(set(cells), {tuple(cell) for cell in work["occupancy"]["measured_cells"]})
        self.assertEqual(first["counts"], {name: len(groups[name]) for name in groups})
        self.assertEqual(first["method"], "connected_quadrant_fields_v1")

    def test_new_validation_split_covers_final_workspace_cells_not_only_direct_measurements(self):
        work = self.derived_workspace()
        direct = {tuple(cell) for cell in work["occupancy"]["measured_cells"]}
        final = {tuple(cell) for cell in workspace_artifact.workspace_cells(work)}
        self.assertEqual(len(final - direct), 4)
        first = workspace_validation.create(work, seed=613, holdout_share=.25)
        second = workspace_validation.create(work, seed=613, holdout_share=.25)
        self.assertEqual(first, second)
        split_cells = {tuple(cell) for name in workspace_validation.SPLIT_NAMES
                       for cell in first["splits"][name]}
        self.assertEqual(split_cells, final)
        self.assertTrue(final - direct <= split_cells)
        self.assertEqual(sum(first["counts"].values()), len(final))

    def test_validation_resolver_uses_workspace_pipeline_and_attaches_final_layer(self):
        work = self.derived_workspace()
        config = arm_config(get_config(), self.root / "v35-resolve.xml",
                            parameters=ROOT / "robots/conti/arm_reference.json")
        cache = self.root / "v35-cache"
        with patch("robots.conti.workspace_pipeline.resolve", return_value=work) as resolve, \
             patch("robots.conti.arm_workspace.resolve", side_effect=AssertionError("old resolver bypassed")):
            loaded, split = workspace_validation.resolve(config, root=cache, seed=613)
        resolve.assert_called_once()
        self.assertEqual(loaded["workspace_id"], work["workspace_id"])
        self.assertEqual(set(map(tuple, config["training_voxels"])),
                         set(map(tuple, split["splits"]["train"])))
        self.assertEqual(sum(split["counts"].values()), len(workspace_artifact.workspace_cells(work)))
        self.assertTrue(list((cache / "splits").glob("*.json")))

    def test_loader_rejects_wrong_workspace_raster_overlap_and_bad_checksum(self):
        split = copy.deepcopy(self.split)
        wrong = copy.deepcopy(split)
        wrong["workspace_id"] = "0" * 64
        reseal(wrong)
        with self.assertRaisesRegex(ValueError, "different measured workspace"):
            workspace_validation.validate(wrong, self.work)

        wrong = copy.deepcopy(split)
        wrong["grid"]["edge_m"] *= 2
        reseal(wrong)
        with self.assertRaisesRegex(ValueError, "raster identity"):
            workspace_validation.validate(wrong, self.work)

        overlap = copy.deepcopy(split)
        overlap["splits"]["test"][0] = list(overlap["splits"]["train"][0])
        reseal(overlap)
        with self.assertRaisesRegex(ValueError, "overlap"):
            workspace_validation.validate(overlap, self.work)

        changed = copy.deepcopy(split)
        changed["seed"] += 1
        with self.assertRaisesRegex(ValueError, "checksum"):
            workspace_validation.validate(changed, self.work)

    def test_attach_and_exact_loader_use_the_artifact_without_resweeping(self):
        config = arm_config(get_config(), self.root / "load.xml",
                            parameters=ROOT / "robots/conti/arm_reference.json")
        cache = self.root / "workspace-cache"
        with patch.object(arm_workspace.sweep, "scan", side_effect=AssertionError("unexpected resweep")), \
             patch.object(workspace, "measure_starts", side_effect=AssertionError("unexpected start measurement")), \
             patch.object(arm_workspace.voxels, "build", side_effect=AssertionError("unexpected voxel build")):
            work, split = workspace_validation.resolve(config, exact=LEGACY, root=cache, workers=1)
            loaded_work, loaded_split = workspace_validation.resolve(
                config, exact=LEGACY, root=cache, workers=1)
        self.assertEqual(work["workspace_id"], loaded_work["workspace_id"])
        self.assertEqual(split["split_id"], loaded_split["split_id"])
        self.assertEqual(config["workspace_id"], work["workspace_id"])
        self.assertEqual(config["workspace_split_id"], split["split_id"])
        self.assertEqual(config["training_voxels"], split["splits"]["train"])
        self.assertTrue(list((cache / "splits").glob("*.json")))

    def test_persisted_legacy_workspace_recovers_its_original_split_after_cache_hit(self):
        artifact_dir = self.root / "prepared"
        artifact_dir.mkdir()
        artifact_path = artifact_dir / "workspace.json"
        workspace_artifact.write(artifact_path, self.work)
        config = arm_config(get_config(), self.root / "cache-load.xml",
                            parameters=ROOT / "robots/conti/arm_reference.json")
        cache = self.root / "cache-after-prepare"
        with patch.object(arm_workspace.sweep, "scan", side_effect=AssertionError("unexpected resweep")), \
             patch.object(workspace, "measure_starts", side_effect=AssertionError("unexpected start measurement")), \
             patch.object(arm_workspace.voxels, "build", side_effect=AssertionError("unexpected voxel build")):
            loaded, split = workspace_validation.resolve(config, exact=artifact_path, root=cache, workers=1)
        self.assertEqual(loaded["occupancy"]["provenance"]["kind"], "legacy_measured_grid")
        self.assertEqual(split["method"], "preserved_legacy_v1")
        self.assertEqual(split["source_legacy_workspace_sha256"], self.legacy["workspace_sha256"])

    def test_adjacent_sidecar_wins_without_polluting_default_cache_key(self):
        artifact_dir = self.root / "explicit-checkpoint"
        artifact_dir.mkdir()
        artifact_path = artifact_dir / "workspace.json"
        workspace_artifact.write(artifact_path, self.work)
        exact_sidecar = workspace_validation.create(workspace_artifact.document(self.work),
                                                    seed=777, holdout_share=.35)
        workspace_validation.write(artifact_dir / "workspace_splits.json", exact_sidecar, self.work)
        cache = self.root / "split-cache"
        cache_path = workspace_validation._sidecar_path(cache, self.work, seed=613,
                                                        holdout_share=.25, region_size=None)
        cached_split = workspace_validation.create(workspace_artifact.document(self.work), seed=613,
                                                   holdout_share=.25)
        workspace_validation.write(cache_path, cached_split, self.work)
        config = arm_config(get_config(), self.root / "explicit.xml",
                            parameters=ROOT / "robots/conti/arm_reference.json")
        loaded, selected = workspace_validation.resolve(config, exact=artifact_path, root=cache, workers=1)
        self.assertEqual(loaded["workspace_id"], self.work["workspace_id"])
        self.assertEqual(selected["split_id"], exact_sidecar["split_id"])
        self.assertEqual(workspace_validation.load(cache_path, loaded)["split_id"], cached_split["split_id"])

    def test_default_options_preserve_legacy_split_even_with_observed_share_rounding(self):
        legacy = dict(self.legacy, holdout_share=.247)
        self.assertTrue(workspace_validation._legacy_matches_options(
            legacy, seed=613, holdout_share=.25, region_size=None))
        self.assertFalse(workspace_validation._legacy_matches_options(
            legacy, seed=613, holdout_share=.25, region_size=None, holdout_explicit=True))

    def test_cache_entry_with_wrong_request_key_is_not_used_for_explicit_options(self):
        cache = self.root / "stale-split-cache"
        default_path = workspace_validation._sidecar_path(cache, self.work, seed=613,
                                                          holdout_share=.25, region_size=None)
        stale = workspace_validation.create(workspace_artifact.document(self.work),
                                            seed=777, holdout_share=.35)
        workspace_validation.write(default_path, stale, self.work)
        config = arm_config(get_config(), self.root / "stale-cache.xml",
                            parameters=ROOT / "robots/conti/arm_reference.json")
        loaded, selected = workspace_validation.resolve(
            config, exact=LEGACY, root=cache, holdout_share=.25,
            split_options_explicit=True, holdout_explicit=True, workers=1)
        self.assertEqual(loaded["workspace_id"], self.work["workspace_id"])
        self.assertEqual(selected["method"], "preserved_legacy_v1")
        self.assertEqual(selected["seed"], self.legacy["seed"])
        self.assertNotEqual(selected["split_id"], stale["split_id"])

    def test_explicit_split_options_reject_conflicting_adjacent_sidecar(self):
        artifact_dir = self.root / "conflicting-checkpoint"
        artifact_dir.mkdir()
        artifact_path = artifact_dir / "workspace.json"
        workspace_artifact.write(artifact_path, self.work)
        workspace_validation.write(artifact_dir / "workspace_splits.json", self.split, self.work)
        config = arm_config(get_config(), self.root / "conflicting.xml",
                            parameters=ROOT / "robots/conti/arm_reference.json")
        with self.assertRaisesRegex(ValueError, "conflicts with the requested seed, holdout share, or region size"):
            workspace_validation.resolve(config, exact=artifact_path, root=self.root / "conflict-cache",
                                         holdout_share=.4, split_options_explicit=True,
                                         holdout_explicit=True, workers=1)

    def test_training_targets_cycle_over_only_the_training_split(self):
        workspace_validation.attach(self.cfg, self.work, self.split)
        with RobotWorldEnv(self.cfg) as env:
            with patch.object(env, "_reset_robot"):
                goals = [env.reset(seed=42 if i == 0 else None)[0]["target"]
                         for i in range(len(self.cfg["training_voxels"]))]
                cells = np.floor(np.asarray(goals) / self.cfg["voxel_edge_m"]).astype(int)
                self.assertCountEqual(cells.tolist(), self.cfg["training_voxels"])
                np.testing.assert_equal(env.reset(seed=42)[0]["target"], goals[0])
                explicit = env.reset(options={"start_torque": [0] * 4, "target_pos": [0, 0, .43]})[0]
                np.testing.assert_equal(explicit["target"], [0, 0, .43])

    def test_random_validation_cycles_and_test_cases_stay_disjoint(self):
        windows = [workspace_validation.cases(self.work, self.split, "random", 20,
                                              1000 * (index + 1), round_index=index)
                   for index in range(6)]
        for start in (0, 3):
            cells = [row["voxel"] for window in windows[start:start + 3] for row in window]
            self.assertCountEqual(cells, self.split["splits"]["random"])
        self.assertNotEqual(windows[0], windows[3])
        panel = workspace_validation.cases(self.work, self.split, "test", 100, 991)
        for row in panel:
            self.assertIn(row["voxel"], self.split["splits"]["test"])
            for other in ("train", "fixed", "random", "extended"):
                self.assertNotIn(row["voxel"], self.split["splits"][other])
            target = np.asarray(row["target_pos"])
            cell = np.floor(target / self.work["grid"]["edge_m"]).astype(int).tolist()
            self.assertEqual(cell, row["voxel"])
            self.assertGreater(np.linalg.norm(target - row["start_tcp_m"]),
                               self.work["model"]["goal_distance_m"] + .005)

    def test_test_suite_references_exact_workspace_and_split(self):
        workspace_validation.attach(self.cfg, self.work, self.split)
        suite = workspace_validation.final_suite(self.cfg, self.work, self.split)
        self.assertEqual(suite["version"], 3)
        self.assertEqual(suite["workspace_id"], self.work["workspace_id"])
        self.assertEqual(suite["workspace_split_id"], self.split["split_id"])
        path = self.root / "test_cases.json"
        path.write_text(json.dumps(suite))
        self.assertEqual(load_cases(path, self.cfg), suite)
        with self.assertRaisesRegex(ValueError, "different workspace or split"):
            load_cases(path, dict(self.cfg, workspace_split_id="changed"))

    def test_selection_ranks_success_and_uses_disjoint_panels(self):
        config = dict(self.cfg, n_eval_episodes=40, extended_cases=100)
        run = Mock(disabled=False)
        callback = selection.VoxelValidation(Mock(), config, self.work, self.split,
                                             self.root / "checkpoint", run)
        callback.model = Mock()
        good = [dict(success=True, steps=4, reset_failure="", final_distance_m=.01, **{"return": 1.})] * 20
        bad = [dict(good[0], success=False, **{"return": 1000.})] * 20
        self.assertGreater(selection.rank(good), selection.rank(bad))
        with patch("robots.conti.selection.sync_envs_normalization"), \
             patch.object(callback, "save_candidate"), patch.object(callback, "refresh"), \
             patch("robots.conti.selection.evaluate", side_effect=[good, bad] * 2) as evaluate:
            callback.validate()
            callback.validate()
        panels = [call.args[3] for call in evaluate.call_args_list]
        self.assertEqual([len(panel) for panel in panels], [20] * 4)
        self.assertEqual(panels[0], panels[2])
        self.assertNotEqual(panels[1], panels[3])
        self.assertEqual(run.log.call_args.args[0]["validation/success_rate"], .5)

    def test_top_three_candidates_share_extended_panel_and_matching_checkpoint_pair(self):
        run = Mock(disabled=False)
        callback = selection.VoxelValidation(Mock(), dict(self.cfg, n_eval_episodes=40,
                                                          extended_cases=100), self.work, self.split,
                                             self.root / "checkpoint", run)
        callback.top = [((), step, self.root / str(step)) for step in (30, 60, 90)]

        def result(successes):
            return [dict(success=index < successes, steps=20, reset_failure="", final_distance_m=.05)
                    for index in range(100)]

        with patch.object(callback, "refresh"), \
             patch("robots.conti.selection.load_checkpoint_config"), \
             patch("robots.conti.selection.open_policy", return_value=nullcontext((Mock(), Mock()))), \
             patch("robots.conti.selection.evaluate", side_effect=[result(42), result(58), result(51)]) as evaluate, \
             patch("robots.conti.selection.promote") as promote:
            callback._on_training_end()
        panels = [call.args[3] for call in evaluate.call_args_list]
        self.assertEqual([len(panel) for panel in panels], [100, 100, 100])
        self.assertEqual(panels, [panels[0]] * 3)
        for case in panels[0]:
            self.assertIn(case["voxel"], self.split["splits"]["extended"])
            self.assertNotIn(case["voxel"], self.split["splits"]["test"])
        promote.assert_called_once_with(self.root / "60", callback.checkpoint)
        report = json.loads((callback.directory / "selection.json").read_text())
        self.assertEqual(report["selected_transitions"], 60)
        self.assertEqual(report["workspace_split_id"], self.split["split_id"])


if __name__ == "__main__":
    unittest.main()
