"""Contracts for split-free measured workspace artifacts and arm sweeps."""

import copy
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from robots.conti import run, workspace, workspace_artifact, workspace_pipeline, voxels
from robots.conti.arm import arm_config
from robots.conti.config_baseline import get_config
from robots.conti.sweep import commands, rotate


ROOT = Path(__file__).resolve().parents[1]


def start_bank():
    return [dict(start_torque=[0.0] * 4,
                 start_tcp_m=[(.35 if i % 2 else -.35), 0.0, .12]) for i in range(20)]


def raw_grid(config, edge=.01, cells=None):
    return dict(version=voxels.VERSION, sweep_version=3,
                physics=workspace.mechanical_signature(config),
                radius_m=sum(config["arm_parameters"]["lengths_m"]), edge_m=edge,
                samples=420, cells=cells or [[-1, 0, 1], [0, 0, 1], [1, 0, 1]],
                lower_cells=[[-1, 0, -1]], total=1000, growth={"angle0": 3},
                provenance_kind="measured_tcp_sweeps")


class WorkspaceArtifactTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        self.cfg = arm_config(get_config(), self.root / "robot.xml",
                              parameters=ROOT / "robots/conti/arm_reference.json")
        self.work = workspace.complete(raw_grid(self.cfg), self.cfg, start_bank())

    def test_artifact_round_trip_is_versioned_sorted_and_split_free(self):
        path = self.root / "workspace.json"
        workspace_artifact.write(path, self.work)
        loaded = workspace_artifact.load(path)
        self.assertEqual(loaded["workspace_id"], self.work["workspace_id"])
        self.assertEqual(loaded["occupancy"]["measured_cells"], [[-1, 0, 1], [0, 0, 1], [1, 0, 1]])
        self.assertEqual(loaded["grid"]["unit"], "m")
        self.assertEqual(loaded["grid"]["coordinate_frame"], "world_xyz")
        self.assertEqual(loaded["grid"]["cell_bounds"], "lower-inclusive, upper-exclusive")
        self.assertEqual(loaded["occupancy"]["provenance"]["kind"], "measured_tcp_sweeps")
        self.assertFalse(loaded["occupancy"]["provenance"]["estimated"])
        self.assertFalse(loaded["occupancy"]["provenance"]["rotated"])
        self.assertEqual(loaded["occupancy"]["estimated_cells"], [])
        self.assertNotIn("splits", loaded)
        self.assertNotIn("training_voxels", self.cfg)

    def test_checksum_rejects_modified_grid_model_or_cell_list(self):
        for path, value in (("grid.edge_m", .02), ("model.model_sha256", "wrong"),
                            ("occupancy.measured_cells", [[-1, 0, 1], [0, 0, 1], [2, 0, 1]])):
            changed = copy.deepcopy(self.work)
            keys = path.split(".")
            owner = changed
            for key in keys[:-1]:
                owner = owner[key]
            owner[keys[-1]] = value
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "checksum|identity"):
                workspace_artifact.validate(changed)

    def test_invalid_and_estimated_cells_are_rejected(self):
        cases = (
            [[0, 0, 1], [0, 0, 1]],
            [[0, 0, -1]],
            [[100, 0, 0]],
            [[0.0, 0, 1]],
        )
        for cells in cases:
            with self.subTest(cells=cells), self.assertRaises(ValueError):
                workspace.complete(raw_grid(self.cfg, cells=cells), self.cfg, start_bank())
        estimated = copy.deepcopy(self.work)
        estimated["occupancy"]["estimated_cells"] = [[3, 0, 1]]
        estimated["workspace_id"] = hashlib.sha256(workspace_artifact.canonical_bytes(estimated)).hexdigest()
        with self.assertRaisesRegex(ValueError, "Estimated cells"):
            workspace_artifact.validate(estimated)
        estimated = copy.deepcopy(self.work)
        estimated["occupancy"]["provenance"]["estimated"] = True
        estimated["workspace_id"] = hashlib.sha256(workspace_artifact.canonical_bytes(estimated)).hexdigest()
        with self.assertRaisesRegex(ValueError, "provenance"):
            workspace_artifact.validate(estimated)

    def test_grid_is_base_anchored_and_transfer_provenance_is_consistent(self):
        shifted = copy.deepcopy(self.work)
        shifted["grid"]["origin_m"] = [0.001, 0.0, 0.0]
        shifted["workspace_id"] = hashlib.sha256(workspace_artifact.canonical_bytes(shifted)).hexdigest()
        with self.assertRaisesRegex(ValueError, r"origin must be \[0, 0, 0\]"):
            workspace_artifact.validate(shifted)

        inconsistent = copy.deepcopy(self.work)
        inconsistent["occupancy"]["provenance"]["transfer"] = {
            "explicit": True, "source_workspace_id": "source", "source_model_sha256": "wrong"}
        inconsistent["workspace_id"] = hashlib.sha256(
            workspace_artifact.canonical_bytes(inconsistent)).hexdigest()
        with self.assertRaisesRegex(ValueError, "provenance|model identity"):
            workspace_artifact.validate(inconsistent)

    def test_loader_guards_model_and_supports_legacy_without_embedding_splits(self):
        legacy_path = ROOT / "robots/conti/workspace_v1.json"
        old_raw = json.loads(legacy_path.read_text())
        loaded = workspace.attach(self.cfg, legacy_path)
        self.assertNotIn("splits", workspace_artifact.document(loaded))
        self.assertEqual(loaded["_legacy_split"]["splits"], old_raw["splits"])
        self.assertEqual(self.cfg["workspace_sha256"], loaded["_legacy_workspace_sha256"])
        self.assertNotIn("training_voxels", self.cfg)
        bad = dict(self.cfg, max_control_torque_nm=.02)
        with self.assertRaisesRegex(ValueError, "physics"):
            workspace.attach_work(bad, self.work)

    def test_sweep_has_intermediate_values_high_preload_and_equal_rotated_pair_sums(self):
        c = commands("drive1", .01)
        self.assertTrue(np.all((c >= 0) & (c <= .01)))
        self.assertGreater(len(np.unique(c[(c[:, 1:] == .01).all(axis=1), 0])), 120)
        r0, r45 = commands("angle0"), commands("angle45")
        np.testing.assert_allclose(r0.sum(axis=1), r45.sum(axis=1), atol=1e-14)
        np.testing.assert_allclose(rotate([[1., 0, 3]], 90), [[0., 1., 3.]], atol=1e-14)

    def test_mark_keeps_measured_occupancy_only_above_the_base(self):
        hemisphere, offset = voxels.grid(.5, .01)
        visited = np.zeros_like(hemisphere)
        path = np.array([[0, 0, .05], [-.001, 0, .45], [0, -.01, -.01], [.5, .1, 0]])
        self.assertEqual(voxels.mark(visited, offset, path, .01, .5), 2)
        self.assertEqual(visited.sum(), 2)
        self.assertFalse((visited & ~hemisphere).any())

    def test_prepare_only_resolves_artifact_without_training_entry_point(self):
        argv = ["train", "--arm", str(ROOT / "robots/conti/arm_example.json"), "--prepare-only"]
        with patch("sys.argv", argv), \
             patch.object(run, "get_config", return_value=get_config()), \
             patch("robots.conti.workspace_pipeline.resolve", return_value=self.work), \
             patch.object(run, "main") as train, patch.object(run, "smoke") as smoke:
            run.cli()
        train.assert_not_called()
        smoke.assert_not_called()

    def test_arm_without_workspace_flags_keeps_default_voxel_validation_path(self):
        split = {"split_id": "test-split", "counts": {name: 1 for name in
                 ("train", "fixed", "random", "extended", "test")}}
        argv = ["train", "--arm"]
        with patch("sys.argv", argv), \
             patch.object(run, "get_config", return_value=get_config()), \
             patch("robots.conti.workspace_validation.resolve", return_value=(self.work, split)) as resolve, \
             patch.object(run, "main") as train:
            run.cli()
        resolve.assert_called_once()
        config = train.call_args.args[0]
        self.assertEqual(config["max_control_torque_nm"], .2)
        self.assertIs(train.call_args.kwargs["workspace"], self.work)
        self.assertIs(train.call_args.kwargs["split"], split)

    def test_workspace_map_embeds_compact_separate_layers_with_fixed_raster_counts(self):
        data = workspace.map_data_v2(self.work)
        self.assertEqual(data["edge_mm"], 10.0)
        self.assertEqual(data["length_mm"], 500.0)
        self.assertEqual(data["counts"]["measured"], 3)
        self.assertEqual(data["counts"]["workspace"], len(workspace_artifact.workspace_cells(self.work)))
        self.assertEqual(len(base64.b64decode(data["layers"]["measured"]["radial"])), data["sizes"]["radial"])
        self.assertEqual(len(base64.b64decode(data["layers"]["workspace"]["signed"])), data["sizes"]["signed"])
        workspace.write_map(self.root, self.work)
        html = (self.root / "map.html").read_text()
        self.assertIn("Höhe × Achsabstand", html)
        self.assertIn("Finaler Workspace", html)
        self.assertNotIn("WORKSPACE_DATA", html)

    def test_map_union_count_deduplicates_overlapping_selected_layers(self):
        sha = workspace.mechanical_signature(self.cfg)["effective_xml_sha256"]
        derived = workspace_artifact.create(
            physics=workspace.mechanical_signature(self.cfg), radius_m=.5, edge_m=.01,
            cells=[[0, 0, 49], [1, 0, 49]], sample_count=10, starts=start_bank(),
            goal_distance_m=self.cfg["goal_distance"], total_cells=100, growth={}, sweep_version=3,
            rotated_cells=[[0, 0, 49], [1, 0, 49]], hull_cells=[[1, 0, 49], [2, 0, 49]],
            derivation={"method": "test", "source_runs": [{"run_id": "r", "name": "trace",
                "model_sha256": sha, "manifest_sha256": "a" * 64, "trace_sha256": "b" * 64}],
                "length_reference": {"length_mm": 500, "basis": "qpos_spring_zero_gravity"}})
        data = workspace.map_data_v2(derived)
        self.assertEqual(data["union_counts"][5], 3)
        self.assertEqual(data["union_counts"][15], 3)
        self.assertEqual(data["counts"]["measured"] + data["counts"]["hull"], 4)

    def test_start_bank_is_reused_from_the_workspace_cache_root(self):
        cache = self.root / "separate-cache" / "existing"
        cache.mkdir(parents=True)
        workspace_artifact.write(cache / "workspace.json", self.work)
        empty_project = self.root / "fresh-clone"
        empty_project.mkdir()
        result = workspace_pipeline._compatible_starts(self.cfg, empty_project,
                                                        cache_root=cache.parent)
        self.assertEqual(result, start_bank())

    def test_explicit_workspace_accepts_split_options_for_validation(self):
        split = {"split_id": "test-split", "counts": {name: 1 for name in
                 ("train", "fixed", "random", "extended", "test")}}
        explicit_workspace = self.root / "workspace.json"
        argv = ["train", "--arm", "--workspace", str(explicit_workspace), "--holdout", "0.3"]
        with patch("sys.argv", argv), \
             patch.object(run, "get_config", return_value=get_config()), \
             patch("robots.conti.workspace_validation.resolve", return_value=(self.work, split)) as resolve, \
             patch.object(run, "main"):
            run.cli()
        self.assertEqual(resolve.call_args.kwargs["exact"], explicit_workspace)
        self.assertEqual(resolve.call_args.kwargs["holdout_share"], .3)
        self.assertTrue(resolve.call_args.kwargs["split_options_explicit"])

    def test_edge_size_is_rejected_for_explicit_workspace_but_split_options_are_not(self):
        with patch("sys.argv", ["train", "--arm", "--workspace", "somewhere.json", "--edge-mm", "20"]), \
             self.assertRaises(SystemExit) as caught:
            run.cli()
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
