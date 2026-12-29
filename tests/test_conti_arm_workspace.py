"""Synthetic contracts for measured workspace resolution and preparation."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from robots.conti import arm_workspace, run, sweep, voxels, workspace
from robots.conti.arm import arm_config
from robots.conti.config_baseline import get_config
from robots.conti.workspace_artifact import write


ROOT = Path(__file__).resolve().parents[1]


def start_bank(shift=0.0):
    return [dict(start_torque=[0.0] * 4,
                 start_tcp_m=[(.35 if i % 2 else -.35) + shift, 0.0, .12]) for i in range(20)]


def map_data(config, edge=.01):
    return dict(version=voxels.VERSION, sweep_version=sweep.VERSION,
                physics=workspace.mechanical_signature(config),
                radius_m=sum(config["arm_parameters"]["lengths_m"]), edge_m=edge,
                samples=500, cells=[[x, y, z] for x in (-1, 0, 1) for y in (0, 1) for z in (0, 1)],
                lower_cells=[[-1, 0, -1]], total=1000, growth={"angle0": 6},
                provenance_kind="measured_tcp_sweeps")


class ArmWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = get_config()
        self.reference = ROOT / "robots/conti/arm_reference.json"
        self.cfg = arm_config(self.base, self.root / "reference.xml", parameters=self.reference)

    def changed_same_length(self):
        values = dict(self.cfg["arm_parameters"])
        values["bending_stiffness_nm_per_rad"] = [x * 1.2 for x in values["bending_stiffness_nm_per_rad"]]
        values["max_control_torque_nm"] = .010
        path = self.root / "changed.json"
        path.write_text(json.dumps(values))
        return arm_config(self.base, self.root / "changed.xml", parameters=path)

    def artifact(self, config=None, edge=.01):
        config = self.cfg if config is None else config
        return workspace.complete(map_data(config, edge), config, start_bank())

    def test_reference_example_and_full45_sequence(self):
        self.assertEqual(self.cfg["max_control_torque_nm"], .010)
        example = arm_config(self.base, self.root / "example.xml",
                             parameters=ROOT / "robots/conti/arm_example.json")
        self.assertEqual(len(example["arm_parameters"]["lengths_m"]), 4)
        self.assertAlmostEqual(sum(example["arm_parameters"]["lengths_m"]), .48)
        self.assertEqual(example["max_control_torque_nm"], .009)
        commands = sweep.commands("full45", .010)
        self.assertEqual(commands.shape, (2125, 4))
        self.assertTrue(np.isfinite(commands).all())
        self.assertGreaterEqual(commands.min(), 0)
        self.assertLessEqual(commands.max(), .010)
        np.testing.assert_array_equal(commands[-1], np.zeros(4))

    def test_reuse_marks_transfer_and_never_treats_estimated_cells_as_measurements(self):
        original = self.artifact()
        source = self.root / "measured.json"
        write(source, original)
        cache = self.root / "cache"
        with patch.object(workspace, "measure_starts", return_value=start_bank(.01)) as measure:
            same = arm_workspace.resolve(self.cfg, reuse=source, root=cache, workers=1)
            self.assertFalse(same["occupancy"]["provenance"]["transfer"])
            measure.assert_not_called()
            changed = self.changed_same_length()
            transfer = arm_workspace.resolve(changed, reuse=source, root=cache, workers=1)
        measure.assert_called_once()
        self.assertAlmostEqual(sum(changed["arm_parameters"]["lengths_m"]), original["model"]["radius_m"])
        provenance = transfer["occupancy"]["provenance"]
        self.assertTrue(provenance["transfer"]["explicit"])
        self.assertEqual(provenance["measured_under_model_sha256"], original["model"]["model_sha256"])
        self.assertEqual(len(transfer["occupancy"]["measured_cells"]), len(original["occupancy"]["measured_cells"]))
        values = dict(self.cfg["arm_parameters"])
        values["bending_stiffness_nm_per_rad"] = [x * 1.35 for x in values["bending_stiffness_nm_per_rad"]]
        values["max_control_torque_nm"] = .015
        chained_path = self.root / "chained.json"
        chained_path.write_text(json.dumps(values))
        chained_config = arm_config(self.base, self.root / "chained.xml", parameters=chained_path)
        chained = workspace.transfer(transfer, chained_config, start_bank(.02))
        chained_provenance = chained["occupancy"]["provenance"]
        self.assertEqual(chained_provenance["measured_under_model_sha256"], original["model"]["model_sha256"])
        self.assertEqual(chained_provenance["transfer"]["source_model_sha256"], original["model"]["model_sha256"])
        self.assertEqual(chained_provenance["transfer"]["source_workspace_id"], original["workspace_id"])
        self.assertFalse(cache.exists())
        four_module = arm_config(self.base, self.root / "short.xml",
                                 parameters=ROOT / "robots/conti/arm_example.json")
        with self.assertRaisesRegex(ValueError, "Arm length changed"):
            arm_workspace.resolve(four_module, reuse=source, root=cache, workers=1)

    def test_cache_hit_resweep_and_new_grid_reuse_measured_recording_only(self):
        cache = self.root / "cache"
        scan_calls, build_edges = [], []

        def fake_scan(path, workers, config):
            scan_calls.append(path)
            path.mkdir()
            signature = workspace.mechanical_signature(config)
            (path / "sweep.json").write_text(json.dumps(dict(
                version=sweep.VERSION, physics=signature, mechanics=signature,
                names=["angle0"], radius_m=sum(config["arm_parameters"]["lengths_m"]), samples=1)))
            np.savez(path / "angle0.npz", tcp=np.array([[0., 0., .1]]))

        def fake_build(source, *, edge, excluded=None):
            build_edges.append(edge)
            data = map_data(self.cfg, edge)
            if excluded is not None:
                excluded.extend(data["lower_cells"])
            return data

        with patch.object(arm_workspace, "BUNDLED", self.root / "absent.json"), \
             patch.object(arm_workspace.sweep, "scan", side_effect=fake_scan), \
             patch.object(arm_workspace.voxels, "build", side_effect=fake_build), \
             patch.object(workspace, "measure_starts", return_value=start_bank()) as measure:
            first = arm_workspace.resolve(self.cfg, root=cache, workers=1)
            exact = arm_workspace.resolve(self.cfg, root=cache, workers=1)
            derived = arm_workspace.resolve(self.cfg, root=cache, edge_mm=20, workers=1)
            first_path = Path((cache / f"{arm_workspace._key(self.cfg, 10)}.txt").read_text())
            arm_workspace.resolve(self.cfg, root=cache, resweep=True, workers=1)
        self.assertEqual(len(scan_calls), 2)
        self.assertEqual(build_edges, [.01, .02, .01])
        self.assertEqual(measure.call_count, 2)
        self.assertEqual(first["grid"]["edge_m"], .01)
        self.assertEqual(exact["workspace_id"], first["workspace_id"])
        self.assertEqual(derived["grid"]["edge_m"], .02)
        self.assertTrue((arm_workspace.recording_for(first_path) / "sweep.json").is_file())
        self.assertTrue(first_path.is_file())
        self.assertNotIn("splits", json.loads(first_path.read_text()))

    def test_grid_size_lower_diagnostics_and_measured_only_builder(self):
        volume, offset = voxels.grid(.10, .05)
        self.assertEqual(volume.shape, (4, 4, 2))
        visited = np.zeros_like(volume)
        count = voxels.mark(visited, offset, np.array([[0, 0, .02], [0, 0, -.02]]), .05, .10)
        self.assertEqual(count, 1)
        self.assertEqual(int(visited.sum()), 1)

        folder = self.root / "recording"
        folder.mkdir()
        points = np.array([[0, 0, .02], [.01, 0, .02], [0, 0, -.02]])
        (folder / "sweep.json").write_text(json.dumps(dict(
            version=sweep.VERSION, names=["trace"], samples=len(points), radius_m=.10,
            physics={}, mechanics={})))
        np.savez(folder / "trace.npz", tcp=points)
        excluded = []
        work = voxels.build(folder, edge=.01, excluded=excluded)
        self.assertEqual(work["cells"], sorted(work["cells"]))
        self.assertTrue(excluded)
        self.assertTrue(all(cell[2] < 0 for cell in excluded))
        self.assertNotIn("splits", work)
        self.assertNotIn("train", work)

    def test_prepare_only_maps_four_module_json_without_starting_training(self):
        argv = ["train", "--arm", str(ROOT / "robots/conti/arm_example.json"), "--prepare-only"]
        work = self.artifact(arm_config(self.base, self.root / "short.xml",
                                        parameters=ROOT / "robots/conti/arm_example.json"))
        with patch("sys.argv", argv), \
             patch.object(run, "get_config", return_value=self.base), \
             patch("robots.conti.workspace_pipeline.resolve", return_value=work) as resolve, \
             patch.object(run, "main") as train, patch.object(run, "smoke") as smoke:
            run.cli()
        config = resolve.call_args.args[0]
        self.assertEqual(len(config["arm_parameters"]["lengths_m"]), 4)
        self.assertEqual(config["max_control_torque_nm"], .009)
        self.assertEqual(config["goal_distance"], .04)
        train.assert_not_called()
        smoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
