"""Small, synthetic contracts for arm workspace resolution and preparation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from robots.conti import arm_workspace, run, sweep, voxels, workspace
from robots.conti.arm import arm_config
from robots.conti.config_baseline import get_config


ROOT = Path(__file__).resolve().parents[1]


def start_bank(limit=.010, shift=0.0):
    return [dict(start_torque=[0.0] * 4,
                 start_tcp_m=[(.35 if i % 2 else -.35) + shift, 0.0, .12]) for i in range(20)]


def map_data(config, edge=.01):
    groups = {name: [] for name in ("train", "fixed", "random", "extended", "test")}
    for group_index, name in enumerate(("fixed", "random", "extended", "test")):
        for i in range(20):
            groups[name].append([1 + i % 5, 1 + i // 5, group_index + 1])
    groups["train"] = [[1, 1, 10], [2, 1, 10]]
    return dict(version=voxels.VERSION, sweep_version=sweep.VERSION,
                physics=workspace.mechanical_signature(config), radius_m=sum(config["arm_parameters"]["lengths_m"]),
                edge_m=edge, seed=613, occupied=sum(map(len, groups.values())), total=1000,
                samples=500, splits=groups)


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

    def test_reuse_keeps_benchmark_kind_or_marks_transfer_and_never_caches_it(self):
        original = workspace.complete(map_data(self.cfg), self.cfg, start_bank())
        source = self.root / "measured.json"
        source.write_text(json.dumps(original))
        cache = self.root / "cache"
        with patch.object(workspace, "measure_starts", return_value=start_bank(shift=.01)) as measure:
            same = arm_workspace.resolve(self.cfg, reuse=source, root=cache, workers=1)
            self.assertEqual(workspace.final_suite(self.cfg, same)["kind"], "benchmark")
            measure.assert_not_called()
            changed = self.changed_same_length()
            transfer = arm_workspace.resolve(changed, reuse=source, root=cache, workers=1)
        measure.assert_called_once()
        self.assertAlmostEqual(sum(changed["arm_parameters"]["lengths_m"]), original["radius_m"])
        self.assertEqual(transfer["starts"], start_bank(shift=.01))
        self.assertEqual(workspace.final_suite(changed, transfer)["kind"], "transfer")
        four_module = arm_config(self.base, self.root / "short.xml",
                                 parameters=ROOT / "robots/conti/arm_example.json")
        with self.assertRaisesRegex(ValueError, "Arm length changed"):
            arm_workspace.resolve(four_module, reuse=source, root=cache, workers=1)
        self.assertFalse(cache.exists())

    def test_cache_hit_resweep_and_new_grid_reuse_the_recording(self):
        cache = self.root / "cache"
        scan_calls, build_edges = [], []

        def fake_scan(path, workers, config):
            scan_calls.append(path)
            path.mkdir()
            (path / "sweep.json").write_text(json.dumps(dict(
                version=sweep.VERSION, physics=workspace.mechanical_signature(config),
                mechanics=workspace.mechanical_signature(config),
                names=["angle0"], radius_m=sum(config["arm_parameters"]["lengths_m"]), samples=1)))
            np.savez(path / "angle0.npz", tcp=np.array([[0., 0., .1]]))

        def fake_build(source, *, edge, share, excluded):
            build_edges.append(edge)
            return map_data(self.cfg, edge)

        with patch.object(arm_workspace, "BUNDLED", self.root / "absent.json"), \
             patch.object(arm_workspace.sweep, "scan", side_effect=fake_scan), \
             patch.object(arm_workspace.voxels, "build", side_effect=fake_build), \
             patch.object(workspace, "measure_starts", return_value=start_bank()) as measure:
            first = arm_workspace.resolve(self.cfg, root=cache, workers=1)
            exact = arm_workspace.resolve(self.cfg, root=cache, workers=1)
            derived = arm_workspace.resolve(self.cfg, root=cache, edge_mm=20, workers=1)
            original_path = Path((cache / f"{arm_workspace._key(self.cfg, 10, .25)}.txt").read_text())
            arm_workspace.resolve(self.cfg, root=cache, resweep=True, workers=1)
        self.assertEqual(len(scan_calls), 2)
        self.assertEqual(build_edges, [.01, .02, .01])
        self.assertEqual(measure.call_count, 2)
        self.assertAlmostEqual(first["edge_m"], .01)
        self.assertAlmostEqual(exact["edge_m"], .01)
        self.assertAlmostEqual(derived["edge_m"], .02)
        source = arm_workspace.recording_for(original_path)
        self.assertTrue((source / "sweep.json").is_file())
        self.assertTrue(original_path.is_file())

    def test_voxel_sizes_partitions_and_lower_half_exclusion(self):
        volume, offset = voxels.grid(.10, .05)
        self.assertEqual(volume.shape, (4, 4, 2))
        visited = np.zeros_like(volume)
        count = voxels.mark(visited, offset, np.array([[0, 0, .02], [0, 0, -.02]]), .05, .10)
        self.assertEqual(count, 1)
        self.assertEqual(int(visited.sum()), 1)

        small = [[sx * x, sy * y, 1] for sx in (-1, 1) for sy in (-1, 1)
                 for x in range(1, 9) for y in range(1, 9)]
        small_split, small_sizes = voxels.proportional_partition(small, 9)
        self.assertEqual(small_sizes, [5])
        self.assertTrue(small_split["train"])
        large = [[sx * x, sy * y, 1] for sx in (-1, 1) for sy in (-1, 1)
                 for x in range(1, 21) for y in range(1, 21)]
        big_split, sizes = voxels.proportional_partition(large, 9)
        self.assertEqual(sum(sizes), 25)
        self.assertTrue(big_split["train"])
        self.assertEqual(len({tuple(c) for rows in big_split.values() for c in rows}), len(large))

        folder = self.root / "recording"
        folder.mkdir()
        positive = [[sx * (x + .5) * .01, sy * (y + .5) * .01, (z + .5) * .01]
                    for sx in (-1, 1) for sy in (-1, 1)
                    for x in range(1, 6) for y in range(1, 6) for z in range(1, 6)]
        negative = [[x, y, -z] for x, y, z in positive]
        points = np.asarray(positive + negative)
        (folder / "sweep.json").write_text(json.dumps(dict(version=sweep.VERSION, names=["trace"],
                                                                  samples=len(points), radius_m=.10,
                                                                  physics={}, mechanics={})))
        np.savez(folder / "trace.npz", tcp=points)
        excluded = []
        work = voxels.build(folder, edge=.01, excluded=excluded)
        self.assertTrue(excluded)
        self.assertTrue(all(c[2] < 0 for c in excluded))
        self.assertTrue(all(cell[2] >= 0 for rows in work["splits"].values() for cell in rows))

    def test_prepare_only_maps_four_module_json_without_starting_training(self):
        def fake_resolve(config, **kwargs):
            work = workspace.complete(map_data(config), config, start_bank())
            return workspace.attach_work(config, work)

        argv = ["train", "--arm", str(ROOT / "robots/conti/arm_example.json"), "--prepare-only"]
        with patch("sys.argv", argv), \
             patch.object(run, "get_config", return_value=self.base), \
             patch.object(arm_workspace, "resolve", side_effect=fake_resolve) as resolve, \
             patch.object(run, "main") as train, patch.object(run, "smoke") as smoke:
            run.cli()
        cfg = resolve.call_args.args[0]
        self.assertEqual(len(cfg["arm_parameters"]["lengths_m"]), 4)
        self.assertEqual(cfg["max_control_torque_nm"], .009)
        self.assertEqual(cfg["goal_distance"], .04)
        train.assert_not_called()
        smoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
