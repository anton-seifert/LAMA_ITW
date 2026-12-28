"""Geometry and reproducibility of the independent, policy-free diagnostics."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from robots.conti.config_baseline import get_config
from robots.conti.diagnostics import cli, generate_diagnostics
from robots.conti.env import RobotWorldEnv
from robots.conti.test_set import physics_signature


class ContiDiagnosticsTests(unittest.TestCase):
    def test_nominal_and_spring(self):
        for spring in (False, True):
            with self.subTest(spring=spring):
                asset = "continuums_robot_spring.xml" if spring else "continuums_robot.xml"
                config = dict(get_config(), robot_model_path=f"assets/{asset}",
                              max_motor_torque_nm=4.6, max_control_torque_nm=.1,
                              reset_torque_fraction=.75, goal_distance=.05)
                suite = generate_diagnostics(config)
                self.assertEqual((suite["version"], suite["kind"]), (2, "diagnostic"))
                self.assertEqual(suite["physics"], physics_signature(config))
                rows = suite["cases"]
                self.assertEqual([r["case_id"] for r in rows], list(range(1, 21)))
                self.assertEqual(len({r["name"] for r in rows}), 20)
                self.assertEqual([r["case_id"] for r in rows if r["negative_test"]], [20])
                self.check_replay(config, rows)
                self.check_geometry(rows, spring)

    def check_replay(self, config, rows):
        env = RobotWorldEnv(config)
        try:
            for row in rows:
                start = np.array(row["start_torque"])
                self.assertTrue(np.all((0 <= start) & (start <= .075)))
                env.reset(seed=row["seed"], options=row)
                xyz = env.data.site_xpos[env.tcp_id]
                np.testing.assert_allclose(xyz, row["start_tcp_m"], atol=1e-9)
                self.assertAlmostEqual(np.linalg.norm(xyz - row["target_pos"]), row["initial_distance_m"])
                if row["negative_test"]:
                    self.assertIsNone(row["target_generation_torque"])
                    continue
                torque = np.array(row["target_generation_torque"])
                self.assertTrue(np.all((0 <= torque) & (torque <= .1)))
                env.reset(seed=row["seed"], options=dict(row, start_torque=torque))
                np.testing.assert_allclose(env.data.site_xpos[env.tcp_id], row["target_pos"], atol=1e-9)
        finally:
            env.close()

    def check_geometry(self, rows, spring):
        starts = {r["case_id"]: np.array(r["start_tcp_m"]) for r in rows}
        goals = {r["case_id"]: np.array(r["target_pos"]) for r in rows}
        distances = {r["case_id"]: r["initial_distance_m"] for r in rows}
        self.assertEqual([i for i, d in distances.items() if d < .05], [13, 14])
        for i in range(1, 7):
            np.testing.assert_allclose(starts[i], [0, 0, starts[1][2]], atol=1e-8)
        x, _, z = goals[1]
        self.assertGreater(x, .15)
        np.testing.assert_allclose([goals[i] for i in range(1, 5)],
                                   [[x, 0, z], [-x, 0, z], [0, x, z], [0, -x, z]], atol=1e-7)
        self.assertGreater(goals[5][0], .1)
        self.assertAlmostEqual(goals[5][0], goals[5][1])
        np.testing.assert_allclose(goals[6], goals[5] * [-1, -1, 1], atol=1e-8)
        for i, a, b in ((7, 1, 2), (8, 2, 1), (9, 1, 9), (10, 3, 9)):
            np.testing.assert_equal(starts[i], goals[a])
            np.testing.assert_equal(goals[i], goals[b])
        np.testing.assert_equal(goals[9], starts[1])
        np.testing.assert_equal(starts[11], starts[12])
        self.assertTrue(0 < goals[11][0] < .05)
        np.testing.assert_allclose(goals[12], goals[11] * [-1, 1, 1], atol=1e-8)
        self.assertEqual(distances[13], 0.)
        np.testing.assert_equal(starts[13], starts[14])
        np.testing.assert_equal(starts[14], starts[19])
        self.assertTrue(.045 <= distances[14] <= .049)
        self.assertTrue(.051 <= distances[19] <= .055)
        np.testing.assert_equal(goals[15], goals[16])
        np.testing.assert_allclose([starts[15][:2], starts[16][:2]], 0., atol=1e-8)
        self.assertEqual(starts[15][2] - starts[16][2] > .01, spring)
        np.testing.assert_equal(starts[17], starts[18])
        for i in (17, 18):
            self.assertGreater(goals[i][0], 0.)
            self.assertAlmostEqual(goals[i][1], 0.)
        inner, outer = (np.linalg.norm(goals[i]) for i in (17, 18))
        np.testing.assert_allclose(goals[17] / inner, goals[18] / outer, atol=1e-5)
        self.assertAlmostEqual(outer - inner, .058646 if spring else .007000, delta=.0001)
        self.assertGreater(goals[20][2] - .05, .6)

    def test_unsupported_topology(self):
        with self.assertRaisesRegex(ValueError, "six-ball"):
            generate_diagnostics(dict(get_config(), robot_model_path="assets/continuum_parametric.xml"))

    def test_cli_writes_new_file_only(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "diagnostics.json"
            with patch("sys.argv", ["diagnostics", "--output", str(output)]), \
                    patch("robots.conti.diagnostics.generate_diagnostics", return_value={"cases": []}) as make:
                cli()
                self.assertEqual(json.loads(output.read_text()), {"cases": []})
                with self.assertRaises(SystemExit), patch("sys.stderr"):
                    cli()
                make.assert_called_once()
