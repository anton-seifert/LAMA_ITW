from __future__ import annotations

import unittest

import numpy as np

from robots.conti.modular_compare import (
    _aggregate,
    _parse_hourly_rates,
    _validate_test_episode_limit,
    _validated_evaluation_episode_count,
    compare_replays,
)


class ModularCompareTests(unittest.TestCase):
    def setUp(self):
        self.reference = {
            "episode_offsets": np.asarray([0, 3], dtype=np.int64),
            "goal_cell": np.asarray([[1, 2, 3]], dtype=np.int64),
            "start_index": np.asarray([4], dtype=np.int64),
            "episode_index": np.asarray([0, 0, 0], dtype=np.int64),
            "done": np.asarray([False, False, True]),
            "reward_names": np.asarray(["distance", "success"], dtype="U16"),
            "goal_cells_are_disjoint_from_training": np.asarray(True),
            "observation": np.zeros((3, 5), dtype=np.float32),
            "action": np.zeros((3, 4), dtype=np.float32),
            "reward": np.zeros(3, dtype=np.float32),
            "reward_components": np.zeros((3, 2), dtype=np.float32),
            "tcp_m": np.zeros((3, 3), dtype=np.float32),
            "target_m": np.ones((3, 3), dtype=np.float32),
            "distance_m": np.ones(3, dtype=np.float32),
        }

    def test_replay_comparison_uses_fixed_numeric_limits_and_exact_episode_fields(self):
        candidate = {key: value.copy() for key, value in self.reference.items()}
        candidate["observation"][0, 0] = 2e-4
        self.assertTrue(compare_replays(self.reference, candidate)["within_tolerance"])
        candidate["observation"][0, 0] = 4e-4
        report = compare_replays(self.reference, candidate)
        self.assertFalse(report["within_tolerance"])
        self.assertEqual(report["numeric_fields"]["observation"]["tolerance"], 3e-4)
        candidate = {key: value.copy() for key, value in self.reference.items()}
        candidate["goal_cell"][0, 0] = 9
        self.assertFalse(compare_replays(self.reference, candidate)["within_tolerance"])

    def test_replay_comparison_rejects_nonfinite_and_mismatched_shapes(self):
        candidate = {key: value.copy() for key, value in self.reference.items()}
        candidate["reward"][1] = np.nan
        self.assertFalse(compare_replays(self.reference, candidate)["within_tolerance"])
        candidate = {key: value.copy() for key, value in self.reference.items()}
        candidate["tcp_m"] = np.zeros((2, 3), dtype=np.float32)
        self.assertFalse(compare_replays(self.reference, candidate)["within_tolerance"])

    def test_rate_parsing_and_aggregate_keep_seed_statistics(self):
        self.assertEqual(_parse_hourly_rates(["mujoco-cpu=0", "warp-cuda=0.42"]),
                         {"mujoco-cpu": 0.0, "warp-cuda": 0.42})
        with self.assertRaisesRegex(ValueError, "supported backend"):
            _parse_hourly_rates(["unknown=0.42"])
        summary = _aggregate([
            {"backend": "warp", "rate": 10.0},
            {"backend": "warp", "rate": 14.0},
        ], ("backend",), ("rate",))
        self.assertEqual(summary[0]["seed_count"], 2)
        self.assertEqual(summary[0]["rate_mean"], 12.0)
        self.assertAlmostEqual(summary[0]["rate_std"], np.sqrt(8.0))

    def test_test_episode_limit_defaults_to_full_bank_and_rejects_invalid_counts(self):
        self.assertEqual(_validate_test_episode_limit(None, 8), 8)
        self.assertEqual(_validate_test_episode_limit(1, 8), 1)
        for value in (0, 9, True, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "between 1"):
                _validate_test_episode_limit(value, 8)

    def test_comparison_rejects_evaluation_reports_with_shortened_episode_counts(self):
        evaluation = {
            "evaluation_test_episodes": 8,
            "metrics": {"episodes": 8},
            "episodes": [{"case": index} for index in range(8)],
        }
        self.assertEqual(_validated_evaluation_episode_count(evaluation, 8), 8)
        for field in ("evaluation_test_episodes", "metrics", "episodes"):
            candidate = {**evaluation, "metrics": dict(evaluation["metrics"]),
                         "episodes": list(evaluation["episodes"])}
            if field == "metrics":
                candidate["metrics"]["episodes"] = 1
            elif field == "episodes":
                candidate["episodes"] = candidate["episodes"][:1]
            else:
                candidate[field] = 1
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "expected exactly 8"):
                _validated_evaluation_episode_count(candidate, 8)


if __name__ == "__main__":
    unittest.main()
