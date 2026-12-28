"""Readable Conti reports use the actual validation set, including uneven worker quotas."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from stable_baselines3.common.monitor import load_results

from robots.conti.monitor import write_tables


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.run / "tracking" / "monitor_logs"
        self.validation = self.run / "tracking" / "validation"
        self.validation.mkdir(parents=True)

    def worker(self, phase, worker, *rows):
        folder = self.folder / phase
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{worker}.monitor.csv"
        with path.open("w", newline="") as stream:
            stream.write('#{"t_start": 100}\n')
            writer = csv.writer(stream)
            writer.writerow(("r", "l", "t", "distance", "energy", "peak_bend_deg"))
            for i, (reward, length) in enumerate(rows):
                writer.writerow((reward, length, i + 1, .1234, 1e-8, 41.9))

    def test_exact_counts_alignment_and_completion_at_or_across_a_boundary(self):
        self.worker("train", 0, (1234, 5), (11, 6), (12, 3))
        self.worker("train", 1, (-5, 6), (13, 2), (14, 4))
        self.worker("check", 0, (-9, 1), (999, 1), (41, 5))
        self.worker("check", 1, (20, 1), (30, 2), (51, 2), (61, 3))
        np.savez(self.validation / "evaluations.npz", timesteps=[10, 24],
                 results=[[-9, 20, 30], [51, 41, 61]], ep_lengths=[[1, 1, 2], [2, 5, 3]],
                 successes=[[False, True, False], [True, False, True]])
        original = {p: p.read_bytes() for p in self.folder.rglob("*.csv")}
        out = self.run / "readable"
        write_tables(self.run, out)
        self.assertEqual(original, {p: p.read_bytes() for p in self.folder.rglob("*.csv")})
        self.assertEqual(len(load_results(str(self.folder / "check"))), 7)
        self.assertFalse((self.folder / "check.txt").exists())
        check = (out / "check.txt").read_text().strip().split("\n\n")
        self.assertEqual(len(check), 2)
        for i, (block, expected) in enumerate(zip(check, ([-9, 20, 30], [51, 41, 61])), 1):
            title, header, *rows = block.splitlines()
            self.assertTrue(title.startswith(f"Eval {i} ·"))
            self.assertIn("peak_bend_deg", header)
            self.assertEqual([int(row.split()[0]) for row in rows], [1, 2, 3])
            self.assertEqual([float(row.split()[3]) for row in rows], expected)
            self.assertTrue(all(len(row) == len(header) for row in rows))
        train = (out / "train.txt").read_text().strip().split("\n\n")
        self.assertEqual(len(train), 3)
        for block, expected in zip(train, [[5], [6, 8, 11, 12], [14]], strict=True):
            self.assertEqual([int(row.split()[3]) for row in block.splitlines()[2:]], expected)
        self.assertIn("Nach der letzten Eval", train[-1])

    def test_duplicate_rows_omit_uncertain_worker_but_keep_the_official_result(self):
        self.worker("check", 0, (4, 1))
        self.worker("check", 1, (4, 1))
        np.savez(self.validation / "evaluations.npz", timesteps=[1], results=[[4]], ep_lengths=[[1]],
                 successes=[[True]])
        write_tables(self.run)
        row = (self.folder / "check.txt").read_text().splitlines()[2].split()
        self.assertEqual(row[:5], ["1", "—", "—", "4.000000", "1"])
        self.assertEqual(row[-1], "True")

    def test_partial_row_leaves_last_complete_table_intact(self):
        self.worker("train", 0, (52, 8))
        write_tables(self.run)
        previous = (self.folder / "train.txt").read_bytes()
        with (self.folder / "train/0.monitor.csv").open("a") as stream:
            stream.write("1,2")
        with self.assertRaisesRegex(ValueError, "Incomplete row"):
            write_tables(self.run)
        self.assertEqual((self.folder / "train.txt").read_bytes(), previous)

    def test_no_evaluations_preserves_unassigned_rows(self):
        self.worker("train", 0, (52, 8))
        self.worker("check", 0, (69, 3))
        write_tables(self.run)
        self.assertIn("Ohne gespeicherte Eval", (self.folder / "train.txt").read_text())
        check = (self.folder / "check.txt").read_text()
        self.assertIn("Eval-Grenzen unbekannt", check)
        self.assertIn("69.000000", check)
