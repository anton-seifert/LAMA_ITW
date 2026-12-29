"""Targeted Torch PPO and portable checkpoint checks."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from robots.conti.modular_train import (
    ActorCritic,
    RunningNormalizer,
    _load_policy,
    _ppo_update,
    _save_policy,
    _git_revision,
    _source_tree_sha256,
    _resolve_backend_devices,
    train,
)
from robots.conti.modular_torch_config import load_config


class ModularTorchTrainerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.config = load_config()
        self.config["run_id"] = "unit-test"
        self.config["ppo"].update(n_steps=8, batch_size=8, n_epochs=1)
        self.config["num_envs"] = 2
        self.model = ActorCritic(21, 4, self.config["network"])
        self.normalizer = RunningNormalizer(21)
        self.normalizer.update(np.random.default_rng(1).normal(size=(8, 21)))

    def test_code_identity_accepts_explicit_revision_and_hashes_sources(self):
        self.assertEqual(_git_revision("9357F90"), "9357f90")
        with self.assertRaisesRegex(ValueError, "hexadecimal commit id"):
            _git_revision("not-a-commit")
        self.assertRegex(_source_tree_sha256(), r"^[0-9a-f]{64}$")

    def test_policy_actions_are_bounded_and_finite(self):
        observations = torch.zeros((5, 21), dtype=torch.float32)
        actions, raw, log_prob, values = self.model.sample(observations)
        self.assertEqual(actions.shape, (5, 4))
        self.assertTrue(torch.isfinite(raw).all())
        self.assertTrue(torch.isfinite(log_prob).all())
        self.assertTrue(torch.isfinite(values).all())
        self.assertTrue(torch.all(actions >= -1.0))
        self.assertTrue(torch.all(actions <= 1.0))

    def test_ppo_update_changes_parameters(self):
        before = self.model.actor[0].weight.detach().clone()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=3e-4)
        rng = np.random.default_rng(2)
        observations = rng.normal(size=(16, 21)).astype(np.float32)
        with torch.no_grad():
            tensor = torch.as_tensor(observations)
            _, raw, log_probs, values = self.model.sample(tensor)
        rollout = {
            "observations": observations,
            "raw_actions": raw.numpy(),
            "log_probs": log_probs.numpy(),
            "returns": values.numpy() + rng.normal(size=16).astype(np.float32),
            "advantages": rng.normal(size=16).astype(np.float32),
        }
        logs = _ppo_update(self.model, optimizer, rollout, self.config, torch.device("cpu"))
        self.assertEqual(len(logs), 3)
        self.assertFalse(torch.equal(before, self.model.actor[0].weight.detach()))

    def test_checkpoint_round_trip_is_npz_without_pickle(self):
        observations = torch.linspace(-1, 1, 21)[None, :]
        expected = self.model.deterministic(observations).detach().numpy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.npz"
            _save_policy(path, self.model, self.normalizer, self.config, 21)
            with np.load(path, allow_pickle=False) as archive:
                self.assertIn("metadata_json", archive.files)
                self.assertFalse(any(archive[key].dtype.hasobject for key in archive.files))
            loaded, stats = _load_policy(path, self.config, 21, torch.device("cpu"))
            actual = loaded.deterministic(observations).detach().numpy()
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-7)
        np.testing.assert_array_equal(stats.mean, self.normalizer.mean)

    def test_cuda_request_fails_clearly_when_cuda_is_unavailable(self):
        config = dict(self.config)
        config["device"] = "cuda"
        with patch("robots.conti.modular_train.torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA is unavailable"):
                train(config, bank_only=True)

    def test_backend_and_device_resolution_is_independent(self):
        config = dict(self.config, device="cpu", physics_backend="warp", physics_device="cpu")
        backend, policy_device, physics_device = _resolve_backend_devices(config)
        self.assertEqual((backend, policy_device.type, physics_device.type),
                         ("warp", "cpu", "cpu"))

        config = dict(self.config, device="cpu", physics_backend="warp", physics_device="cuda")
        with patch("robots.conti.modular_train.torch.cuda.is_available", return_value=True), \
             patch("robots.conti.modular_train.torch.cuda.current_device", return_value=2):
            backend, policy_device, physics_device = _resolve_backend_devices(config)
        self.assertEqual((backend, policy_device.type, str(physics_device)),
                         ("warp", "cpu", "cuda:2"))

        config = dict(self.config, device="cuda", physics_backend="mujoco-cpu",
                      physics_device="cpu")
        with patch("robots.conti.modular_train.torch.cuda.is_available", return_value=True):
            backend, policy_device, physics_device = _resolve_backend_devices(config)
        self.assertEqual((backend, policy_device.type, physics_device.type),
                         ("mujoco-cpu", "cuda", "cpu"))

    def test_cpu_physics_rejects_cuda_physics_device(self):
        config = dict(self.config, device="cpu", physics_backend="mujoco-cpu",
                      physics_device="cuda")
        with patch("robots.conti.modular_train.torch.cuda.is_available", return_value=True), \
             patch("robots.conti.modular_train.torch.cuda.current_device", return_value=0):
            with self.assertRaisesRegex(ValueError, "MuJoCo CPU backend requires"):
                _resolve_backend_devices(config)


if __name__ == "__main__":
    unittest.main()
