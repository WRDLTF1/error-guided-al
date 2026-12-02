from __future__ import annotations

import unittest

import numpy as np
import torch

from tailrisk_al.fno_acquisition_model import FNOALConfig, FlatInputFNO
from tailrisk_al.fno_learned_uq_acquisition import top_uncertainty, train_probe
from tailrisk_al.fno_predictive_uq import PredictiveUQFNO, gaussian_function_nll
from tailrisk_al.model import seed_everything


class FNOFunctionUQTests(unittest.TestCase):
    def _check_mean_matches(self, shape, input_channels, field_channels,
                            output_channels, modes2=0, x=None):
        if x is None:
            x = np.linspace(0, 1, int(np.prod(shape)), dtype=np.float32)
        config = FNOALConfig(epochs=2, batch_size=2, width=4, layers=2,
            modes1=2, modes2=modes2, padding=0, projection_width=8,
            field_shape=shape, field_channels=field_channels,
            output_channels=output_channels)
        seed_everything(17)
        base = FlatInputFNO(input_channels, x, config).eval()
        seed_everything(17)
        uq = PredictiveUQFNO(input_channels, x, config, uncertainty_width=5).eval()
        inputs = torch.randn(2, input_channels)
        with torch.no_grad():
            expected = base(inputs)
            actual, log_sigma = uq(inputs)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(log_sigma.shape, (2,))
        self.assertTrue(torch.equal(log_sigma, torch.zeros_like(log_sigma)))

    def test_mean_branch_matches_frozen_flat_fno_1d_and_2d(self):
        self._check_mean_matches((16,), 18, 1, 1)
        self._check_mean_matches((8, 8), 64, 1, 1, modes2=3,
                                 x=np.stack(np.meshgrid(np.linspace(0, 1, 8),
                                     np.linspace(0, 1, 8), indexing="ij"), axis=-1)
                                     .astype(np.float32).reshape(-1, 2))

    def test_cns_style_channel_major_output_layout(self):
        coords = np.zeros((16 * 3, 2), dtype=np.float32)
        coords[:16, 0] = np.linspace(0, 1, 16)
        coords[16:32, 0] = np.linspace(0, 1, 16)
        coords[32:, 0] = np.linspace(0, 1, 16)
        coords[16:32, 1] = 1
        coords[32:, 1] = 2
        self._check_mean_matches((16,), 16 * 3, 3, 3, x=coords)

    def test_nll_has_finite_gradients(self):
        mean = torch.randn(3, 12, requires_grad=True)
        log_sigma = torch.randn(3, requires_grad=True)
        target = torch.randn(3, 12)
        loss = gaussian_function_nll(mean, log_sigma, target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(mean.grad).all())
        self.assertTrue(torch.isfinite(log_sigma.grad).all())

    def test_uncertainty_ties_are_stable_by_pool_index(self):
        selected = top_uncertainty(np.array([8, 2, 4, 1]),
                                   np.array([.9, .9, .7, .9]), 3)
        np.testing.assert_array_equal(selected, [1, 2, 8])

    def test_small_probe_training_uses_only_given_labeled_indices(self):
        rng = np.random.default_rng(5)
        train_a = rng.normal(size=(7, 16)).astype(np.float32)
        train_u = rng.normal(size=(7, 16)).astype(np.float32)
        x = np.linspace(0, 1, 16, dtype=np.float32)
        config = FNOALConfig(epochs=2, batch_size=2, learning_rate=1e-3,
            weight_decay=1e-6, width=4, layers=2, modes1=2, projection_width=8,
            field_shape=(16,), field_channels=1, output_channels=1)
        seed_everything(9)
        model = PredictiveUQFNO(16, x, config, uncertainty_width=5)
        stats = train_probe(model, train_a, train_u, np.array([0, 2, 4]),
                            train_a[:1].mean(axis=0, keepdims=True),
                            np.ones((1, 16), dtype=np.float32), config, 9,
                            torch.device("cpu"))
        self.assertEqual(stats["n"], 3)
        self.assertEqual(stats["gradient_updates"], 4)
        self.assertEqual(len(stats["history"]), 2)
        self.assertTrue(all(np.isfinite(row["train_nll"]) for row in stats["history"]))


if __name__ == "__main__":
    unittest.main()
