"""Cheap regression checks for the one-factor allocation intervention."""
import unittest
import contextlib
import io
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from tailrisk_al import acquisition as acq
from tailrisk_al.model import TrainConfig
from tailrisk_al.run_allocation_control import build_jobs, METHOD
from tailrisk_al.run_component_ablations import command_for
from tailrisk_al.run_burgers import main as run_shared


class AllocationControlTests(unittest.TestCase):
    def test_shared_cli_dispatch_one_epoch_cpu(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(3)
        a = rng.normal(size=(48, 16)).astype(np.float32)
        u = (.5*a+.1).astype(np.float32)
        data = SimpleNamespace(train_a=a[:36], train_u=u[:36],
            x=np.linspace(0, 1, 16).astype(np.float32),
            val_a=a[36:42], val_u=u[36:42], test_a=a[42:], test_u=u[42:],
            train_regime=np.arange(36)%3, val_regime=np.arange(6)%3,
            test_regime=np.arange(6)%3, input_field_dim=16, input_field_shape=(16,))
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            argv = ["run", "--output_dir", temp, "--methods", METHOD,
                "--initial_n", "12", "--query_size", "6", "--budgets", "18",
                "--clusters", "3", "--probe_epochs", "1", "--final_epochs", "1",
                "--final_eval_every", "1", "--batch_size", "6", "--width", "8",
                "--latent_dim", "4", "--device", "cpu", "--skip_oracle_diagnostics"]
            with patch("sys.argv", argv):
                run_shared(dataset_loader=lambda _: data)
            root = Path(temp)/METHOD
            result = json.loads((root/"budget_18/result.json").read_text())
            d = json.loads((root/"round_01.json").read_text())["diagnostics"]
            self.assertEqual(result["method"], METHOD)
            self.assertEqual(len(set(result["selected_indices"])), 18)
            self.assertEqual(d["allocator"], "static_mass_only")
            self.assertEqual(d["within_selector"], "risk_weighted_coverage")
            self.assertTrue(np.isfinite(result["test"]["relative_l2_cvar90"]))

    def test_registered_grid_is_only_twelve_1024_jobs(self):
        jobs = build_jobs()
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({j.name for j in jobs}), 12)
        self.assertEqual({j.method for j in jobs}, {METHOD})
        self.assertEqual({j.clusters for j in jobs}, {10})
        self.assertEqual({j.seed for j in jobs}, {42, 43, 44})
        for job in jobs:
            command = command_for(Path("unused"), job, "cuda")
            self.assertEqual(command[command.index("--budgets")+1], "1024")
            self.assertEqual(command[command.index("--methods")+1], METHOD)
            self.assertEqual(job.eval_every, 40 if job.pde == "burgers" else 20)

    def _run(self, allocator, risk_scale=1., oracle=False):
        rng = np.random.default_rng(42)
        features = rng.normal(size=(80, 5)).astype(np.float32)
        clusters = np.repeat(np.arange(4), 20)
        labeled = np.array([0, 1, 20, 21, 40, 60])
        risk = (np.repeat([.1, .3, 1., 3.], 20) + np.arange(80)*.0001)*risk_scale
        part = SimpleNamespace(train_features=features, train_clusters=clusters,
                               target_mass=np.array([.4, .3, .2, .1]))
        with patch.object(acq, "cross_fitted_residuals", return_value=(
                np.ones(6), [], np.array([0, 1, 2, 0, 1, 2]))), \
             patch.object(acq, "fit_risk_predictor", return_value=SimpleNamespace(
                 predict=lambda x: risk.copy())), \
             patch.object(acq, "clipped_risk_weighted_coverage",
                          wraps=acq.clipped_risk_weighted_coverage) as coverage, \
             patch.object(acq, "signal_diagnostics", return_value={"offline_only": True}) as diagnostic:
            selected, d, trace = acq.residual_tail_batch(
                features, np.zeros((80, 3)), np.arange(3), labeled, part,
                np.zeros(5), np.ones(5), 16, TrainConfig(epochs=1),
                replace(acq.AcquisitionConfig(), clusters=4), 42, torch.device("cpu"),
                run_oracle_diagnostics=oracle, allocator=allocator)
            np.testing.assert_array_equal(coverage.call_args.args[1], risk)
            self.assertEqual(diagnostic.call_count, int(oracle))
        self.assertEqual(len(np.unique(selected)), 16)
        self.assertEqual(len(np.intersect1d(labeled, selected)), 0)
        return selected, d, trace, part

    def test_only_allocation_risk_is_removed(self):
        _, full, full_trace, _ = self._run("static_risk_mass")
        _, control, trace, part = self._run("static_mass_only")
        self.assertNotEqual(full["quotas"], control["quotas"])
        self.assertEqual(full["region_risk"], control["region_risk"])
        np.testing.assert_array_equal(full_trace["predicted_candidate_risk"], trace["predicted_candidate_risk"])
        expected = acq.allocate_static_tail_budget(trace["candidate_clusters"], np.ones(4),
            part.target_mass, 16, replace(acq.AcquisitionConfig(), clusters=4))
        np.testing.assert_array_equal(expected, control["quotas"])
        self.assertEqual(control["within_selector"], "risk_weighted_coverage")
        self.assertEqual(control["risk_signal"], "residual_predictor")
        self.assertEqual(control["allocator"], "static_mass_only")

    def test_oracle_diagnostics_do_not_change_selection(self):
        without, _, _, _ = self._run("static_mass_only", oracle=False)
        with_oracle, _, _, _ = self._run("static_mass_only", oracle=True)
        np.testing.assert_array_equal(without, with_oracle)

    def test_mass_quotas_do_not_depend_on_candidate_risk_scale(self):
        _, first, _, _ = self._run("static_mass_only", risk_scale=1.)
        _, second, _, _ = self._run("static_mass_only", risk_scale=10.)
        self.assertEqual(first["quotas"], second["quotas"])
        self.assertNotEqual(first["region_risk"], second["region_risk"])


if __name__ == "__main__":
    unittest.main()
