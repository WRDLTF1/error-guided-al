"""Tiny CPU checks; none of these synthetic results are experiment evidence."""

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from tailrisk_al.acquisition import AcquisitionConfig, cross_fitted_residuals, branch_latent_features
from tailrisk_al.fno_acquisition_model import FNOALConfig, FlatInputFNO
from tailrisk_al.fno_model import prepare_fno_inputs
from tailrisk_al.model import train_model
from tailrisk_al.run_burgers import main as run_shared
from tailrisk_al.run_fno_acquisition import METHODS, BUDGETS, command_for, configs, stage_path, validate_stage


class FNOAcquisitionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(3)
        self.a = rng.normal(size=(36, 16)).astype(np.float32)
        self.u = (0.5 * self.a + 0.1).astype(np.float32)
        self.x = np.linspace(0, 1, 16).astype(np.float32)
        self.mean = np.zeros((1, 16), dtype=np.float32)
        self.std = np.ones((1, 16), dtype=np.float32)
        self.config = FNOALConfig(epochs=1, batch_size=6, width=4, layers=1,
                                  modes1=3, field_shape=(16,), projection_width=8,
                                  eval_every=1, log_every=1)

    def test_adapter_matches_multichannel_and_2d_preparation(self):
        for shape, channels in [((8,), 3), ((4, 4), 1)]:
            n = int(np.prod(shape))
            if len(shape) == 1:
                grid = np.linspace(0, 1, n).astype(np.float32)
                x = np.column_stack((np.tile(grid, channels), np.repeat(np.eye(channels), n, axis=0)))
            else:
                grid = np.stack(np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 4), indexing="ij"), -1).reshape(-1, 2).astype(np.float32)
                x = grid
            values = np.random.default_rng(1).normal(size=(2, n * channels + 2)).astype(np.float32)
            cfg = replace(self.config, field_shape=shape, field_channels=channels,
                          output_channels=channels, modes2=2 if len(shape) == 2 else 0)
            model = FlatInputFNO(values.shape[1], x, cfg)
            expected = prepare_fno_inputs(values, grid, n * channels, shape,
                                          np.zeros_like(values[:1]), np.ones_like(values[:1]), channels)
            np.testing.assert_allclose(model.grid_inputs(torch.from_numpy(values)).numpy(), expected)
            self.assertEqual(model(torch.from_numpy(values)).shape, (2, n * channels))

    def test_monitor_cannot_change_probe_weights(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(temp) / "monitor.npz"
            np.savez(path, val_a=self.a[24:], val_u=self.u[24:] * 100)
            common = (self.a, self.u, self.x, np.arange(12), self.mean, self.std)
            plain, _ = train_model(*common, self.config, 17, torch.device("cpu"))
            monitored, history = train_model(*common, replace(self.config, monitor_data=str(path), audit_dir=temp),
                                             17, torch.device("cpu"))
            for key, value in plain.state_dict().items():
                torch.testing.assert_close(value, monitored.state_dict()[key], rtol=0, atol=0)
            self.assertEqual(history["checkpoint_rule"], "last_epoch")
            self.assertIn("val_relative_l2", history["history"][-1])
            self.assertEqual(len(list(Path(temp).glob("seed*.json"))), 1)

    def test_three_oof_probes_are_fno_and_exclude_holdouts(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            cfg = replace(self.config, audit_dir=temp)
            residual, models, folds = cross_fitted_residuals(
                self.a, self.u, self.x, np.arange(12), self.mean, self.std,
                cfg, AcquisitionConfig(), 7, torch.device("cpu"))
            self.assertTrue(np.isfinite(residual).all())
            self.assertTrue(all(isinstance(m, FlatInputFNO) for m in models))
            for fold in range(3):
                audit = next(Path(temp).glob(f"seed{7 + 1009 * (fold + 1)}_*.json"))
                trained = json.loads(audit.read_text())["train_indices"]
                self.assertFalse(set(trained) & set(np.flatnonzero(folds == fold)))
            latent = branch_latent_features(models[0], self.a, self.mean, self.std, 6, torch.device("cpu"))
            self.assertEqual(latent.shape, (36, 4))
            np.testing.assert_allclose(np.linalg.norm(latent, axis=1), 1, atol=1e-6)

    def test_shared_six_method_runner_and_resume(self):
        data = SimpleNamespace(train_a=self.a, train_u=self.u, x=self.x,
                               val_a=self.a[:6], val_u=self.u[:6], test_a=self.a[6:12],
                               test_u=self.u[6:12], train_regime=np.arange(36) % 3,
                               val_regime=np.arange(6) % 3, test_regime=np.arange(6) % 3,
                               input_field_dim=16, input_field_shape=(16,))
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            monitor = Path(temp) / "monitor.npz"
            np.savez(monitor, val_a=data.val_a, val_u=data.val_u)
            common = ["run", "--data", str(monitor), "--methods", *METHODS,
                      "--architecture", "fno", "--initial_n", "12", "--query_size", "6",
                      "--clusters", "3", "--folds", "3", "--probe_epochs", "1",
                      "--final_epochs", "1", "--final_eval_every", "1", "--batch_size", "6",
                      "--width", "4", "--fno_modes", "3", "--device", "cpu",
                      "--skip_oracle_diagnostics"]
            first, second = Path(temp) / "first", Path(temp) / "second"
            with patch("sys.argv", common + ["--output_dir", str(first), "--budgets", "18"]):
                run_shared(dataset_loader=lambda _: data)
            with patch("sys.argv", common + ["--output_dir", str(second), "--budgets", "24",
                                            "--resume_dir", str(first), "--resume_budget", "18"]):
                run_shared(dataset_loader=lambda _: data)
            for method in METHODS:
                p1 = json.loads((first / method / "budget_18/result.json").read_text())
                p2 = json.loads((second / method / "budget_24/result.json").read_text())
                self.assertTrue(set(p1["selected_indices"]) < set(p2["selected_indices"]))
                self.assertEqual(p2["architecture"], "fno")
                self.assertEqual(p2["training"]["checkpoint_rule"], "best_validation")
                checkpoint = torch.load(second / method / "budget_24/model.pt", weights_only=False)
                self.assertTrue(any(k.startswith("operator.spectral") for k in checkpoint["model"]))

    def test_suite_commands_freeze_budgets_and_backend(self):
        self.assertEqual(BUDGETS, (512, 1024))
        job = dict(pde="cns", seed=44, data="cns.npz", method=METHODS[-1],
                   field_shape=[128], field_channels=3, output_channels=3)
        cmd = command_for(Path("output"), job, 1024, "cuda")
        self.assertEqual(cmd[cmd.index("--architecture") + 1], "fno")
        self.assertEqual(cmd[cmd.index("--resume_budget") + 1], "512")
        probe, final = configs(job, Path("output"))
        self.assertEqual((probe.epochs, final.epochs, final.padding), (150, 800, 4))

    def test_stage_validator_accepts_real_traces_and_rejects_probe_contamination(self):
        # Real 256/256 round boundaries but synthetic 16-point fields and ONE
        # epoch only. Exercise the production stage audit without PDE training.
        rng = np.random.default_rng(81)
        a = rng.normal(size=(1100, 16)).astype(np.float32)
        u = a * 0.5 + 0.1
        data = SimpleNamespace(train_a=a, train_u=u, x=self.x,
                               val_a=self.a[:6], val_u=self.u[:6], test_a=self.a[6:12],
                               test_u=self.u[6:12], train_regime=np.arange(1100) % 3,
                               val_regime=np.arange(6) % 3, test_regime=np.arange(6) % 3,
                               input_field_dim=16, input_field_shape=(16,))
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            monitor = root / "monitor.npz"
            np.savez(monitor, val_a=data.val_a, val_u=data.val_u)
            job = dict(pde="ce", seed=42, data=str(monitor), method=METHODS[-1],
                       field_shape=[16], field_channels=1, output_channels=1, pool_size=1100)
            def tiny_configs(job, stage):
                probe, final = configs(job, stage)
                return (replace(probe, epochs=1, width=4, modes1=3),
                        replace(final, epochs=1, width=4, modes1=3))
            with patch("tailrisk_al.run_fno_acquisition.configs", side_effect=tiny_configs):
                for budget in BUDGETS:
                    command = command_for(root, job, budget, "cpu")
                    command[command.index("--width") + 1] = "4"
                    with patch("sys.argv", ["run", *command[3:], "--skip_oracle_diagnostics"]):
                        run_shared(dataset_loader=lambda _: data)
                    self.assertTrue(validate_stage(root, job, budget))
                audit = next((stage_path(root, job, 1024) / "probe_audits").glob("seed*.json"))
                payload = json.loads(audit.read_text())
                payload["train_indices"] = []
                audit.write_text(json.dumps(payload))
                with self.assertRaisesRegex(ValueError, "training/fold audit"):
                    validate_stage(root, job, 1024)


if __name__ == "__main__":
    unittest.main()
