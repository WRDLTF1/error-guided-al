from __future__ import annotations

import unittest

import numpy as np
import torch

from tailrisk_al.audit_convergence import load_fixed_selection
from tailrisk_al.acquisition import (
    AcquisitionConfig,
    allocate_static_tail_budget,
    allocate_tail_budget,
    allocate_target_mass_budget,
    allocate_weighted_cluster_budget,
    balance_parameter_feature_block,
    farthest_first_within_clusters,
    fit_region_partition,
    highest_risk_within_clusters,
    random_within_clusters,
    rank_product_within_clusters,
    power_sample_without_replacement,
    regression_badge_embeddings,
    select_badge_kmeans_plus_plus,
    select_coreset_farthest_first,
    select_kmeans_representatives,
    select_lcmd_representatives,
    stable_input_features,
    weighted_cvar,
)
from tailrisk_al.burgers_data import (
    assemble_nested_training_pool,
    generate_nested_profile_dataset,
    sample_initial_condition,
    solve_burgers_batch,
)
from tailrisk_al.ce_data import sample_initial_condition as sample_ce_initial_condition
from tailrisk_al.ce_data import solve_ce_batch
from tailrisk_al.cns_data import (
    CNSSource,
    CNS_SOURCES,
    _download_one,
    load_dataset as load_cns_dataset,
    prepare_cns_dataset,
)
from tailrisk_al.darcy_data import (
    darcy_system,
    generate_dataset as generate_darcy_dataset,
    sample_log_permeability,
    solve_darcy,
)
from tailrisk_al.fno_model import FNOConfig, FNOOperator, prepare_fno_inputs
from tailrisk_al.model import DeepONet1D, predict
from tailrisk_al.run_fno_transfer import load_source_selection
from tailrisk_al.run_burgers import replay_random_rng, validate_protocol
from tailrisk_al.run_component_ablations import (
    METHODS as COMPONENT_ABLATION_METHODS,
    build_jobs as build_component_ablation_jobs,
)
from tailrisk_al.run_parameter_sensitivity import (
    SENSITIVITY_CONFIGS,
    build_jobs as build_parameter_sensitivity_jobs,
)


class TailRiskCoreTests(unittest.TestCase):
    def test_parameter_sensitivity_jobs_are_one_factor_at_a_time(self) -> None:
        jobs = build_parameter_sensitivity_jobs()
        self.assertEqual(len(jobs), 4 * 3 * 4)
        self.assertEqual(len({job.name for job in jobs}), len(jobs))
        settings = {
            (config.clusters, config.risk_quantile)
            for config in SENSITIVITY_CONFIGS
        }
        self.assertEqual(
            settings,
            {(10, 0.80), (10, 0.95), (5, 0.90), (20, 0.90)},
        )
        for clusters, risk_quantile in settings:
            changed = int(clusters != 10) + int(risk_quantile != 0.90)
            self.assertEqual(changed, 1)
        for job in jobs:
            self.assertEqual(job.eval_every, 40 if job.pde == "burgers" else 20)

    def test_component_ablation_jobs_cover_the_frozen_grid(self) -> None:
        jobs = build_component_ablation_jobs()
        self.assertEqual(len(jobs), 4 * 3 * 4)
        self.assertEqual(len({job.name for job in jobs}), len(jobs))
        self.assertEqual({job.method for job in jobs}, set(COMPONENT_ABLATION_METHODS))
        for job in jobs:
            expected_clusters = (
                1 if job.method == "residual_tail_static_no_clustering" else 10
            )
            self.assertEqual(job.clusters, expected_clusters)
            self.assertEqual(job.eval_every, 40 if job.pde == "burgers" else 20)

    def test_highest_risk_ablation_respects_quotas_and_ties(self) -> None:
        risks = np.asarray([0.0, 4.0, 4.0, 2.0, 1.0, 3.0])
        clusters = np.asarray([0, 0, 0, 0, 1, 1])
        candidates = np.asarray([5, 4, 3, 2, 1], dtype=np.int64)
        quotas = np.asarray([2, 1], dtype=np.int64)
        selected = highest_risk_within_clusters(
            risks, clusters, candidates, quotas
        )
        # Equal-risk candidates 1 and 2 use the smaller index as tie-break.
        np.testing.assert_array_equal(selected, np.asarray([1, 2, 5]))
        np.testing.assert_array_equal(
            np.bincount(clusters[selected], minlength=2), quotas
        )

    def test_sbal_power_sampling_is_deterministic_unique_and_handles_zeros(self) -> None:
        scores = np.asarray([0.0, 1.0, 2.0, 4.0, 8.0], dtype=np.float64)
        first = power_sample_without_replacement(scores, total=3, seed=42, beta=1.0)
        second = power_sample_without_replacement(scores, total=3, seed=42, beta=1.0)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(np.unique(first).size, 3)
        self.assertTrue(np.all((first >= 0) & (first < scores.size)))
        fallback = power_sample_without_replacement(
            np.asarray([1.0, 0.0, 0.0]), total=3, seed=7, beta=1.0
        )
        np.testing.assert_array_equal(np.sort(fallback), np.arange(3))

    def test_cfrd_proportional_allocation_and_farthest_first(self) -> None:
        quotas = allocate_weighted_cluster_budget(
            weights=np.asarray([4.0, 2.0]),
            available=np.asarray([10, 10]),
            total=4,
        )
        np.testing.assert_array_equal(quotas, np.asarray([3, 1]))
        constrained = allocate_weighted_cluster_budget(
            weights=np.asarray([4.0, 2.0]),
            available=np.asarray([1, 4]),
            total=4,
        )
        np.testing.assert_array_equal(constrained, np.asarray([1, 3]))
        selected = farthest_first_within_clusters(
            features=np.asarray([[0.0], [1.0], [3.0], [10.0], [11.0]]),
            clusters=np.asarray([0, 0, 0, 1, 1]),
            labeled=np.asarray([0, 3]),
            candidates=np.asarray([1, 2, 4]),
            quotas=np.asarray([2, 1]),
        )
        np.testing.assert_array_equal(selected, np.asarray([1, 2, 4]))

    def test_rgd_rank_product_is_deterministic_and_respects_quotas(self) -> None:
        features = np.asarray([[0.0], [1.0], [2.0], [4.0], [10.0], [12.0]])
        clusters = np.asarray([0, 0, 0, 0, 1, 1])
        labeled = np.asarray([0], dtype=np.int64)
        candidates = np.asarray([1, 2, 3, 4, 5], dtype=np.int64)
        risks = np.asarray([0.0, 3.0, 2.0, 1.0, 0.5, 2.0])
        quotas = np.asarray([2, 1], dtype=np.int64)
        first = rank_product_within_clusters(
            features, risks, clusters, labeled, candidates, quotas
        )
        second = rank_product_within_clusters(
            features, risks, clusters, labeled, candidates, quotas
        )
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.size, 3)
        self.assertEqual(np.unique(first).size, 3)
        np.testing.assert_array_equal(
            np.bincount(clusters[first], minlength=2), quotas
        )
        # Cluster 1 has no labeled anchor, so its highest-risk candidate starts it.
        self.assertIn(5, first.tolist())

    def test_cns_download_retries_tls_failure_and_keeps_checksum(self) -> None:
        import hashlib
        import io
        import tempfile
        import urllib.error
        from pathlib import Path
        from unittest.mock import patch

        payload = b"pdebench-cns-test-payload"
        source = CNSSource(
            filename="tiny.hdf5",
            url="https://example.invalid/tiny.hdf5",
            md5=hashlib.md5(payload).hexdigest(),
            eta=0.1,
            boundary="periodic",
            initial_condition="random",
        )

        class FakeResponse(io.BytesIO):
            status = 200

            def __init__(self, content: bytes):
                super().__init__(content)
                self.headers = {"Content-Length": str(len(content))}

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                self.close()

        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "tailrisk_al.cns_data.urllib.request.urlopen",
                side_effect=[
                    urllib.error.URLError("TLS connection closed"),
                    FakeResponse(payload),
                ],
            ), patch("tailrisk_al.cns_data.time.sleep") as sleep:
                path = _download_one(
                    source, Path(directory), max_retries=3, prefer_curl=False
                )
            self.assertEqual(path.read_bytes(), payload)
            sleep.assert_called_once()

    def test_cns_adapter_builds_disjoint_multichannel_operator_dataset(self) -> None:
        import tempfile
        from pathlib import Path

        import h5py

        with tempfile.TemporaryDirectory() as directory:
            raw_dir = Path(directory) / "raw"
            raw_dir.mkdir()
            source_n, nt, nx = 12, 4, 8
            spatial_x = np.linspace(0.0, 1.0, nx, endpoint=False, dtype=np.float32)
            time = np.linspace(0.0, 1.0, nt, dtype=np.float32)
            for regime, source in enumerate(CNS_SOURCES):
                with h5py.File(raw_dir / source.filename, "w") as handle:
                    base = np.arange(source_n * nt * nx, dtype=np.float32).reshape(
                        source_n, nt, nx
                    )
                    handle.create_dataset("density", data=1.0 + base + regime)
                    handle.create_dataset("pressure", data=2.0 + 0.5 * base + regime)
                    handle.create_dataset("Vx", data=-1.0 + 0.1 * base + regime)
                    handle.create_dataset("x-coordinate", data=spatial_x)
                    handle.create_dataset("t-coordinate", data=time)
            output = Path(directory) / "cns_smoke.npz"
            prepare_cns_dataset(
                raw_dir,
                output,
                train_n=10,
                val_n=5,
                test_n=5,
                spatial_stride=2,
                target_time=1.0,
                seed=42,
                verify_md5=False,
            )
            data = load_cns_dataset(output)
            self.assertEqual(data.input_field_channels, 3)
            self.assertEqual(data.input_field_dim, 12)
            self.assertEqual(data.train_a.shape, (10, 15))
            self.assertEqual(data.train_u.shape, (10, 12))
            self.assertEqual(data.x.shape, (12, 4))
            self.assertEqual(data.normalization, "per_channel_train_input_rms_no_centering")
            self.assertEqual(data.channel_scales.shape, (3,))
            normalized_train_state = data.train_a[:, : data.input_field_dim].reshape(10, 3, -1)
            np.testing.assert_allclose(
                np.sqrt(np.mean(normalized_train_state.astype(np.float64) ** 2, axis=(0, 2))),
                np.ones(3),
                rtol=1.0e-6,
            )
            np.testing.assert_array_equal(
                np.bincount(data.train_regime, minlength=5),
                np.asarray([5, 2, 1, 1, 1]),
            )
            np.testing.assert_array_equal(
                np.bincount(data.val_regime, minlength=5), np.ones(5, dtype=int)
            )
            train_keys = set(zip(data.train_regime.tolist(), data.train_source_index.tolist()))
            val_keys = set(zip(data.val_regime.tolist(), data.val_source_index.tolist()))
            test_keys = set(zip(data.test_regime.tolist(), data.test_source_index.tolist()))
            self.assertFalse(train_keys & val_keys)
            self.assertFalse(train_keys & test_keys)
            self.assertFalse(val_keys & test_keys)
            partition = fit_region_partition(
                data.train_a,
                data.val_a,
                AcquisitionConfig(clusters=2, spectral_modes=2),
                seed=42,
                field_dim=data.input_field_dim,
                field_shape=data.input_field_shape,
                field_channels=data.input_field_channels,
            )
            self.assertEqual(partition.train_features.shape[0], 10)
            self.assertAlmostEqual(float(partition.target_mass.sum()), 1.0)
            model = DeepONet1D(
                branch_dim=data.train_a.shape[1],
                width=8,
                depth=1,
                latent_dim=4,
                trunk_dim=data.x.shape[1],
            )
            prediction = predict(
                model,
                data.test_a,
                data.x,
                data.train_a.mean(axis=0, keepdims=True),
                np.maximum(data.train_a.std(axis=0, keepdims=True), 1.0e-6),
                batch_size=5,
                device=torch.device("cpu"),
            )
            self.assertEqual(prediction.shape, data.test_u.shape)

    def test_multichannel_stable_features_do_not_fft_across_channel_boundaries(self) -> None:
        rng = np.random.default_rng(73)
        fields = rng.normal(size=(6, 3, 16)).astype(np.float32)
        parameters = rng.normal(size=(6, 2)).astype(np.float32)
        inputs = np.concatenate([fields.reshape(6, -1), parameters], axis=1)
        features = stable_input_features(
            inputs,
            spectral_modes=6,
            field_dim=48,
            field_shape=(16,),
            field_channels=3,
        )
        # Per channel: six spectral amplitudes plus seven descriptors; the two
        # context parameters each appear raw and signed-log transformed.
        self.assertEqual(features.shape, (6, 3 * 13 + 4))
        self.assertTrue(np.isfinite(features).all())

    def test_fno_forward_supports_1d_parameters_and_2d_fields(self) -> None:
        rng = np.random.default_rng(71)
        one_d_inputs = rng.normal(size=(5, 19)).astype(np.float32)
        one_d = prepare_fno_inputs(
            one_d_inputs,
            np.linspace(0.0, 1.0, 16, endpoint=False, dtype=np.float32),
            field_dim=16,
            field_shape=(16,),
            input_mean=np.zeros((1, 19), dtype=np.float32),
            input_std=np.ones((1, 19), dtype=np.float32),
        )
        self.assertEqual(one_d.shape, (5, 16, 5))
        one_d_model = FNOOperator(
            spatial_dim=1,
            input_channels=5,
            config=FNOConfig(width=8, layers=2, modes1=4, projection_width=8),
        )
        one_d_prediction = one_d_model(torch.from_numpy(one_d))
        self.assertEqual(tuple(one_d_prediction.shape), (5, 16))
        self.assertTrue(torch.isfinite(one_d_prediction).all())

        two_d_inputs = rng.normal(size=(3, 64)).astype(np.float32)
        axis = np.linspace(0.0, 1.0, 8, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(axis, axis, indexing="ij")
        coordinates = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=1)
        two_d = prepare_fno_inputs(
            two_d_inputs,
            coordinates,
            field_dim=64,
            field_shape=(8, 8),
            input_mean=np.zeros((1, 64), dtype=np.float32),
            input_std=np.ones((1, 64), dtype=np.float32),
        )
        self.assertEqual(two_d.shape, (3, 8, 8, 3))
        two_d_model = FNOOperator(
            spatial_dim=2,
            input_channels=3,
            config=FNOConfig(
                width=8,
                layers=2,
                modes1=3,
                modes2=3,
                padding=2,
                projection_width=8,
            ),
        )
        two_d_prediction = two_d_model(torch.from_numpy(two_d))
        self.assertEqual(tuple(two_d_prediction.shape), (3, 64))
        self.assertTrue(torch.isfinite(two_d_prediction).all())

    def test_fno_source_loader_enforces_method_seed_and_unique_budget(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(
                json.dumps(
                    {
                        "method": "random",
                        "seed": 42,
                        "budget": 3,
                        "selected_indices": [2, 0, 1],
                    }
                ),
                encoding="utf-8",
            )
            selected, _ = load_source_selection(
                path,
                expected_method="random",
                expected_seed=42,
                pool_size=5,
                expected_budget=3,
            )
            np.testing.assert_array_equal(selected, np.asarray([0, 1, 2]))
            with self.assertRaises(ValueError):
                load_source_selection(
                    path,
                    expected_method="residual_tail",
                    expected_seed=42,
                    pool_size=5,
                    expected_budget=3,
                )

    def test_darcy_solver_is_finite_positive_and_satisfies_system(self) -> None:
        rng = np.random.default_rng(59)
        for regime in range(5):
            log_permeability = sample_log_permeability(regime, 8, rng)
            solution = solve_darcy(log_permeability)
            matrix, forcing = darcy_system(log_permeability)
            relative_residual = np.linalg.norm(matrix @ solution - forcing) / np.linalg.norm(
                forcing
            )
            self.assertEqual(solution.shape, (64,))
            self.assertTrue(np.isfinite(solution).all())
            self.assertGreater(float(solution.min()), 0.0)
            self.assertLess(float(relative_residual), 2.0e-5)

    def test_darcy_dataset_has_balanced_evaluation_and_2d_coordinates(self) -> None:
        import argparse
        import tempfile
        from pathlib import Path

        from tailrisk_al.burgers_data import load_dataset

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "darcy_smoke.npz"
            generate_darcy_dataset(
                argparse.Namespace(
                    output=str(output),
                    imbalance="medium",
                    train_n=20,
                    val_n=10,
                    test_n=10,
                    nx=6,
                    solver_batch_size=40,
                    seed=42,
                )
            )
            data = load_dataset(output)
            self.assertEqual(data.input_field_dim, 36)
            self.assertEqual(data.input_field_shape, (6, 6))
            self.assertEqual(data.x.shape, (36, 2))
            np.testing.assert_array_equal(
                np.bincount(data.train_regime, minlength=5),
                np.asarray([10, 5, 2, 2, 1]),
            )
            np.testing.assert_array_equal(
                np.bincount(data.val_regime, minlength=5), np.repeat(2, 5)
            )
            np.testing.assert_array_equal(
                np.bincount(data.test_regime, minlength=5), np.repeat(2, 5)
            )
            self.assertTrue(np.isfinite(data.train_u).all())

    def test_stable_2d_features_and_deeponet_trunk(self) -> None:
        rng = np.random.default_rng(61)
        fields = rng.normal(size=(7, 36)).astype(np.float32)
        features = stable_input_features(
            fields,
            spectral_modes=12,
            field_dim=36,
            field_shape=(6, 6),
        )
        self.assertEqual(features.shape, (7, 19))
        self.assertTrue(np.isfinite(features).all())
        coordinates = rng.uniform(size=(36, 2)).astype(np.float32)
        model = DeepONet1D(
            branch_dim=36,
            width=8,
            depth=1,
            latent_dim=4,
            trunk_dim=2,
        )
        prediction = predict(
            model,
            fields,
            coordinates,
            np.zeros((1, 36), dtype=np.float32),
            np.ones((1, 36), dtype=np.float32),
            batch_size=4,
            device=torch.device("cpu"),
        )
        self.assertEqual(prediction.shape, (7, 36))

    def test_ce_solver_is_finite_and_preserves_mean(self) -> None:
        x = np.linspace(0.0, 16.0, 64, endpoint=False)
        rng = np.random.default_rng(19)
        initial = np.stack([sample_ce_initial_condition(x, rng) for _ in range(5)])
        parameters = np.asarray(
            [
                [0.2, 0.3, 0.02],
                [1.0, 0.2, 0.05],
                [2.5, 0.08, 0.03],
                [2.0, 0.01, 0.7],
                [2.2, 0.08, 0.3],
            ],
            dtype=np.float32,
        )
        solution = solve_ce_batch(
            initial,
            parameters,
            length=16.0,
            final_time=0.05,
            dt=0.0025,
        )
        self.assertTrue(np.isfinite(solution).all())
        np.testing.assert_allclose(solution.mean(axis=1), initial.mean(axis=1), atol=1.0e-5)

    def test_stable_features_include_equation_parameters(self) -> None:
        rng = np.random.default_rng(23)
        fields = rng.normal(size=(8, 64)).astype(np.float32)
        parameters = rng.uniform(size=(8, 3)).astype(np.float32)
        inputs = np.concatenate([fields, parameters], axis=1)
        features = stable_input_features(inputs, spectral_modes=12, field_dim=64)
        self.assertEqual(features.shape, (8, 25))
        self.assertTrue(np.isfinite(features).all())

    def test_parameter_feature_block_has_balanced_total_weight(self) -> None:
        features = np.ones((2, 25), dtype=np.float32)
        balanced = balance_parameter_feature_block(features, parameter_count=3)
        field_energy = np.sum(balanced[0, :-6] ** 2)
        parameter_energy = np.sum(balanced[0, -6:] ** 2)
        self.assertAlmostEqual(float(field_energy), float(parameter_energy), places=5)

    def test_fixed_selection_loader_rejects_duplicate_indices(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(
                json.dumps(
                    {
                        "method": "example",
                        "budget": 3,
                        "selected_indices": [1, 1, 2],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_fixed_selection(path, expected_budget=3)

    def test_fixed_selection_loader_can_infer_budget(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(
                json.dumps(
                    {
                        "method": "example",
                        "budget": 3,
                        "selected_indices": [3, 1, 2],
                    }
                ),
                encoding="utf-8",
            )
            method, selected, payload = load_fixed_selection(path)
            self.assertEqual(method, "example")
            self.assertEqual(payload["budget"], 3)
            np.testing.assert_array_equal(selected, np.asarray([1, 2, 3]))

    def test_burgers_solver_is_finite_and_preserves_mean(self) -> None:
        x = np.linspace(0.0, 1.0, 64, endpoint=False)
        rng = np.random.default_rng(7)
        initial = np.stack([sample_initial_condition(i, x, rng) for i in range(5)])
        solution = solve_burgers_batch(initial, viscosity=0.01, final_time=0.05, dt=0.002)
        self.assertTrue(np.isfinite(solution).all())
        np.testing.assert_allclose(solution.mean(axis=1), initial.mean(axis=1), atol=1.0e-5)

    def test_nested_profile_pool_preserves_per_regime_subsets(self) -> None:
        anchor_regime = np.repeat(np.arange(5), 3).astype(np.int64)
        anchor_a = np.column_stack(
            [np.arange(15, dtype=np.float32), np.arange(15, dtype=np.float32) + 100.0]
        )
        anchor_u = anchor_a + 1000.0
        extra_inputs = {
            regime: np.asarray(
                [[200.0 + 10.0 * regime + offset, 300.0 + 10.0 * regime + offset]
                 for offset in range(2)],
                dtype=np.float32,
            )
            for regime in range(5)
        }
        extra_solutions = {
            regime: values + 1000.0 for regime, values in extra_inputs.items()
        }
        small = assemble_nested_training_pool(
            anchor_a,
            anchor_u,
            anchor_regime,
            np.asarray([2, 2, 2, 2, 2]),
            extra_inputs,
            extra_solutions,
            seed=42,
        )
        large = assemble_nested_training_pool(
            anchor_a,
            anchor_u,
            anchor_regime,
            np.asarray([4, 4, 4, 4, 4]),
            extra_inputs,
            extra_solutions,
            seed=42,
        )
        small_rows = {tuple(row.tolist()) for row in small[0]}
        large_rows = {tuple(row.tolist()) for row in large[0]}
        self.assertTrue(small_rows < large_rows)
        np.testing.assert_array_equal(np.bincount(small[2], minlength=5), np.repeat(2, 5))
        np.testing.assert_array_equal(np.bincount(large[2], minlength=5), np.repeat(4, 5))
        np.testing.assert_allclose(small[1] - small[0], 1000.0)
        np.testing.assert_allclose(large[1] - large[0], 1000.0)

    def test_nested_profile_pool_is_deterministic(self) -> None:
        anchor_regime = np.repeat(np.arange(5), 2).astype(np.int64)
        anchor_a = np.arange(20, dtype=np.float32).reshape(10, 2)
        anchor_u = anchor_a.copy()
        arguments = (
            anchor_a,
            anchor_u,
            anchor_regime,
            np.repeat(1, 5),
            {},
            {},
            44,
        )
        first = assemble_nested_training_pool(*arguments)
        second = assemble_nested_training_pool(*arguments)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)

    def test_nested_profile_dataset_reuses_anchor_evaluation_splits(self) -> None:
        import argparse
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            anchor_path = root / "burgers_medium_seed42.npz"
            output_path = root / "burgers_mild_seed42.npz"
            x = np.linspace(0.0, 1.0, 4, endpoint=False, dtype=np.float32)
            train_regime = np.repeat(np.arange(5), 2).astype(np.int64)
            train_a = np.arange(40, dtype=np.float32).reshape(10, 4)
            train_u = train_a + 100.0
            val_a = np.arange(20, dtype=np.float32).reshape(5, 4)
            test_a = val_a + 50.0
            np.savez_compressed(
                anchor_path,
                x=x,
                train_a=train_a,
                train_u=train_u,
                train_regime=train_regime,
                val_a=val_a,
                val_u=val_a + 100.0,
                val_regime=np.arange(5, dtype=np.int64),
                test_a=test_a,
                test_u=test_a + 100.0,
                test_regime=np.arange(5, dtype=np.int64),
            )
            anchor_path.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "version": "tailrisk_burgers_v2",
                        "seed": 42,
                        "imbalance": "medium",
                        "nx": 4,
                        "viscosity": 0.01,
                        "final_time": 0.5,
                        "dt": 0.001,
                    }
                ),
                encoding="utf-8",
            )
            args = argparse.Namespace(
                anchor_dataset=str(anchor_path),
                output=str(output_path),
                imbalance="mild",
                train_n=10,
                val_n=5,
                test_n=5,
                nx=4,
                viscosity=0.01,
                final_time=0.5,
                dt=0.001,
                solver_batch_size=8,
                seed=42,
            )
            with patch(
                "tailrisk_al.burgers_data.solve_in_batches",
                side_effect=lambda values, *_: values + 100.0,
            ):
                generate_nested_profile_dataset(args)
            with np.load(output_path) as generated:
                np.testing.assert_array_equal(generated["val_a"], val_a)
                np.testing.assert_array_equal(generated["test_a"], test_a)
                np.testing.assert_array_equal(
                    np.bincount(generated["train_regime"], minlength=5),
                    np.asarray([3, 3, 2, 1, 1]),
                )
            metadata = json.loads(output_path.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertTrue(metadata["nested_per_regime"])
            self.assertTrue(metadata["shared_anchor_validation_test"])

    def test_stable_features_are_finite(self) -> None:
        x = np.linspace(0.0, 1.0, 64, endpoint=False)
        rng = np.random.default_rng(11)
        inputs = np.stack([sample_initial_condition(i % 5, x, rng) for i in range(20)])
        features = stable_input_features(inputs, spectral_modes=12)
        self.assertEqual(features.shape, (20, 19))
        self.assertTrue(np.isfinite(features).all())

    def test_weighted_cvar_uses_upper_tail(self) -> None:
        value = weighted_cvar(
            np.asarray([1.0, 2.0, 10.0]),
            np.asarray([0.4, 0.4, 0.2]),
            alpha=0.8,
        )
        self.assertAlmostEqual(value, 10.0, places=6)

    def test_tail_allocation_respects_total_and_cap(self) -> None:
        config = AcquisitionConfig(clusters=3, max_cluster_fraction=0.5)
        candidate_clusters = np.repeat(np.arange(3), 100)
        quotas = allocate_tail_budget(
            candidate_clusters=candidate_clusters,
            region_risk=np.asarray([1.0, 0.7, 0.3]),
            labeled_counts=np.asarray([10, 20, 30]),
            target_mass=np.asarray([0.4, 0.3, 0.3]),
            total=30,
            config=config,
        )
        self.assertEqual(int(quotas.sum()), 30)
        self.assertTrue((quotas <= 15).all())
        self.assertGreaterEqual(int(quotas[0]), int(quotas[2]))

    def test_static_tail_allocation_uses_risk_mass_without_marginal_counts(self) -> None:
        config = AcquisitionConfig(clusters=3, max_cluster_fraction=1.0)
        quotas = allocate_static_tail_budget(
            candidate_clusters=np.repeat(np.arange(3), 100),
            region_risk=np.asarray([3.0, 1.0, 1.0]),
            target_mass=np.asarray([0.5, 0.25, 0.25]),
            total=40,
            config=config,
        )
        self.assertEqual(int(quotas.sum()), 40)
        self.assertGreater(int(quotas[0]), int(quotas[1]))
        self.assertEqual(int(quotas[1]), int(quotas[2]))

    def test_protocol_requires_reachable_budgets(self) -> None:
        validate_protocol(256, 256, [512, 1024], 10000)
        with self.assertRaises(ValueError):
            validate_protocol(256, 256, [900], 10000)

    def test_random_within_clusters_respects_quotas(self) -> None:
        clusters = np.repeat(np.arange(3), [5, 6, 7])
        candidates = np.arange(clusters.size, dtype=np.int64)
        quotas = np.asarray([2, 3, 4], dtype=np.int64)
        selected = random_within_clusters(clusters, candidates, quotas, seed=17)
        self.assertEqual(selected.size, int(quotas.sum()))
        self.assertEqual(np.unique(selected).size, selected.size)
        np.testing.assert_array_equal(
            np.bincount(clusters[selected], minlength=3),
            quotas,
        )

    def test_target_mass_allocation_fills_coverage_deficit(self) -> None:
        config = AcquisitionConfig(clusters=3, max_cluster_fraction=1.0)
        candidate_clusters = np.repeat(np.arange(3), 100)
        quotas = allocate_target_mass_budget(
            candidate_clusters=candidate_clusters,
            labeled_counts=np.asarray([70, 20, 10]),
            target_mass=np.asarray([0.4, 0.3, 0.3]),
            total=30,
            config=config,
        )
        self.assertEqual(int(quotas.sum()), 30)
        self.assertTrue((quotas <= 30).all())
        self.assertEqual(int(quotas[0]), 0)
        self.assertGreater(int(quotas[2]), int(quotas[1]))

    def test_target_mass_allocation_relaxes_infeasible_cap(self) -> None:
        config = AcquisitionConfig(clusters=3, max_cluster_fraction=0.3)
        quotas = allocate_target_mass_budget(
            candidate_clusters=np.repeat(np.arange(3), 100),
            labeled_counts=np.asarray([10, 10, 10]),
            target_mass=np.asarray([0.3, 0.4, 0.3]),
            total=30,
            config=config,
        )
        self.assertEqual(int(quotas.sum()), 30)
        self.assertLessEqual(int(quotas.max()), 12)

    def test_random_resume_replays_saved_history(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        seed = 5
        initial = np.asarray([0, 1], dtype=np.int64)
        rng = np.random.default_rng(seed + 7919)
        candidates = np.arange(2, 10, dtype=np.int64)
        added = np.sort(rng.choice(candidates, size=3, replace=False))
        with tempfile.TemporaryDirectory() as temp_dir:
            round_dir = Path(temp_dir) / "random"
            round_dir.mkdir()
            (round_dir / "round_01.json").write_text(
                json.dumps({"added_indices": added.tolist()}), encoding="utf-8"
            )
            replayed = replay_random_rng(
                np.random.default_rng(seed + 7919),
                initial,
                Path(temp_dir),
                completed_rounds=1,
                pool_size=10,
            )
        np.testing.assert_array_equal(replayed, np.sort(np.concatenate([initial, added])))

    def test_kmeans_and_coreset_select_unique_batches(self) -> None:
        rng = np.random.default_rng(23)
        features = rng.normal(size=(40, 6)).astype(np.float32)
        candidates = np.arange(5, 40, dtype=np.int64)
        kmeans_selected, _ = select_kmeans_representatives(
            features,
            candidates,
            total=8,
            seed=9,
        )
        coreset_selected, _ = select_coreset_farthest_first(
            features,
            labeled=np.arange(5, dtype=np.int64),
            candidates=candidates,
            total=8,
        )
        for selected in (kmeans_selected, coreset_selected):
            self.assertEqual(selected.size, 8)
            self.assertEqual(np.unique(selected).size, 8)
            self.assertTrue(np.isin(selected, candidates).all())

    def test_regression_badge_embedding_is_finite_and_nonzero(self) -> None:
        rng = np.random.default_rng(31)
        inputs = rng.normal(size=(12, 4)).astype(np.float32)
        x = np.linspace(0.0, 1.0, 8, dtype=np.float32)
        model = DeepONet1D(branch_dim=4, width=8, depth=1, latent_dim=4)
        reference = predict(
            model,
            inputs,
            x,
            np.zeros((1, 4), dtype=np.float32),
            np.ones((1, 4), dtype=np.float32),
            batch_size=6,
            device=torch.device("cpu"),
        )
        pseudo_target = reference + rng.normal(scale=0.1, size=reference.shape).astype(np.float32)
        embeddings = regression_badge_embeddings(
            model,
            inputs,
            x,
            pseudo_target,
            np.zeros((1, 4), dtype=np.float32),
            np.ones((1, 4), dtype=np.float32),
            batch_size=6,
            projection_dim=16,
            seed=13,
            device=torch.device("cpu"),
        )
        self.assertEqual(embeddings.shape, (12, 16))
        self.assertTrue(np.isfinite(embeddings).all())
        self.assertGreater(float(np.linalg.norm(embeddings)), 0.0)
        selected, _ = select_badge_kmeans_plus_plus(
            embeddings,
            np.arange(12, dtype=np.int64),
            total=5,
            seed=17,
        )
        self.assertEqual(selected.size, 5)
        self.assertEqual(np.unique(selected).size, 5)

    def test_lcmd_uses_cluster_mass_before_furthest_distance(self) -> None:
        features = np.asarray(
            [[0.0], [10.0]]
            + [[value] for value in np.linspace(1.0, 1.9, 10)]
            + [[7.0]],
            dtype=np.float32,
        )
        labeled = np.asarray([0, 1], dtype=np.int64)
        candidates = np.arange(2, features.shape[0], dtype=np.int64)
        selected, diagnostics = select_lcmd_representatives(
            features,
            labeled,
            candidates,
            total=1,
        )
        # The dense cluster near zero has more total squared distance than the
        # singleton at seven, so LCMD selects its furthest member (1.9).
        np.testing.assert_array_equal(selected, np.asarray([11], dtype=np.int64))
        self.assertEqual(diagnostics["kind"], "lcmd_branch_latent")
        self.assertEqual(diagnostics["selected_n"], 1)

    def test_lcmd_selects_a_unique_candidate_batch(self) -> None:
        rng = np.random.default_rng(47)
        features = rng.normal(size=(50, 8)).astype(np.float32)
        labeled = np.arange(7, dtype=np.int64)
        candidates = np.arange(7, 50, dtype=np.int64)
        selected, diagnostics = select_lcmd_representatives(
            features,
            labeled,
            candidates,
            total=12,
        )
        self.assertEqual(selected.size, 12)
        self.assertEqual(np.unique(selected).size, selected.size)
        self.assertTrue(np.isin(selected, candidates).all())
        self.assertGreaterEqual(diagnostics["final_total_squared_distance"], 0.0)


if __name__ == "__main__":
    unittest.main()
