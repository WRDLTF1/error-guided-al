"""Run the shared sequential active-learning protocol on operator datasets."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from tailrisk_al.acquisition import (
    AcquisitionConfig,
    badge_regression_batch,
    coreset_latent_batch,
    crossfit_residual_diversity_batch,
    ensemble_uncertainty_batch,
    fit_region_partition,
    kmeans_latent_batch,
    lcmd_latent_batch,
    residual_guided_diversity_batch,
    residual_tail_batch,
    sbal_uncertainty_batch,
    target_mass_random_batch,
)
from tailrisk_al.burgers_data import load_dataset
from tailrisk_al.model import (
    TrainConfig,
    metric_summary,
    per_regime_metrics,
    predict,
    train_model,
)


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(payload), indent=2, sort_keys=True), encoding="utf-8")


def load_resume_indices(resume_dir: Path, method: str, budget: int) -> np.ndarray:
    path = resume_dir / method / f"budget_{budget}" / "result.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing resume result: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload["budget"]) != int(budget) or payload["method"] != method:
        raise ValueError(f"Resume result does not match method/budget: {path}")
    selected = np.sort(np.asarray(payload["selected_indices"], dtype=np.int64))
    if selected.size != int(budget) or np.unique(selected).size != selected.size:
        raise ValueError(f"Invalid selected indices in resume result: {path}")
    return selected


def replay_random_rng(
    rng: np.random.Generator,
    initial: np.ndarray,
    resume_dir: Path,
    completed_rounds: int,
    pool_size: int,
) -> np.ndarray:
    """Advance Random's generator through saved rounds and verify its history."""
    selected = np.sort(np.asarray(initial, dtype=np.int64))
    for round_id in range(1, int(completed_rounds) + 1):
        path = resume_dir / "random" / f"round_{round_id:02d}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing Random resume round: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = np.sort(np.asarray(payload["added_indices"], dtype=np.int64))
        candidates = np.setdiff1d(
            np.arange(int(pool_size), dtype=np.int64), selected, assume_unique=False
        )
        replayed = np.sort(rng.choice(candidates, size=expected.size, replace=False))
        if not np.array_equal(replayed, expected):
            raise ValueError(f"Random RNG history does not match saved round {round_id}")
        selected = np.sort(np.concatenate([selected, expected]))
    return selected


def evaluate_budget(
    method: str,
    budget: int,
    selected: np.ndarray,
    data,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    config: TrainConfig,
    seed: int,
    device: torch.device,
    output_dir: Path,
) -> dict:
    print(f"\n=== final training: method={method}, budget={budget} ===", flush=True)
    started_at = time.perf_counter()
    model, training = train_model(
        data.train_a,
        data.train_u,
        data.x,
        selected,
        input_mean,
        input_std,
        config,
        seed=int(seed) + 13 * int(budget),
        device=device,
        val_a=data.val_a,
        val_u=data.val_u,
    )
    val_prediction = predict(
        model,
        data.val_a,
        data.x,
        input_mean,
        input_std,
        config.batch_size,
        device,
    )
    test_prediction = predict(
        model,
        data.test_a,
        data.x,
        input_mean,
        input_std,
        config.batch_size,
        device,
    )
    run_dir = output_dir / method / f"budget_{budget}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": config.to_dict(),
            "input_mean": input_mean,
            "input_std": input_std,
            "trunk_dim": int(model.trunk_dim),
            "selected_indices": selected,
        },
        run_dir / "model.pt",
    )
    regime_count = int(max(data.train_regime.max(), data.val_regime.max(), data.test_regime.max())) + 1
    result = {
        "method": method,
        "budget": int(budget),
        "seed": int(seed),
        "selected_indices": selected.astype(int).tolist(),
        "selected_regime_counts": np.bincount(
            data.train_regime[selected], minlength=regime_count
        ).astype(int).tolist(),
        "training": training,
        "validation": metric_summary(val_prediction, data.val_u),
        "test": metric_summary(test_prediction, data.test_u),
        "test_per_regime": per_regime_metrics(
            test_prediction, data.test_u, data.test_regime
        ),
        "elapsed_seconds": float(time.perf_counter() - started_at),
    }
    if getattr(config, "architecture", "deeponet") == "fno":
        result["architecture"] = "fno"
        result["acquisition_architecture"] = "fno"
    # Multichannel PDEs retain the same aggregate state-vector metrics used by
    # every benchmark and additionally expose transparent per-variable values.
    output_channels = int(getattr(data, "output_channels", 1))
    if output_channels > 1:
        if data.test_u.shape[1] % output_channels:
            raise ValueError("Output width is not divisible by output_channels")
        channel_width = data.test_u.shape[1] // output_channels
        channel_names = tuple(
            getattr(data, "channel_names", tuple(str(i) for i in range(output_channels)))
        )
        result["validation_per_channel"] = {}
        result["test_per_channel"] = {}
        channel_scales = np.asarray(
            getattr(data, "channel_scales", np.ones(output_channels)), dtype=np.float64
        )
        if channel_scales.shape != (output_channels,):
            raise ValueError("channel_scales must contain one value per output channel")
        result["output_normalization"] = str(getattr(data, "normalization", "none"))
        result["channel_scales"] = channel_scales.tolist()
        result["validation_per_channel_physical"] = {}
        result["test_per_channel_physical"] = {}
        for channel, name in enumerate(channel_names):
            start = channel * channel_width
            stop = (channel + 1) * channel_width
            result["validation_per_channel"][str(name)] = metric_summary(
                val_prediction[:, start:stop], data.val_u[:, start:stop]
            )
            result["test_per_channel"][str(name)] = metric_summary(
                test_prediction[:, start:stop], data.test_u[:, start:stop]
            )
            scale = float(channel_scales[channel])
            result["validation_per_channel_physical"][str(name)] = metric_summary(
                val_prediction[:, start:stop] * scale,
                data.val_u[:, start:stop] * scale,
            )
            result["test_per_channel_physical"][str(name)] = metric_summary(
                test_prediction[:, start:stop] * scale,
                data.test_u[:, start:stop] * scale,
            )
    save_json(run_dir / "result.json", result)
    print({"method": method, "budget": budget, **result["test"]}, flush=True)
    return result


def validate_protocol(initial_n: int, query_size: int, budgets: list[int], pool_size: int) -> None:
    if initial_n <= 0 or initial_n >= pool_size:
        raise ValueError("initial_n must be positive and smaller than the pool")
    if query_size <= 0:
        raise ValueError("query_size must be positive")
    for budget in budgets:
        if budget <= initial_n or budget > pool_size:
            raise ValueError(f"Invalid budget: {budget}")
        if (budget - initial_n) % query_size != 0:
            raise ValueError(
                f"Budget {budget} is not reachable from initial_n={initial_n} with query_size={query_size}"
            )


def main(
    dataset_loader=load_dataset,
    default_data: str = "tailrisk_al/data/burgers_medium_seed42.npz",
    default_output_dir: str = "tailrisk_al/runs/burgers_medium_probe",
) -> None:
    experiment_started_at = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=default_data)
    parser.add_argument("--output_dir", default=default_output_dir)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[
            "random",
            "residual_tail",
            "residual_tail_random_within",
            "residual_tail_variance_signal",
            "residual_tail_pool_mass",
            "residual_tail_static_allocation",
            "residual_tail_static_mass_only",
            "residual_tail_static_no_clustering",
            "residual_tail_static_variance_signal",
            "residual_tail_static_no_crossfit",
            "residual_tail_static_no_diversity",
            "target_mass_random",
            "kmeans_latent",
            "coreset_latent",
            "lcmd_latent",
            "ensemble_uncertainty",
            "sbal",
            "badge_regression",
            "crossfit_residual_diversity",
            "residual_guided_diversity",
        ],
        default=["random", "residual_tail"],
    )
    parser.add_argument("--initial_n", type=int, default=256)
    parser.add_argument("--query_size", type=int, default=256)
    parser.add_argument("--budgets", nargs="+", type=int, default=[512, 1024])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_dir")
    parser.add_argument("--resume_budget", type=int)
    parser.add_argument("--clusters", type=int, default=10)
    parser.add_argument(
        "--risk_quantile",
        type=float,
        default=0.90,
        help=(
            "Conditional residual quantile predicted for each candidate "
            "(frozen proposed-method default: 0.90)."
        ),
    )
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--probe_epochs", type=int, default=150)
    parser.add_argument("--final_epochs", type=int, default=400)
    parser.add_argument(
        "--final_eval_every",
        type=int,
        default=None,
        help="Final-model validation interval (default: final_epochs // 10).",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--badge_projection_dim", type=int, default=128)
    parser.add_argument("--skip_oracle_diagnostics", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--architecture", choices=("deeponet", "fno"), default="deeponet")
    parser.add_argument("--fno_modes", type=int, default=16)
    parser.add_argument("--fno_padding", type=int, default=0)
    args = parser.parse_args()

    if args.final_eval_every is not None and args.final_eval_every <= 0:
        raise ValueError("--final_eval_every must be positive")
    if not 0.0 < float(args.risk_quantile) < 1.0:
        raise ValueError("--risk_quantile must lie strictly between 0 and 1")
    if "residual_tail_static_no_clustering" in args.methods:
        if len(args.methods) != 1 or int(args.clusters) != 1:
            raise ValueError(
                "residual_tail_static_no_clustering must run alone with --clusters 1"
            )

    data = dataset_loader(args.data)
    regime_count = int(
        max(data.train_regime.max(), data.val_regime.max(), data.test_regime.max())
    ) + 1
    budgets = sorted(set(int(value) for value in args.budgets))
    validate_protocol(args.initial_n, args.query_size, budgets, data.train_a.shape[0])
    if (args.resume_dir is None) != (args.resume_budget is None):
        raise ValueError("--resume_dir and --resume_budget must be provided together")
    if args.resume_budget is not None:
        validate_protocol(
            args.initial_n,
            args.query_size,
            [int(args.resume_budget)],
            data.train_a.shape[0],
        )
        if int(args.resume_budget) >= max(budgets):
            raise ValueError("resume_budget must be smaller than the largest requested budget")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else (
            "cpu" if args.device == "auto" else args.device
        )
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_mean = data.train_a.mean(axis=0, keepdims=True).astype(np.float32)
    input_std = np.maximum(data.train_a.std(axis=0, keepdims=True), 1.0e-6).astype(np.float32)
    probe_config = TrainConfig(
        epochs=int(args.probe_epochs),
        batch_size=int(args.batch_size),
        width=int(args.width),
        latent_dim=int(args.latent_dim),
        eval_every=max(1, int(args.probe_epochs)),
        log_every=max(1, int(args.probe_epochs) // 3),
    )
    final_eval_every = args.final_eval_every or max(1, int(args.final_epochs) // 10)
    final_config = TrainConfig(
        epochs=int(args.final_epochs),
        batch_size=int(args.batch_size),
        width=int(args.width),
        latent_dim=int(args.latent_dim),
        eval_every=int(final_eval_every),
        log_every=int(final_eval_every),
    )
    if args.architecture == "fno":
        from tailrisk_al.fno_acquisition_model import FNOALConfig
        allowed = {"random", "target_mass_random", "coreset_latent",
                   "ensemble_uncertainty", "lcmd_latent", "residual_tail_static_allocation"}
        if not set(args.methods) <= allowed:
            raise ValueError("FNO acquisition supports only the six final-paper methods")
        if args.resume_dir:
            previous = json.loads((Path(args.resume_dir) / "protocol.json").read_text(encoding="utf-8"))
            if previous["probe_config"].get("architecture") != "fno":
                raise ValueError("FNO acquisition cannot resume DeepONet selections")
        common = dict(batch_size=int(args.batch_size), width=int(args.width),
                      modes1=int(args.fno_modes),
                      modes2=int(args.fno_modes) if len(data.input_field_shape) == 2 else 0,
                      padding=int(args.fno_padding), field_shape=tuple(data.input_field_shape),
                      field_channels=int(getattr(data, "input_field_channels", 1)),
                      output_channels=int(getattr(data, "output_channels", 1)))
        probe_config = FNOALConfig(**common, epochs=int(args.probe_epochs),
                                  eval_every=20, log_every=50, monitor_data=str(args.data),
                                  audit_dir=str(output_dir / "probe_audits"))
        final_config = FNOALConfig(**common, epochs=int(args.final_epochs),
                                  eval_every=int(final_eval_every), log_every=int(final_eval_every))
    acquisition_config = AcquisitionConfig(
        folds=int(args.folds),
        clusters=int(args.clusters),
        risk_quantile=float(args.risk_quantile),
    )
    rng = np.random.default_rng(int(args.seed))
    initial = np.sort(
        rng.choice(data.train_a.shape[0], size=int(args.initial_n), replace=False).astype(np.int64)
    )
    save_json(
        output_dir / "protocol.json",
        {
            "data": args.data,
            "methods": args.methods,
            "seed": int(args.seed),
            "initial_n": int(args.initial_n),
            "query_size": int(args.query_size),
            "budgets": budgets,
            "initial_indices": initial,
            "initial_regime_counts": np.bincount(
                data.train_regime[initial], minlength=regime_count
            ),
            "input_field_shape": data.input_field_shape,
            "input_field_channels": int(getattr(data, "input_field_channels", 1)),
            "coordinate_dim": 1 if data.x.ndim == 1 else int(data.x.shape[1]),
            "resume_dir": args.resume_dir,
            "resume_budget": args.resume_budget,
            "probe_config": probe_config.to_dict(),
            "final_config": final_config.to_dict(),
            "acquisition_config": acquisition_config.to_dict(),
            "badge_projection_dim": int(args.badge_projection_dim),
            "device": str(device),
            "component_ablation_definitions": {
                "residual_tail_static_no_clustering": "K=1; residual guidance and global diversity retained",
                "residual_tail_static_no_crossfit": "one in-sample residual probe; clustering and diversity retained",
                "residual_tail_static_no_diversity": "highest predicted risk under unchanged regional quotas",
            },
        },
    )

    partition = None
    if any(
        method.startswith("residual_tail")
        or method
        in {
            "target_mass_random",
            "crossfit_residual_diversity",
            "residual_guided_diversity",
        }
        for method in args.methods
    ):
        print("Fitting input-only region partition", flush=True)
        partition = fit_region_partition(
            data.train_a,
            data.val_a,
            acquisition_config,
            args.seed,
            field_dim=data.input_field_dim,
            field_shape=data.input_field_shape,
            field_channels=int(getattr(data, "input_field_channels", 1)),
        )
        if args.resume_dir is not None:
            resume_partition_path = Path(args.resume_dir) / "region_partition.npz"
            if not resume_partition_path.exists():
                raise FileNotFoundError(f"Missing resume partition: {resume_partition_path}")
            with np.load(resume_partition_path) as saved_partition:
                if not np.array_equal(
                    partition.train_clusters,
                    saved_partition["train_clusters"],
                ) or not np.allclose(
                    partition.target_mass,
                    saved_partition["target_mass"],
                ):
                    raise ValueError("Recomputed region partition does not match resume run")
        np.savez_compressed(
            output_dir / "region_partition.npz",
            centers=partition.kmeans.cluster_centers_,
            scaler_mean=partition.scaler.mean_,
            scaler_scale=partition.scaler.scale_,
            train_clusters=partition.train_clusters,
            target_mass=partition.target_mass,
        )

    all_results = []
    max_budget = max(budgets)
    resume_dir = Path(args.resume_dir) if args.resume_dir is not None else None
    for method in args.methods:
        print(f"\n######## method={method} ########", flush=True)
        (output_dir / method).mkdir(parents=True, exist_ok=True)
        method_acquisition_config = replace(
            acquisition_config,
            residual_target_mode=(
                "in_sample"
                if method == "residual_tail_static_no_crossfit"
                else "cross_fitted"
            ),
        )
        selected = (
            load_resume_indices(resume_dir, method, int(args.resume_budget))
            if resume_dir is not None
            else initial.copy()
        )
        round_id = (
            (int(args.resume_budget) - int(args.initial_n)) // int(args.query_size)
            if resume_dir is not None
            else 0
        )
        method_rng = np.random.default_rng(int(args.seed) + 7919)
        if resume_dir is not None and method == "random":
            replayed = replay_random_rng(
                method_rng,
                initial,
                resume_dir,
                round_id,
                data.train_a.shape[0],
            )
            if not np.array_equal(replayed, selected):
                raise ValueError("Random resume indices do not match replayed round history")
        if resume_dir is not None:
            print(
                f"resuming {method} from budget {selected.size} after round {round_id}",
                flush=True,
            )
        while selected.size < max_budget:
            round_id += 1
            n_add = min(int(args.query_size), max_budget - int(selected.size))
            before = int(selected.size)
            acquisition_started_at = time.perf_counter()
            if method == "random":
                candidates = np.setdiff1d(
                    np.arange(data.train_a.shape[0], dtype=np.int64),
                    selected,
                    assume_unique=False,
                )
                added = np.sort(method_rng.choice(candidates, size=n_add, replace=False))
                diagnostics = {"kind": "uniform_random"}
            elif method == "target_mass_random":
                added, diagnostics, acquisition_trace = target_mass_random_batch(
                    data.train_a.shape[0],
                    selected,
                    partition,
                    n_add,
                    acquisition_config,
                    seed=int(args.seed) + 10000 * round_id,
                )
                np.savez_compressed(
                    output_dir / method / f"round_{round_id:02d}_acquisition.npz",
                    **acquisition_trace,
                )
            elif method == "kmeans_latent":
                added, diagnostics, acquisition_trace = kmeans_latent_batch(
                    data.train_a,
                    data.train_u,
                    data.x,
                    selected,
                    input_mean,
                    input_std,
                    n_add,
                    probe_config,
                    seed=int(args.seed) + 10000 * round_id,
                    device=device,
                )
                np.savez_compressed(
                    output_dir / method / f"round_{round_id:02d}_acquisition.npz",
                    **acquisition_trace,
                )
            elif method == "coreset_latent":
                added, diagnostics, acquisition_trace = coreset_latent_batch(
                    data.train_a,
                    data.train_u,
                    data.x,
                    selected,
                    input_mean,
                    input_std,
                    n_add,
                    probe_config,
                    seed=int(args.seed) + 10000 * round_id,
                    device=device,
                )
                np.savez_compressed(
                    output_dir / method / f"round_{round_id:02d}_acquisition.npz",
                    **acquisition_trace,
                )
            elif method == "lcmd_latent":
                added, diagnostics, acquisition_trace = lcmd_latent_batch(
                    data.train_a,
                    data.train_u,
                    data.x,
                    selected,
                    input_mean,
                    input_std,
                    n_add,
                    probe_config,
                    seed=int(args.seed) + 10000 * round_id,
                    device=device,
                )
                np.savez_compressed(
                    output_dir / method / f"round_{round_id:02d}_acquisition.npz",
                    **acquisition_trace,
                )
            elif method == "ensemble_uncertainty":
                added, diagnostics, acquisition_trace = ensemble_uncertainty_batch(
                    data.train_a,
                    data.train_u,
                    data.x,
                    selected,
                    input_mean,
                    input_std,
                    n_add,
                    probe_config,
                    acquisition_config,
                    seed=int(args.seed) + 10000 * round_id,
                    device=device,
                )
                np.savez_compressed(
                    output_dir / method / f"round_{round_id:02d}_acquisition.npz",
                    **acquisition_trace,
                )
            elif method == "sbal":
                added, diagnostics, acquisition_trace = sbal_uncertainty_batch(
                    data.train_a,
                    data.train_u,
                    data.x,
                    selected,
                    input_mean,
                    input_std,
                    n_add,
                    probe_config,
                    acquisition_config,
                    seed=int(args.seed) + 10000 * round_id,
                    device=device,
                )
                np.savez_compressed(
                    output_dir / method / f"round_{round_id:02d}_acquisition.npz",
                    **acquisition_trace,
                )
            elif method == "badge_regression":
                added, diagnostics, acquisition_trace = badge_regression_batch(
                    data.train_a,
                    data.train_u,
                    data.x,
                    selected,
                    input_mean,
                    input_std,
                    n_add,
                    probe_config,
                    acquisition_config,
                    int(args.badge_projection_dim),
                    seed=int(args.seed) + 10000 * round_id,
                    device=device,
                )
                np.savez_compressed(
                    output_dir / method / f"round_{round_id:02d}_acquisition.npz",
                    **acquisition_trace,
                )
            elif method.startswith("residual_tail"):
                probe_label = (
                    "one in-sample probe"
                    if method == "residual_tail_static_no_crossfit"
                    else "cross-fit probes"
                )
                print(f"round {round_id}: train {probe_label} on {before} labels", flush=True)
                added, diagnostics, acquisition_trace = residual_tail_batch(
                    data.train_a,
                    data.train_u,
                    data.x,
                    selected,
                    partition,
                    input_mean,
                    input_std,
                    n_add,
                    probe_config,
                    method_acquisition_config,
                    seed=int(args.seed) + 10000 * round_id,
                    device=device,
                    run_oracle_diagnostics=not args.skip_oracle_diagnostics,
                    within_selector=(
                        "random"
                        if method == "residual_tail_random_within"
                        else (
                            "highest_risk"
                            if method == "residual_tail_static_no_diversity"
                            else "risk_weighted_coverage"
                        )
                    ),
                    risk_signal=(
                        "ensemble_variance"
                        if method in {"residual_tail_variance_signal", "residual_tail_static_variance_signal"}
                        else "residual_predictor"
                    ),
                    target_mass_mode=(
                        "pool" if method == "residual_tail_pool_mass" else "deployment"
                    ),
                    allocator=(
                        "static_mass_only"
                        if method == "residual_tail_static_mass_only"
                        else "static_risk_mass"
                        if method
                        in {
                            "residual_tail_static_allocation",
                            "residual_tail_static_variance_signal",
                            "residual_tail_static_no_clustering",
                            "residual_tail_static_no_crossfit",
                            "residual_tail_static_no_diversity",
                        }
                        else "marginal_cvar"
                    ),
                )
                np.savez_compressed(
                    output_dir / method / f"round_{round_id:02d}_acquisition.npz",
                    **acquisition_trace,
                )
            elif method == "crossfit_residual_diversity":
                print(f"round {round_id}: train CFRD cross-fit probes on {before} labels", flush=True)
                added, diagnostics, acquisition_trace = crossfit_residual_diversity_batch(
                    data.train_a,
                    data.train_u,
                    data.x,
                    selected,
                    partition,
                    input_mean,
                    input_std,
                    n_add,
                    probe_config,
                    acquisition_config,
                    seed=int(args.seed) + 10000 * round_id,
                    device=device,
                    run_oracle_diagnostics=not args.skip_oracle_diagnostics,
                )
                np.savez_compressed(
                    output_dir / method / f"round_{round_id:02d}_acquisition.npz",
                    **acquisition_trace,
                )
            elif method == "residual_guided_diversity":
                print(f"round {round_id}: train RGD cross-fit probes on {before} labels", flush=True)
                added, diagnostics, acquisition_trace = residual_guided_diversity_batch(
                    data.train_a,
                    data.train_u,
                    data.x,
                    selected,
                    partition,
                    input_mean,
                    input_std,
                    n_add,
                    probe_config,
                    acquisition_config,
                    seed=int(args.seed) + 10000 * round_id,
                    device=device,
                    run_oracle_diagnostics=not args.skip_oracle_diagnostics,
                )
                np.savez_compressed(
                    output_dir / method / f"round_{round_id:02d}_acquisition.npz",
                    **acquisition_trace,
                )
            else:
                raise ValueError(f"Unhandled method: {method}")
            diagnostics["elapsed_seconds"] = float(
                time.perf_counter() - acquisition_started_at
            )
            if args.architecture == "fno":
                diagnostics["acquisition_architecture"] = "fno"
                if method in {"coreset_latent", "lcmd_latent"}:
                    diagnostics["feature_rule"] = probe_config.feature_rule
            selected = np.sort(np.concatenate([selected, added]).astype(np.int64))
            round_payload = {
                "method": method,
                "round": round_id,
                "before_n": before,
                "after_n": int(selected.size),
                "added_indices": added,
                "added_regime_counts": np.bincount(
                    data.train_regime[added], minlength=regime_count
                ),
                "selected_indices": selected,
                "selected_regime_counts": np.bincount(
                    data.train_regime[selected], minlength=regime_count
                ),
                "diagnostics": diagnostics,
            }
            save_json(output_dir / method / f"round_{round_id:02d}.json", round_payload)
            print(
                {
                    "round": round_id,
                    "after_n": int(selected.size),
                    "added_regime_counts": round_payload["added_regime_counts"].tolist(),
                },
                flush=True,
            )
            if int(selected.size) in budgets:
                all_results.append(
                    evaluate_budget(
                        method,
                        int(selected.size),
                        selected,
                        data,
                        input_mean,
                        input_std,
                        final_config,
                        args.seed,
                        device,
                        output_dir,
                    )
                )

    save_json(
        output_dir / "summary.json",
        {
            "data": args.data,
            "seed": int(args.seed),
            "elapsed_seconds": float(time.perf_counter() - experiment_started_at),
            "results": [
                {
                    "method": result["method"],
                    "budget": result["budget"],
                    "selected_regime_counts": result["selected_regime_counts"],
                    "validation": result["validation"],
                    "test": result["test"],
                }
                for result in all_results
            ],
        },
    )
    print(f"Saved experiment: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
