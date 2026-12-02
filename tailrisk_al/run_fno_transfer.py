"""Train FNOs on frozen DeepONet-selected sets without reopening acquisition."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from tailrisk_al.burgers_data import load_dataset
from tailrisk_al.cns_data import load_dataset as load_cns_dataset
from tailrisk_al.fno_model import FNOConfig, predict_fno, train_fno
from tailrisk_al.model import metric_summary, per_regime_metrics
from tailrisk_al.run_burgers import save_json


METHODS = ("random", "residual_tail", "ensemble_uncertainty")
SEEDS = (42, 43, 44)

DATASETS = {
    ("ce", 42): "tailrisk_al/data/ce_medium_train10000_seed42.npz",
    ("ce", 43): "tailrisk_al/data/ce_medium_train10000_seed42.npz",
    ("ce", 44): "tailrisk_al/data/ce_medium_train10000_seed42.npz",
    ("burgers", 42): "tailrisk_al/data/burgers_medium_seed42.npz",
    ("burgers", 43): "tailrisk_al/data/burgers_medium_seed43.npz",
    ("burgers", 44): "tailrisk_al/data/burgers_medium_seed44.npz",
    ("darcy", 42): "tailrisk_al/data/darcy_medium_seed42.npz",
    ("darcy", 43): "tailrisk_al/data/darcy_medium_seed42.npz",
    ("darcy", 44): "tailrisk_al/data/darcy_medium_seed42.npz",
}

SOURCE_RESULTS = {
    ("ce", 42, "random"): "tailrisk_al/runs/ce_medium_probe_seed42/random/budget_1024/result.json",
    ("ce", 42, "residual_tail"): "tailrisk_al/runs/ce_medium_probe_seed42/residual_tail/budget_1024/result.json",
    ("ce", 42, "ensemble_uncertainty"): "tailrisk_al/runs/ce_medium_baselines_seed42/ensemble_uncertainty/budget_1024/result.json",
    ("ce", 43, "random"): "tailrisk_al/runs/ce_medium_gate_seed43/random/budget_1024/result.json",
    ("ce", 43, "residual_tail"): "tailrisk_al/runs/ce_medium_gate_seed43/residual_tail/budget_1024/result.json",
    ("ce", 43, "ensemble_uncertainty"): "tailrisk_al/runs/ce_medium_gate_seed43/ensemble_uncertainty/budget_1024/result.json",
    ("ce", 44, "random"): "tailrisk_al/runs/ce_medium_gate_seed44/random/budget_1024/result.json",
    ("ce", 44, "residual_tail"): "tailrisk_al/runs/ce_medium_gate_seed44/residual_tail/budget_1024/result.json",
    ("ce", 44, "ensemble_uncertainty"): "tailrisk_al/runs/ce_medium_gate_seed44/ensemble_uncertainty/budget_1024/result.json",
    ("burgers", 42, "random"): "tailrisk_al/runs/burgers_medium_probe/random/budget_1024/result.json",
    ("burgers", 42, "residual_tail"): "tailrisk_al/runs/burgers_medium_probe/residual_tail/budget_1024/result.json",
    ("burgers", 42, "ensemble_uncertainty"): "tailrisk_al/runs/burgers_medium_standard_baselines_seed42/ensemble_uncertainty/budget_1024/result.json",
    ("burgers", 43, "random"): "tailrisk_al/runs/burgers_medium_seed43/random/budget_1024/result.json",
    ("burgers", 43, "residual_tail"): "tailrisk_al/runs/burgers_medium_seed43/residual_tail/budget_1024/result.json",
    ("burgers", 43, "ensemble_uncertainty"): "tailrisk_al/runs/burgers_medium_retained_gate_seed43/ensemble_uncertainty/budget_1024/result.json",
    ("burgers", 44, "random"): "tailrisk_al/runs/burgers_medium_seed44/random/budget_1024/result.json",
    ("burgers", 44, "residual_tail"): "tailrisk_al/runs/burgers_medium_seed44/residual_tail/budget_1024/result.json",
    ("burgers", 44, "ensemble_uncertainty"): "tailrisk_al/runs/burgers_medium_retained_gate_seed44/ensemble_uncertainty/budget_1024/result.json",
    ("darcy", 42, "random"): "tailrisk_al/runs/darcy_medium_gate_seed42/random/budget_1024/result.json",
    ("darcy", 42, "residual_tail"): "tailrisk_al/runs/darcy_medium_gate_seed42/residual_tail/budget_1024/result.json",
    ("darcy", 42, "ensemble_uncertainty"): "tailrisk_al/runs/darcy_medium_retained_baselines_seed42/ensemble_uncertainty/budget_1024/result.json",
    ("darcy", 43, "random"): "tailrisk_al/runs/darcy_medium_replication_seed43/random/budget_1024/result.json",
    ("darcy", 43, "residual_tail"): "tailrisk_al/runs/darcy_medium_replication_seed43/residual_tail/budget_1024/result.json",
    ("darcy", 43, "ensemble_uncertainty"): "tailrisk_al/runs/darcy_medium_retained_baselines_seed43/ensemble_uncertainty/budget_1024/result.json",
    ("darcy", 44, "random"): "tailrisk_al/runs/darcy_medium_replication_seed44/random/budget_1024/result.json",
    ("darcy", 44, "residual_tail"): "tailrisk_al/runs/darcy_medium_replication_seed44/residual_tail/budget_1024/result.json",
    ("darcy", 44, "ensemble_uncertainty"): "tailrisk_al/runs/darcy_medium_retained_baselines_seed44/ensemble_uncertainty/budget_1024/result.json",
}


def fno_config(benchmark: str, epochs: int = 400) -> FNOConfig:
    if benchmark in ("ce", "burgers"):
        return FNOConfig(
            epochs=int(epochs),
            batch_size=64,
            modes1=16,
            modes2=0,
            padding=0,
            eval_every=20 if int(epochs) >= 20 else 1,
            log_every=20 if int(epochs) >= 20 else 1,
        )
    if benchmark == "darcy":
        return FNOConfig(
            epochs=int(epochs),
            batch_size=16,
            modes1=12,
            modes2=12,
            padding=4,
            eval_every=20 if int(epochs) >= 20 else 1,
            log_every=20 if int(epochs) >= 20 else 1,
        )
    raise ValueError(f"Unknown benchmark: {benchmark}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_source_selection(
    path: Path,
    expected_method: str,
    expected_seed: int,
    pool_size: int,
    expected_budget: int = 1024,
) -> tuple[np.ndarray, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing frozen source result: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    method = str(payload.get("method"))
    seed = int(payload.get("seed", -1))
    budget = int(payload.get("budget", -1))
    selected = np.asarray(payload.get("selected_indices", []), dtype=np.int64)
    if method != expected_method or seed != int(expected_seed) or budget != int(expected_budget):
        raise ValueError(
            f"Source metadata mismatch in {path}: "
            f"method={method}, seed={seed}, budget={budget}"
        )
    if selected.size != budget or np.unique(selected).size != selected.size:
        raise ValueError(f"Source selection is not {budget} unique indices: {path}")
    if selected.min(initial=0) < 0 or selected.max(initial=-1) >= int(pool_size):
        raise ValueError(f"Source selection is outside pool bounds: {path}")
    return np.sort(selected), payload


def output_result_path(output_dir: Path, benchmark: str, seed: int, method: str) -> Path:
    return output_dir / benchmark / f"seed{seed}" / method / "budget_1024" / "result.json"


def write_or_validate_protocol(path: Path, payload: dict) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise ValueError(f"Existing FNO protocol does not match this invocation: {path}")
        return
    save_json(path, payload)


def validate_completed_result(
    result_path: Path,
    selected: np.ndarray,
    source_path: Path,
    config: FNOConfig,
) -> None:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    if not (result_path.parent / "model.pt").exists():
        raise ValueError(f"Completed FNO result has no checkpoint: {result_path}")
    saved = np.asarray(payload.get("selected_indices", []), dtype=np.int64)
    if (
        payload.get("architecture") != "fno"
        or Path(payload.get("source_result", "")) != source_path
        or not np.array_equal(np.sort(saved), selected)
        or payload.get("training", {}).get("config") != config.to_dict()
        or payload.get("source_sha256") != file_sha256(source_path)
    ):
        raise ValueError(f"Existing FNO result cannot be safely resumed: {result_path}")


def train_transfer(
    benchmark: str,
    seed: int,
    method: str,
    data_path: Path,
    source_path: Path,
    output_dir: Path,
    config: FNOConfig,
    device: torch.device,
) -> dict:
    data = load_cns_dataset(data_path) if benchmark == "cns" else load_dataset(data_path)
    field_channels = getattr(data, "input_field_channels", 1)
    # CNS DeepONet coordinates repeat x with channel identifiers. FNO uses
    # one spatial grid and three actual physical field channels.
    grid_x = data.x[:data.input_field_shape[0], 0] if benchmark == "cns" else data.x
    selected, _ = load_source_selection(
        source_path,
        expected_method=method,
        expected_seed=seed,
        pool_size=data.train_a.shape[0],
    )
    result_path = output_result_path(output_dir, benchmark, seed, method)
    if result_path.exists():
        validate_completed_result(result_path, selected, source_path, config)
        print(f"Skipping verified completed FNO result: {result_path}", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    print(f"\n=== FNO transfer: {benchmark}, seed={seed}, source={method} ===", flush=True)
    started_at = time.perf_counter()
    input_mean = data.train_a.mean(axis=0, keepdims=True).astype(np.float32)
    input_std = np.maximum(data.train_a.std(axis=0, keepdims=True), 1.0e-6).astype(np.float32)
    model, training = train_fno(
        train_a=data.train_a,
        train_u=data.train_u,
        x=grid_x,
        field_dim=data.input_field_dim,
        field_shape=data.input_field_shape,
        indices=selected,
        input_mean=input_mean,
        input_std=input_std,
        config=config,
        seed=int(seed) + 13 * 1024,
        device=device,
        val_a=data.val_a,
        val_u=data.val_u,
        field_channels=field_channels,
    )
    validation_prediction = predict_fno(
        model,
        data.val_a,
        grid_x,
        data.input_field_dim,
        data.input_field_shape,
        input_mean,
        input_std,
        config.batch_size,
        device,
        field_channels,
    )
    test_prediction = predict_fno(
        model,
        data.test_a,
        grid_x,
        data.input_field_dim,
        data.input_field_shape,
        input_mean,
        input_std,
        config.batch_size,
        device,
        field_channels,
    )
    run_dir = result_path.parent
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "architecture": "fno",
            "config": config.to_dict(),
            "input_mean": input_mean,
            "input_std": input_std,
            "input_field_dim": int(data.input_field_dim),
            "input_field_shape": tuple(data.input_field_shape),
            "input_field_channels": field_channels,
            "output_channels": model.output_channels,
            "spatial_coordinates": grid_x,
            "selected_indices": selected,
            "source_result": str(source_path),
        },
        run_dir / "model.pt",
    )
    regime_count = int(
        max(data.train_regime.max(), data.val_regime.max(), data.test_regime.max())
    ) + 1
    result = {
        "kind": "frozen_selection_architecture_transfer",
        "architecture": "fno",
        "benchmark": benchmark,
        "method": method,
        "budget": 1024,
        "seed": int(seed),
        "training_seed": int(seed) + 13 * 1024,
        "data": str(data_path),
        "source_result": str(source_path),
        "source_sha256": file_sha256(source_path),
        "selected_indices": selected.astype(int).tolist(),
        "selected_regime_counts": np.bincount(
            data.train_regime[selected], minlength=regime_count
        ).astype(int).tolist(),
        "training": training,
        "validation": metric_summary(validation_prediction, data.val_u),
        "test": metric_summary(test_prediction, data.test_u),
        "test_per_regime": per_regime_metrics(
            test_prediction, data.test_u, data.test_regime
        ),
        "elapsed_seconds": float(time.perf_counter() - started_at),
    }
    save_json(result_path, result)
    print({"benchmark": benchmark, "seed": seed, "method": method, **result["test"]})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_dir", default="tailrisk_al/runs/fno_frozen_medium_budget1024"
    )
    parser.add_argument("--benchmarks", nargs="+", choices=["ce", "burgers", "darcy"], default=["ce", "burgers", "darcy"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=list(SEEDS), default=list(SEEDS))
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="Validate the complete frozen manifest and write protocol.json without training.",
    )
    args = parser.parse_args()
    if int(args.epochs) <= 0:
        raise ValueError("--epochs must be positive")

    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for benchmark in args.benchmarks:
        for seed in args.seeds:
            data_path = Path(DATASETS[(benchmark, int(seed))])
            if not data_path.exists():
                raise FileNotFoundError(f"Missing frozen dataset: {data_path}")
            data = load_dataset(data_path)
            for method in args.methods:
                source_path = Path(SOURCE_RESULTS[(benchmark, int(seed), method)])
                selected, _ = load_source_selection(
                    source_path,
                    expected_method=method,
                    expected_seed=int(seed),
                    pool_size=data.train_a.shape[0],
                )
                jobs.append(
                    {
                        "benchmark": benchmark,
                        "seed": int(seed),
                        "method": method,
                        "data": str(data_path),
                        "source_result": str(source_path),
                        "source_sha256": file_sha256(source_path),
                        "selected_indices_sha256": hashlib.sha256(
                            selected.astype("<i8", copy=False).tobytes()
                        ).hexdigest(),
                        "config": fno_config(benchmark, args.epochs).to_dict(),
                    }
                )
    protocol = {
        "kind": "frozen_selection_architecture_transfer",
        "architecture": "fno",
        "budget": 1024,
        "benchmarks": args.benchmarks,
        "seeds": args.seeds,
        "methods": args.methods,
        "device": str(device),
        "jobs": jobs,
    }
    write_or_validate_protocol(output_dir / "protocol.json", protocol)
    if args.validate_only:
        print(f"Validated {len(jobs)} frozen FNO transfer jobs: {output_dir}", flush=True)
        return

    results = []
    started_at = time.perf_counter()
    for job in jobs:
        results.append(
            train_transfer(
                benchmark=job["benchmark"],
                seed=job["seed"],
                method=job["method"],
                data_path=Path(job["data"]),
                source_path=Path(job["source_result"]),
                output_dir=output_dir,
                config=fno_config(job["benchmark"], args.epochs),
                device=device,
            )
        )
    save_json(
        output_dir / "summary.json",
        {
            "kind": "frozen_selection_architecture_transfer",
            "architecture": "fno",
            "budget": 1024,
            "elapsed_seconds": float(time.perf_counter() - started_at),
            "results": [
                {
                    "benchmark": result["benchmark"],
                    "seed": result["seed"],
                    "method": result["method"],
                    "best_epoch": result["training"]["best_epoch"],
                    "validation": result["validation"],
                    "test": result["test"],
                }
                for result in results
            ],
        },
    )
    print(f"Saved FNO transfer suite: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
