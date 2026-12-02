"""Retrain fixed active-learning selections under a longer shared schedule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tailrisk_al.burgers_data import load_dataset
from tailrisk_al.model import TrainConfig
from tailrisk_al.run_burgers import evaluate_budget, save_json


def load_fixed_selection(
    path: Path, expected_budget: int | None = None
) -> tuple[str, np.ndarray, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing source result: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    method = str(payload["method"])
    budget = int(payload["budget"])
    selected = np.asarray(payload["selected_indices"], dtype=np.int64)
    if expected_budget is not None and budget != int(expected_budget):
        raise ValueError(f"Expected budget {expected_budget}, found {budget}: {path}")
    if selected.size != budget or np.unique(selected).size != selected.size:
        raise ValueError(f"Invalid fixed selection: {path}")
    return method, np.sort(selected), payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="tailrisk_al/data/burgers_medium_seed42.npz")
    parser.add_argument("--source_results", nargs="+", required=True)
    parser.add_argument(
        "--output_dir",
        default="tailrisk_al/runs/burgers_medium_convergence_800_seed42",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Optional shared budget check. Omit to audit mixed budgets.",
    )
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument(
        "--eval_every",
        type=int,
        default=None,
        help="Validation/checkpoint interval (default: epochs // 20).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.eval_every is not None and args.eval_every <= 0:
        raise ValueError("--eval_every must be positive")

    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    data = load_dataset(args.data)
    input_mean = data.train_a.mean(axis=0, keepdims=True).astype(np.float32)
    input_std = np.maximum(data.train_a.std(axis=0, keepdims=True), 1.0e-6).astype(
        np.float32
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded = [
        (Path(path), *load_fixed_selection(Path(path), args.budget))
        for path in args.source_results
    ]
    methods = [method for _, method, _, _ in loaded]
    method_budgets = [
        (method, int(payload["budget"])) for _, method, _, payload in loaded
    ]
    if len(set(method_budgets)) != len(method_budgets):
        raise ValueError(
            f"Duplicate method-budget pairs in --source_results: {method_budgets}"
        )
    budgets = sorted({budget for _, budget in method_budgets})

    reference_config = loaded[0][3]["training"]["config"]
    fixed_fields = (
        "batch_size",
        "learning_rate",
        "weight_decay",
        "width",
        "depth",
        "latent_dim",
    )
    for path, _, _, payload in loaded[1:]:
        config = payload["training"]["config"]
        differences = [key for key in fixed_fields if config[key] != reference_config[key]]
        if differences:
            raise ValueError(f"Training config mismatch in {path}: {differences}")

    eval_every = args.eval_every or max(1, int(args.epochs) // 20)
    config = TrainConfig(
        epochs=int(args.epochs),
        batch_size=int(reference_config["batch_size"]),
        learning_rate=float(reference_config["learning_rate"]),
        weight_decay=float(reference_config["weight_decay"]),
        width=int(reference_config["width"]),
        depth=int(reference_config["depth"]),
        latent_dim=int(reference_config["latent_dim"]),
        eval_every=int(eval_every),
        log_every=int(eval_every),
    )

    save_json(
        output_dir / "protocol.json",
        {
            "kind": "fixed_selection_convergence_audit",
            "data": args.data,
            "budgets": budgets,
            "seed": int(args.seed),
            "source_results": [str(path) for path, _, _, _ in loaded],
            "methods": methods,
            "training_config": config.to_dict(),
            "device": str(device),
        },
    )

    results = []
    for path, method, selected, payload in loaded:
        budget = int(payload["budget"])
        print(f"\nFixed selection: {method}, budget={budget} <- {path}", flush=True)
        results.append(
            evaluate_budget(
                method,
                budget,
                selected,
                data,
                input_mean,
                input_std,
                config,
                int(args.seed),
                device,
                output_dir,
            )
        )

    save_json(
        output_dir / "summary.json",
        {
            "kind": "fixed_selection_convergence_audit",
            "data": args.data,
            "budgets": budgets,
            "epochs": int(args.epochs),
            "seed": int(args.seed),
            "results": [
                {
                    "method": result["method"],
                    "budget": result["budget"],
                    "selected_regime_counts": result["selected_regime_counts"],
                    "best_epoch": result["training"]["best_epoch"],
                    "validation": result["validation"],
                    "test": result["test"],
                }
                for result in results
            ],
        },
    )
    print(f"\nSaved convergence audit: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
