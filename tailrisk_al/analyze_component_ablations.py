"""Audit and summarize the frozen budget-1024 component-ablation suite.

This module performs analysis only. It never trains a model or changes any
selected set. Positive paired percentage changes mean that removing a
component increased error relative to the proposed static Residual-Tail method.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tailrisk_al.run_component_ablations import METHODS, PDES, SEEDS, build_jobs


METRICS = (
    "relative_l2",
    "relative_l2_q95",
    "relative_l2_cvar90",
    "rmse",
    "sample_rmse_q95",
)
TAIL_METRICS = ("relative_l2_q95", "relative_l2_cvar90")
METHOD_LABELS = {
    "residual_tail_static_no_clustering": "No stratification",
    "residual_tail_static_variance_signal": "Variance instead of residual risk",
    "residual_tail_static_no_crossfit": "In-sample instead of OOF risk",
    "residual_tail_static_no_diversity": "No diversity",
}
PDE_LABELS = {"ce": "CE", "burgers": "Burgers", "darcy": "Darcy", "cns": "CNS"}


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def reference_path(pde: str, seed: int) -> Path:
    if pde == "ce":
        root = Path(f"tailrisk_al/runs/ce_medium_controlled_ablations_seed{seed}")
    elif pde == "burgers":
        root = Path(f"tailrisk_al/runs/burgers_medium_controlled_ablations_seed{seed}")
    elif pde == "darcy" and seed == 42:
        root = Path("tailrisk_al/runs/static_allocation_darcy_cns_seed42/darcy")
    elif pde == "darcy":
        root = Path(f"tailrisk_al/runs/static_low_budget_confirmation/darcy_seed{seed}_static")
    elif pde == "cns" and seed == 42:
        root = Path("tailrisk_al/runs/static_allocation_darcy_cns_seed42/cns")
    elif pde == "cns":
        root = Path(
            "tailrisk_al/runs/static_low_budget_confirmation/"
            f"cns_seed{seed}_residual_tail_static_allocation"
        )
    else:
        raise ValueError(f"Unknown PDE/seed pair: {pde}/{seed}")
    return root / "residual_tail_static_allocation/budget_1024/result.json"


def audit_job(root: Path, job, expected_allocator: str = "static_risk_mass") -> tuple[dict, dict]:
    job_root = root / job.name
    method_root = job_root / job.method
    result_path = method_root / "budget_1024/result.json"
    model_path = method_root / "budget_1024/model.pt"
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    result = load_json(result_path)
    protocol = load_json(job_root / "protocol.json")
    if result["method"] != job.method or int(result["seed"]) != job.seed:
        raise ValueError(f"Result identity mismatch: {result_path}")
    if int(result["budget"]) != 1024:
        raise ValueError(f"Wrong result budget: {result_path}")
    selected = np.asarray(result["selected_indices"], dtype=np.int64)
    if selected.size != 1024 or np.unique(selected).size != 1024:
        raise ValueError(f"Invalid final selected set: {result_path}")
    if selected.min() < 0 or selected.max() >= 10000:
        raise ValueError(f"Out-of-range selected index: {result_path}")
    values = np.asarray([result["test"][metric] for metric in METRICS], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite metric: {result_path}")
    expected_eval = 40 if job.pde == "burgers" else 20
    if (
        protocol["device"] != "cuda"
        or int(protocol["probe_config"]["epochs"]) != 150
        or int(protocol["final_config"]["epochs"]) != 400
        or int(protocol["final_config"]["eval_every"]) != expected_eval
        or int(protocol["initial_n"]) != 256
        or int(protocol["query_size"]) != 256
        or list(protocol["budgets"]) != [1024]
    ):
        raise ValueError(f"Frozen training protocol mismatch: {job_root}")
    expected_clusters = 1 if job.method.endswith("no_clustering") else 10
    if int(protocol["acquisition_config"]["clusters"]) != expected_clusters:
        raise ValueError(f"Cluster intervention mismatch: {job_root}")

    previous = np.asarray(protocol["initial_indices"], dtype=np.int64)
    for round_id, before in enumerate((256, 512, 768), start=1):
        round_path = method_root / f"round_{round_id:02d}.json"
        trace_path = method_root / f"round_{round_id:02d}_acquisition.npz"
        round_payload = load_json(round_path)
        if not trace_path.exists():
            raise FileNotFoundError(trace_path)
        added = np.asarray(round_payload["added_indices"], dtype=np.int64)
        after = np.asarray(round_payload["selected_indices"], dtype=np.int64)
        if (
            int(round_payload["round"]) != round_id
            or int(round_payload["before_n"]) != before
            or int(round_payload["after_n"]) != before + 256
            or added.size != 256
            or np.unique(added).size != 256
            or after.size != before + 256
            or np.unique(after).size != after.size
            or not np.array_equal(np.sort(np.concatenate([previous, added])), after)
        ):
            raise ValueError(f"Invalid sequential acquisition history: {round_path}")
        diagnostics = round_payload["diagnostics"]
        expected_target = "in_sample" if job.method.endswith("no_crossfit") else "cross_fitted"
        expected_within = "highest_risk" if job.method.endswith("no_diversity") else "risk_weighted_coverage"
        expected_signal = (
            "ensemble_variance" if job.method.endswith("static_variance_signal")
            else "residual_predictor"
        )
        fold_ids = np.asarray(diagnostics["fold_ids"], dtype=np.int64)
        if (
            diagnostics["allocator"] != expected_allocator
            or diagnostics["risk_signal"] != expected_signal
            or diagnostics["residual_target_mode"] != expected_target
            or diagnostics["within_selector"] != expected_within
            or int(diagnostics["selected_n"]) != 256
            or len(diagnostics["quotas"]) != expected_clusters
        ):
            raise ValueError(f"Ablation intervention mismatch: {round_path}")
        if expected_target == "in_sample":
            if not np.all(fold_ids == -1):
                raise ValueError(f"In-sample fold markers are invalid: {round_path}")
        elif set(np.unique(fold_ids).tolist()) != {0, 1, 2}:
            raise ValueError(f"OOF fold markers are invalid: {round_path}")
        with np.load(trace_path) as trace:
            if not np.array_equal(
                np.sort(np.asarray(trace["selected_indices"], dtype=np.int64)),
                np.sort(added),
            ):
                raise ValueError(f"JSON/NPZ selected sets differ: {trace_path}")
        previous = after
    if not np.array_equal(previous, selected):
        raise ValueError(f"Final result does not match round history: {result_path}")

    reference_result_path = reference_path(job.pde, job.seed)
    reference = load_json(reference_result_path)
    if (
        reference["method"] != "residual_tail_static_allocation"
        or int(reference["seed"]) != job.seed
        or int(reference["budget"]) != 1024
    ):
        raise ValueError(f"Reference identity mismatch for {job.pde}/seed{job.seed}")
    reference_root = reference_result_path.parents[2]
    reference_protocol = load_json(reference_root / "protocol.json")
    if (
        protocol["data"] != reference_protocol["data"]
        or not np.array_equal(
            np.asarray(protocol["initial_indices"], dtype=np.int64),
            np.asarray(reference_protocol["initial_indices"], dtype=np.int64),
        )
    ):
        raise ValueError(f"Ablation/reference pairing mismatch: {job_root}")
    with np.load(job_root / "region_partition.npz") as partition:
        if job.method.endswith("no_clustering"):
            if (
                set(np.unique(partition["train_clusters"]).tolist()) != {0}
                or not np.allclose(partition["target_mass"], np.asarray([1.0]))
            ):
                raise ValueError(f"Global-region intervention mismatch: {job_root}")
        else:
            with np.load(reference_root / "region_partition.npz") as reference_partition:
                if (
                    not np.array_equal(
                        partition["train_clusters"],
                        reference_partition["train_clusters"],
                    )
                    or not np.allclose(
                        partition["target_mass"],
                        reference_partition["target_mass"],
                    )
                ):
                    raise ValueError(f"Frozen partition mismatch: {job_root}")
    return result, reference


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(cells: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for method in METHODS:
        for pde in (*PDES, "overall"):
            group = [
                row for row in cells
                if row["method"] == method and (pde == "overall" or row["pde"] == pde)
            ]
            if not group:
                continue
            summary = {
                "method": method,
                "pde": pde,
                "n": len(group),
                "joint_tail_worse_n": sum(
                    row["relative_l2_q95_ratio"] > 1.0
                    and row["relative_l2_cvar90_ratio"] > 1.0
                    for row in group
                ),
                "joint_tail_better_n": sum(
                    row["relative_l2_q95_ratio"] < 1.0
                    and row["relative_l2_cvar90_ratio"] < 1.0
                    for row in group
                ),
            }
            tail_ratios: list[float] = []
            for metric in METRICS:
                ablation = np.asarray([row[metric] for row in group], dtype=float)
                reference = np.asarray([row[f"reference_{metric}"] for row in group], dtype=float)
                ratios = ablation / reference
                summary[f"{metric}_mean"] = float(ablation.mean())
                summary[f"{metric}_std"] = float(ablation.std(ddof=1)) if len(group) > 1 else 0.0
                summary[f"reference_{metric}_mean"] = float(reference.mean())
                summary[f"{metric}_paired_ratio"] = float(ratios.mean())
                summary[f"{metric}_change_percent"] = float(100.0 * (ratios.mean() - 1.0))
                if metric in TAIL_METRICS:
                    tail_ratios.extend(ratios.tolist())
            summary["tail_paired_ratio"] = float(np.mean(tail_ratios))
            summary["tail_change_percent"] = float(100.0 * (np.mean(tail_ratios) - 1.0))
            rows.append(summary)
    return rows


def plot_tail_heatmap(summary: list[dict], output_dir: Path) -> None:
    columns = (*PDES, "overall")
    methods = [m for m in METHODS if any(r["method"] == m for r in summary)]
    matrix = np.asarray(
        [
            [
                next(
                    row["tail_change_percent"]
                    for row in summary
                    if row["method"] == method and row["pde"] == pde
                )
                for pde in columns
            ]
            for method in methods
        ],
        dtype=float,
    )
    bound = max(1.0, float(np.max(np.abs(matrix))))
    fig, axis = plt.subplots(figsize=(8.2, 3.3), constrained_layout=True)
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    axis.set_xticks(range(len(columns)), [PDE_LABELS.get(pde, "Overall") for pde in columns])
    axis.set_yticks(range(len(methods)), [METHOD_LABELS[method] for method in methods])
    axis.set_title("Tail-error change after removing each component")
    axis.set_xlabel("Positive = removal worsens mean paired Q95/CVaR90")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            color = "white" if abs(value) > 0.55 * bound else "black"
            axis.text(column, row, f"{value:+.1f}%", ha="center", va="center", color=color)
    colorbar = fig.colorbar(image, ax=axis, shrink=0.88)
    colorbar.set_label("Paired tail change (%)")
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"fig_component_ablation_tail_heatmap.{suffix}", dpi=220)
    plt.close(fig)


def main() -> None:
    root = Path("tailrisk_al/runs/component_ablations_budget1024")
    output_dir = Path("tailrisk_al/reports/component_ablations")
    output_dir.mkdir(parents=True, exist_ok=True)
    cells: list[dict] = []
    jobs = build_jobs()
    pending_methods = []
    for method in METHODS:
        method_jobs = [job for job in jobs if job.method == method]
        present = [
            (root / job.name / method / "budget_1024/result.json").exists()
            for job in method_jobs
        ]
        if not all(present):
            pending_methods.append(method)
            print(f"Pending complete 12-cell block: {method} ({sum(present)}/12 results)")
    for job in jobs:
        if job.method in pending_methods:
            continue
        result, reference = audit_job(root, job)
        validation_history = [
            point
            for point in result["training"]["history"]
            if "val_relative_l2" in point
        ]
        last_change = 100.0 * (
            float(validation_history[-1]["val_relative_l2"])
            / float(validation_history[-2]["val_relative_l2"])
            - 1.0
        )
        row = {
            "pde": job.pde,
            "seed": job.seed,
            "method": job.method,
            "best_epoch": int(result["training"]["best_epoch"]),
            "last_validation_change_percent": last_change,
        }
        for metric in METRICS:
            value = float(result["test"][metric])
            baseline = float(reference["test"][metric])
            row[metric] = value
            row[f"reference_{metric}"] = baseline
            row[f"{metric}_ratio"] = value / baseline
            row[f"{metric}_change_percent"] = 100.0 * (value / baseline - 1.0)
        cells.append(row)
    if not cells:
        raise ValueError("No complete component-ablation block is available")
    summary = summarize(cells)
    write_rows(output_dir / "component_ablation_cells.csv", cells)
    write_rows(output_dir / "component_ablation_summary.csv", summary)
    plot_tail_heatmap(summary, output_dir)
    payload = {
        "audit": {
            "jobs": len(cells),
            "result_files": len(cells),
            "model_files": len(cells),
            "round_json_files": 3 * len(cells),
            "round_npz_files": 3 * len(cells),
            "best_epoch_400_n": sum(row["best_epoch"] == 400 for row in cells),
            "max_abs_last_validation_change_percent": max(
                abs(row["last_validation_change_percent"]) for row in cells
            ),
            "status": "incomplete" if pending_methods else "pass",
            "completed_blocks_audit": "pass",
            "expected_jobs": len(jobs),
            "pending_methods": pending_methods,
        },
        "summary": summary,
    }
    (output_dir / "component_ablation_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"Audited {len(cells)}/{len(jobs)} trajectories: completed blocks PASS")
    for row in summary:
        if row["pde"] == "overall":
            print(
                f"{METHOD_LABELS[row['method']]}: tail {row['tail_change_percent']:+.3f}%, "
                f"Q95 {row['relative_l2_q95_change_percent']:+.3f}%, "
                f"CVaR90 {row['relative_l2_cvar90_change_percent']:+.3f}%, "
                f"joint-worse {row['joint_tail_worse_n']}/{row['n']}"
            )
    print(f"Saved component-ablation analysis: {output_dir}")


if __name__ == "__main__":
    main()
