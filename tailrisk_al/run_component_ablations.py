"""Run the frozen one-factor component ablations on all four PDEs.

The proposed static Residual-Tail results are reused as references and are not
retrained. Each ablation/PDE/seed trajectory has an isolated output directory,
so an interrupted suite can be restarted without overwriting completed jobs.
Expensive execution remains a user action.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


METHODS = (
    "residual_tail_static_no_clustering",
    "residual_tail_static_variance_signal",
    "residual_tail_static_no_crossfit",
    "residual_tail_static_no_diversity",
)
PDES = ("ce", "burgers", "darcy", "cns")
SEEDS = (42, 43, 44)


@dataclass(frozen=True)
class Job:
    name: str
    pde: str
    module: str
    data: str
    method: str
    seed: int
    clusters: int
    eval_every: int


def build_jobs() -> list[Job]:
    specifications = {
        "ce": (
            "tailrisk_al.run_ce",
            "tailrisk_al/data/ce_medium_train10000_seed42.npz",
            20,
        ),
        "darcy": (
            "tailrisk_al.run_darcy",
            "tailrisk_al/data/darcy_medium_seed42.npz",
            20,
        ),
        "cns": (
            "tailrisk_al.run_cns",
            "tailrisk_al/data/cns_medium_seed42.npz",
            20,
        ),
    }
    jobs: list[Job] = []
    for pde in PDES:
        for seed in SEEDS:
            if pde == "burgers":
                module = "tailrisk_al.run_burgers"
                data = f"tailrisk_al/data/burgers_medium_seed{seed}.npz"
                eval_every = 40
            else:
                module, data, eval_every = specifications[pde]
            for method in METHODS:
                jobs.append(
                    Job(
                        name=f"{pde}_seed{seed}_{method}",
                        pde=pde,
                        module=module,
                        data=data,
                        method=method,
                        seed=seed,
                        clusters=(
                            1
                            if method == "residual_tail_static_no_clustering"
                            else 10
                        ),
                        eval_every=eval_every,
                    )
                )
    return jobs


def complete(root: Path, job: Job) -> bool:
    result_dir = root / job.name / job.method / "budget_1024"
    return (result_dir / "result.json").exists() and (result_dir / "model.pt").exists()


def command_for(root: Path, job: Job, device: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        job.module,
        "--data",
        job.data,
        "--output_dir",
        str(root / job.name),
        "--methods",
        job.method,
        "--initial_n",
        "256",
        "--query_size",
        "256",
        "--budgets",
        "1024",
        "--clusters",
        str(job.clusters),
        "--folds",
        "3",
        "--probe_epochs",
        "150",
        "--final_epochs",
        "400",
        "--final_eval_every",
        str(job.eval_every),
        "--batch_size",
        "64",
        "--width",
        "128",
        "--latent_dim",
        "64",
        "--seed",
        str(job.seed),
        "--device",
        device,
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_dir",
        default="tailrisk_al/runs/component_ablations_budget1024",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pdes", nargs="+", choices=PDES, default=list(PDES))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument(
        "--jobs",
        nargs="+",
        help="Optional exact job names; overrides the PDE/seed/method filters.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun selected jobs even when their result and checkpoint exist.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate inputs and print commands without starting training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.output_dir)
    all_jobs = build_jobs()
    by_name = {job.name: job for job in all_jobs}
    if args.jobs:
        unknown = sorted(set(args.jobs) - set(by_name))
        if unknown:
            raise ValueError(f"Unknown component-ablation jobs: {unknown}")
        jobs = [by_name[name] for name in args.jobs]
    else:
        pdes = set(args.pdes)
        seeds = set(args.seeds)
        methods = set(args.methods)
        jobs = [
            job
            for job in all_jobs
            if job.pde in pdes and job.seed in seeds and job.method in methods
        ]
    missing_data = sorted({job.data for job in jobs if not Path(job.data).exists()})
    if missing_data:
        raise FileNotFoundError(f"Missing frozen datasets: {missing_data}")

    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "purpose": "one-factor component ablation of static Residual-Tail",
        "budget": 1024,
        "seeds": list(SEEDS),
        "pdes": list(PDES),
        "methods": list(METHODS),
        "jobs": [asdict(job) for job in all_jobs],
        "interventions": {
            "residual_tail_static_variance_signal": (
                "replace conditional residual predictor with mean output-wise variance "
                "of the same three OOF probes, divided by median positive variance; "
                "retain K=10, deployment mass, regional Q80, static risk-mass quotas, "
                "cap and risk-weighted coverage; no marginal-CVaR allocation"
            ),
            "residual_tail_static_no_clustering": (
                "K=1; retain candidate residual prediction and global risk-weighted coverage"
            ),
            "residual_tail_static_no_crossfit": (
                "replace 3-fold OOF residuals with one probe's in-sample residuals only"
            ),
            "residual_tail_static_no_diversity": (
                "retain static regional quotas and select highest predicted risk per region"
            ),
        },
        "fixed_protocol": {
            "initial_n": 256,
            "query_size": 256,
            "budget": 1024,
            "folds": 3,
            "clusters": 10,
            "no_clustering_clusters": 1,
            "probe_epochs": 150,
            "final_epochs": 400,
            "batch_size": 64,
            "width": 128,
            "latent_dim": 64,
        },
        "primary_metrics": ["q95", "cvar90"],
        "secondary_metrics": ["relative_l2", "rmse", "sample_rmse_q95"],
        "analysis": (
            "For each ablation, report paired ablation/proposed ratios by PDE and "
            "overall across the 12 PDE-seed blocks. Ratios above one mean that "
            "removing the component worsens error. Report every result without tuning."
        ),
        "proposed_reference": {
            "ce": "tailrisk_al/runs/ce_medium_controlled_ablations_seed{seed}",
            "burgers": "tailrisk_al/runs/burgers_medium_controlled_ablations_seed{seed}",
            "darcy_seed42": "tailrisk_al/runs/static_allocation_darcy_cns_seed42/darcy",
            "darcy_seed43_44": "tailrisk_al/runs/static_low_budget_confirmation/darcy_seed{seed}_static",
            "cns_seed42": "tailrisk_al/runs/static_allocation_darcy_cns_seed42/cns",
            "cns_seed43_44": "tailrisk_al/runs/static_low_budget_confirmation/cns_seed{seed}_residual_tail_static_allocation",
        },
    }
    (root / "component_ablation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    pending = [job for job in jobs if args.force or not complete(root, job)]
    print(
        f"Component-ablation jobs: selected={len(jobs)}, pending={len(pending)}, "
        f"complete={len(jobs) - len(pending)}",
        flush=True,
    )
    for job in pending:
        command = command_for(root, job, args.device)
        print(f"\n===== component ablation: {job.name} =====", flush=True)
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)
    if args.dry_run:
        print("Dry run complete; no training was started.", flush=True)
    else:
        print(f"Saved component ablation suite: {root}", flush=True)


if __name__ == "__main__":
    main()
