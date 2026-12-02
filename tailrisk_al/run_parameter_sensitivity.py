"""Run the pre-registered one-factor sensitivity study on all four PDEs.

The frozen proposed-method setting (K=10, tau=0.90) is reused from completed
runs and is never retrained here.  Each job changes exactly one quantity:
either the input-space K-means cluster count K or the conditional residual
quantile tau.  Jobs have isolated output directories and the suite is safe to
restart after interruption.  Expensive execution remains a user action.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


PDES = ("ce", "burgers", "darcy", "cns")
SEEDS = (42, 43, 44)
METHOD = "residual_tail_static_allocation"


@dataclass(frozen=True)
class SensitivityConfig:
    name: str
    clusters: int
    risk_quantile: float


# One-factor-at-a-time alternatives around the frozen K=10, tau=0.90 default.
# The default is deliberately absent because its completed results are reused.
SENSITIVITY_CONFIGS = (
    SensitivityConfig("tau080_k10", clusters=10, risk_quantile=0.80),
    SensitivityConfig("tau095_k10", clusters=10, risk_quantile=0.95),
    SensitivityConfig("tau090_k05", clusters=5, risk_quantile=0.90),
    SensitivityConfig("tau090_k20", clusters=20, risk_quantile=0.90),
)


@dataclass(frozen=True)
class Job:
    name: str
    pde: str
    module: str
    data: str
    seed: int
    config_name: str
    clusters: int
    risk_quantile: float
    eval_every: int


def build_jobs() -> list[Job]:
    shared = {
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
                module, data, eval_every = shared[pde]
            for config in SENSITIVITY_CONFIGS:
                jobs.append(
                    Job(
                        name=f"{pde}_seed{seed}_{config.name}",
                        pde=pde,
                        module=module,
                        data=data,
                        seed=seed,
                        config_name=config.name,
                        clusters=config.clusters,
                        risk_quantile=config.risk_quantile,
                        eval_every=eval_every,
                    )
                )
    return jobs


def complete(root: Path, job: Job) -> bool:
    result_dir = root / job.name / METHOD / "budget_1024"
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
        METHOD,
        "--initial_n",
        "256",
        "--query_size",
        "256",
        "--budgets",
        "1024",
        "--clusters",
        str(job.clusters),
        "--risk_quantile",
        str(job.risk_quantile),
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
        default="tailrisk_al/runs/parameter_sensitivity_budget1024",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pdes", nargs="+", choices=PDES, default=list(PDES))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=[config.name for config in SENSITIVITY_CONFIGS],
        default=[config.name for config in SENSITIVITY_CONFIGS],
    )
    parser.add_argument(
        "--jobs",
        nargs="+",
        help="Optional exact job names; overrides PDE/seed/config filters.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun selected jobs even when result and checkpoint both exist.",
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
    jobs_by_name = {job.name: job for job in all_jobs}
    if args.jobs:
        unknown = sorted(set(args.jobs) - set(jobs_by_name))
        if unknown:
            raise ValueError(f"Unknown sensitivity jobs: {unknown}")
        jobs = [jobs_by_name[name] for name in args.jobs]
    else:
        selected_pdes = set(args.pdes)
        selected_seeds = set(args.seeds)
        selected_configs = set(args.configs)
        jobs = [
            job
            for job in all_jobs
            if job.pde in selected_pdes
            and job.seed in selected_seeds
            and job.config_name in selected_configs
        ]

    missing_data = sorted({job.data for job in jobs if not Path(job.data).exists()})
    if missing_data:
        raise FileNotFoundError(f"Missing frozen datasets: {missing_data}")

    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "purpose": "one-factor numerical sensitivity of static Residual-Tail",
        "not_hyperparameter_tuning": True,
        "budget": 1024,
        "method": METHOD,
        "pdes": list(PDES),
        "seeds": list(SEEDS),
        "frozen_default": {"clusters": 10, "risk_quantile": 0.90},
        "new_configs": [asdict(config) for config in SENSITIVITY_CONFIGS],
        "jobs": [asdict(job) for job in all_jobs],
        "fixed_protocol": {
            "initial_n": 256,
            "query_size": 256,
            "budget": 1024,
            "folds": 3,
            "probe_epochs": 150,
            "final_epochs": 400,
            "batch_size": 64,
            "width": 128,
            "latent_dim": 64,
        },
        "primary_metrics": ["relative_l2_q95", "relative_l2_cvar90"],
        "secondary_metrics": ["relative_l2", "rmse", "sample_rmse_q95"],
        "interpretation_rules": {
            "robust_plateau": (
                "For every alternative, the overall paired mean tail-score ratio "
                "to the frozen default lies in [0.97, 1.03]."
            ),
            "effectiveness_retained": (
                "Every alternative jointly beats paired Random on Q95 and CVaR90 "
                "in at least 10 of the 12 PDE-seed blocks."
            ),
            "secondary_no_collapse": (
                "Every alternative has overall paired Relative-L2 and RMSE ratios "
                "to the frozen default no greater than 1.05."
            ),
            "optimization_warning": (
                "Flag, but do not adopt post hoc, any alternative that improves the "
                "overall tail score by more than 5% and improves at least three of "
                "the four PDE-level tail means."
            ),
        },
        "analysis_policy": (
            "Report every configuration and seed. The study tests robustness only; "
            "it cannot change the frozen proposed method or trigger selective reruns."
        ),
        "default_reference": (
            "Reuse the completed K=10, tau=0.90 proposed-method budget-1024 cells "
            "registered by the component-ablation analysis; do not retrain them."
        ),
    }
    (root / "parameter_sensitivity_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    pending = [job for job in jobs if args.force or not complete(root, job)]
    print(
        f"Parameter-sensitivity jobs: selected={len(jobs)}, "
        f"pending={len(pending)}, complete={len(jobs) - len(pending)}",
        flush=True,
    )
    for job in pending:
        command = command_for(root, job, args.device)
        print(f"\n===== sensitivity: {job.name} =====", flush=True)
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)
    if args.dry_run:
        print("Dry run complete; no training was started.", flush=True)
    else:
        print(f"Saved parameter sensitivity: {root}", flush=True)


if __name__ == "__main__":
    main()
