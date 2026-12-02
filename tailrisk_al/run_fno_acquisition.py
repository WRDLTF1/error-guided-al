"""Frozen four-PDE FNO -> FNO sequential acquisition comparison.

Run from the project root. --dry_run validates the manifest without training.
Each method/seed has two stages: 512, then continuation to 1024. Completed
stages are verified and skipped; an interrupted incomplete stage is restarted.
No DeepONet-acquired model-dependent selections are imported.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from tailrisk_al.acquisition import AcquisitionConfig
from tailrisk_al.burgers_data import load_dataset
from tailrisk_al.cns_data import load_dataset as load_cns_dataset
from tailrisk_al.fno_acquisition_model import FNOALConfig, FlatInputFNO
from tailrisk_al.run_burgers import save_json
from tailrisk_al.run_fno_transfer import DATASETS, file_sha256, write_or_validate_protocol

PDES = ("ce", "burgers", "darcy", "cns")
SEEDS = (42, 43, 44)
METHODS = ("random", "target_mass_random", "coreset_latent",
           "ensemble_uncertainty", "lcmd_latent", "residual_tail_static_allocation")
BUDGETS = (512, 1024)
FINAL_EPOCHS = {"ce": 400, "burgers": 800, "darcy": 800, "cns": 800}


def data_path(pde: str, seed: int) -> str:
    return "tailrisk_al/data/cns_medium_seed42.npz" if pde == "cns" else DATASETS[pde, seed]


def stage_path(root: Path, job: dict, budget: int) -> Path:
    return root / job["pde"] / f"seed{job['seed']}" / job["method"] / f"stage_{budget}"


def configs(job: dict, stage: Path) -> tuple[FNOALConfig, FNOALConfig]:
    pde = job["pde"]
    common = dict(width=32, batch_size=16 if pde == "darcy" else 64,
                  modes1=12 if pde == "darcy" else 16,
                  modes2=12 if pde == "darcy" else 0,
                  padding=4 if pde in {"darcy", "cns"} else 0,
                  field_shape=tuple(job["field_shape"]), field_channels=job["field_channels"],
                  output_channels=job["output_channels"])
    probe = FNOALConfig(**common, epochs=150, eval_every=20, log_every=50,
                        monitor_data=job["data"], audit_dir=str(stage / "probe_audits"))
    final = FNOALConfig(**common, epochs=FINAL_EPOCHS[pde], eval_every=20, log_every=20)
    return probe, final


def command_for(root: Path, job: dict, budget: int, device: str) -> list[str]:
    stage = stage_path(root, job, budget)
    probe, final = configs(job, stage)
    command = [sys.executable, "-m", "tailrisk_al.run_cns" if job["pde"] == "cns"
               else "tailrisk_al.run_burgers", "--data", job["data"],
               "--output_dir", str(stage), "--methods", job["method"],
               "--architecture", "fno", "--initial_n", "256", "--query_size", "256",
               "--budgets", str(budget), "--seed", str(job["seed"]), "--clusters", "10",
               "--folds", "3", "--risk_quantile", "0.90", "--probe_epochs", str(probe.epochs),
               "--final_epochs", str(final.epochs), "--final_eval_every", "20",
               "--batch_size", str(final.batch_size), "--width", "32",
               "--fno_modes", str(final.modes1), "--fno_padding", str(final.padding),
               "--device", device]
    if budget == 1024:
        command += ["--resume_dir", str(stage_path(root, job, 512)), "--resume_budget", "512"]
    return command


def canonical(value):
    return json.loads(json.dumps(value))


def validate_stage(root: Path, job: dict, budget: int) -> bool:
    stage = stage_path(root, job, budget)
    result_path = stage / job["method"] / f"budget_{budget}" / "result.json"
    if not result_path.exists():
        return False
    if not (result_path.parent / "model.pt").exists():
        raise ValueError(f"Result without checkpoint: {result_path}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    protocol = json.loads((stage / "protocol.json").read_text(encoding="utf-8"))
    probe, final = configs(job, stage)
    expected = {"data": job["data"], "methods": [job["method"]], "seed": job["seed"],
                "initial_n": 256, "query_size": 256, "budgets": [budget],
                "probe_config": canonical(probe.to_dict()), "final_config": canonical(final.to_dict()),
                "acquisition_config": AcquisitionConfig().to_dict()}
    if any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Stage protocol mismatch: {stage}")
    for key, value in {"method": job["method"], "seed": job["seed"], "budget": budget,
                       "architecture": "fno", "acquisition_architecture": "fno"}.items():
        if result.get(key) != value:
            raise ValueError(f"Result identity mismatch: {result_path}/{key}")
    if result["training"]["config"] != canonical(final.to_dict()):
        raise ValueError(f"Final FNO config mismatch: {result_path}")
    if result["training"].get("seed") != job["seed"] + 13 * budget:
        raise ValueError(f"Unpaired final training seed: {result_path}")
    if not np.isfinite([result["test"][m] for m in
                       ("relative_l2", "relative_l2_q95", "relative_l2_cvar90", "rmse")]).all():
        raise ValueError(f"Non-finite metrics: {result_path}")
    initial = np.sort(np.random.default_rng(job["seed"]).choice(job["pool_size"], 256, replace=False))
    if not np.array_equal(initial, protocol["initial_indices"]):
        raise ValueError(f"Unpaired initial set: {stage}")
    previous = initial
    if budget == 1024:
        if not validate_stage(root, job, 512):
            raise ValueError(f"Missing first stage: {stage}")
        earlier = stage_path(root, job, 512) / job["method"] / "budget_512/result.json"
        previous = np.asarray(json.loads(earlier.read_text(encoding="utf-8"))["selected_indices"])
    start_round = 1 if budget == 512 else 2
    audits = [json.loads(p.read_text(encoding="utf-8"))
              for p in (stage / "probe_audits").glob("seed*.json")]
    expected_probe_n = {"random": 0, "target_mass_random": 0, "coreset_latent": 1,
                        "lcmd_latent": 1, "ensemble_uncertainty": 3,
                        "residual_tail_static_allocation": 3}[job["method"]]
    if len(audits) != expected_probe_n * (1 if budget == 512 else 2):
        raise ValueError(f"Missing or ambiguous probe audit histories: {stage}")
    for round_id in range(start_round, (budget - 256) // 256 + 1):
        path = stage / job["method"] / f"round_{round_id:02d}.json"
        trace = json.loads(path.read_text(encoding="utf-8"))
        added = np.asarray(trace["added_indices"], dtype=np.int64)
        if (added.size != 256 or np.unique(added).size != 256
                or added.min() < 0 or added.max() >= job["pool_size"]
                or np.intersect1d(previous, added).size):
            raise ValueError(f"Invalid acquisition batch: {path}")
        if job["method"] != "random":
            with np.load(path.with_name(f"round_{round_id:02d}_acquisition.npz")) as arrays:
                if not np.array_equal(np.sort(arrays["selected_indices"]), np.sort(added)):
                    raise ValueError(f"JSON/NPZ selection mismatch: {path}")
                if not np.array_equal(arrays["labeled_indices"], previous):
                    raise ValueError(f"Probe labeled set differs from previous round: {path}")
                for fold in range(expected_probe_n):
                    seed = job["seed"] + 10000 * round_id + (
                        1009 * (fold + 1) if expected_probe_n == 3 else 1409)
                    matching = [a for a in audits if a.get("seed") == seed]
                    if len(matching) != 1:
                        raise ValueError(f"Unpaired probe seed: {path}/{seed}")
                    audit = matching[0]
                    trained = previous[arrays["fold_ids"] != fold] if expected_probe_n == 3 else previous
                    if (audit.get("architecture") != "fno"
                            or audit.get("checkpoint_rule") != "last_epoch"
                            or audit["config"] != canonical(probe.to_dict())
                            or not np.array_equal(audit["train_indices"], trained)
                            or len(audit["history"]) != probe.epochs):
                        raise ValueError(f"Invalid FNO training/fold audit: {path}/{seed}")
        previous = np.sort(np.concatenate((previous, added)))
        if not np.array_equal(previous, trace["selected_indices"]):
            raise ValueError(f"Non-nested round: {path}")
        if trace["diagnostics"].get("acquisition_architecture") != "fno":
            raise ValueError(f"Wrong acquisition backend: {path}")
        if job["method"] == "residual_tail_static_allocation":
            for key, value in {"allocator": "static_risk_mass", "risk_signal": "residual_predictor",
                               "within_selector": "risk_weighted_coverage"}.items():
                if trace["diagnostics"].get(key) != value:
                    raise ValueError(f"RISC-AL rule changed: {path}/{key}")
    if not np.array_equal(previous, result["selected_indices"]):
        raise ValueError(f"Final/round selection mismatch: {result_path}")
    return True


def prepare_jobs(root: Path) -> list[dict]:
    jobs = []
    hashes = {}
    for pde in PDES:
        for seed in SEEDS:
            path = data_path(pde, seed)
            data = (load_cns_dataset if pde == "cns" else load_dataset)(path)
            if path not in hashes:
                hashes[path] = file_sha256(Path(path))
            spec = dict(pde=pde, seed=seed, data=path, data_sha256=hashes[path],
                        field_shape=list(data.input_field_shape), pool_size=int(data.train_a.shape[0]),
                        field_channels=int(getattr(data, "input_field_channels", 1)),
                        output_channels=int(getattr(data, "output_channels", 1)))
            # Instantiate only: no training, no validation/test outcome read.
            config = configs(spec, root)[1]
            model = FlatInputFNO(data.train_a.shape[1], data.x, config)
            if data.train_u.shape[1] != int(np.prod(config.field_shape)) * config.output_channels:
                raise ValueError(f"FNO target layout mismatch: {pde}")
            del model
            for method in METHODS:
                jobs.append({**spec, "method": method})
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default="tailrisk_al/runs/fno_acquisition_medium")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    root = Path(args.output_dir)
    jobs = prepare_jobs(root)
    manifest = dict(kind="fno_acquisition_and_fno_retraining", architecture="fno", version=1,
                    budgets=list(BUDGETS), initial_n=256, query_size=256, jobs=jobs,
                    acquisition=AcquisitionConfig().to_dict(),
                    stage_configs=[{"stage": str(stage_path(root, job, b)),
                                    "probe": canonical(configs(job, stage_path(root, job, b))[0].to_dict()),
                                    "final": canonical(configs(job, stage_path(root, job, b))[1].to_dict())}
                                   for job in jobs for b in BUDGETS],
                    device=args.device,
                    convergence_rule="Validation-only audit; any probe schedule revision restarts all "
                    "model-dependent selectors/seeds of the affected PDE in a separate protocol. "
                    "No test-based tuning or dropping unfavorable cells.",
                    transfer="Deferred. No historical transfer result is reused here.")
    write_or_validate_protocol(root / "protocol.json", manifest)
    complete = sum(validate_stage(root, job, b) for job in jobs for b in BUDGETS)
    print(f"Validated {len(jobs)} FNO acquisition trajectories / 144 budget stages: "
          f"complete={complete}, pending={144-complete}", flush=True)
    if args.dry_run:
        print("Dry run only; no formal training started.")
        return
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate the pytorch environment")
    for job in jobs:
        for budget in BUDGETS:
            if validate_stage(root, job, budget):
                print(f"Skipping verified stage: {stage_path(root, job, budget)}", flush=True)
                continue
            subprocess.run(command_for(root, job, budget, args.device), check=True)
            if not validate_stage(root, job, budget):
                raise RuntimeError("Training exited without a complete validated result")
    save_json(root / "summary.json", {"trajectories": len(jobs), "validated_budget_stages": 144,
                                      "protocol": str(root / "protocol.json")})
    print(f"Saved FNO acquisition suite: {root}", flush=True)


if __name__ == "__main__":
    main()
