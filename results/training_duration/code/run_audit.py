"""Run the 18 fixed-selection Burgers audits. Default: read-only preflight.

Use the Python environment containing the project's numpy and torch packages.
No acquisition is rerun. Completed, validated jobs are skipped on restart.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from datetime import datetime
import zipfile

OURS = "residual_tail_static_allocation"
METHODS = (OURS, "target_mass_random", "ensemble_uncertainty")
METRICS = ("relative_l2", "relative_l2_cvar90")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def source_path(project, seed, budget, method):
    if method == OURS:
        folder = (f"burgers_medium_controlled_ablations_seed{seed}" if budget == 1024
                  else f"static_high_budget_confirmation/burgers_seed{seed}_static_b4096")
    elif seed != 42:
        stage = "gate" if budget == 1024 else "high_budget"
        folder = f"burgers_medium_retained_{stage}_seed{seed}"
    elif method == "target_mass_random":
        folder = "burgers_medium_target_mass_seed42" if budget == 1024 else "burgers_medium_target_mass_high_budget_seed42"
    else:
        folder = "burgers_medium_standard_baselines_seed42" if budget == 1024 else "burgers_medium_competitive_high_budget_seed42"
    return project / "tailrisk_al/runs" / folder / method / f"budget_{budget}/result.json"


def checked_result(path, job, epochs):
    result = read(path)
    for key in ("method", "seed", "budget"):
        if result[key] != job[key]:
            raise ValueError(f"{path}: mismatched {key}")
    if result["selected_indices"] != job["source_result"]["selected_indices"]:
        raise ValueError(f"{path}: selected samples changed")
    expected = dict(job["source_result"]["training"]["config"], epochs=epochs)
    if result["training"]["config"] != expected:
        raise ValueError(f"{path}: training configuration changed")
    history = result["training"]["history"]
    if not history or history[-1]["epoch"] != epochs:
        raise ValueError(f"{path}: incomplete training history")
    if not 1 <= result["training"]["best_epoch"] <= epochs:
        raise ValueError(f"{path}: invalid best epoch")
    for split in ("validation", "test"):
        for metric in METRICS:
            if not math.isfinite(result[split][metric]):
                raise ValueError(f"{path}: non-finite {split}/{metric}")
    return result


def write_csv(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def summarize(output, jobs, completed):
    cells, curves = [], []
    for job in jobs:
        for epochs, result in [(400, job["source_result"]), (800, completed[job["name"]])]:
            cells.append(dict(seed=job["seed"], budget=job["budget"], method=job["method"],
                              epochs=epochs, best_epoch=result["training"]["best_epoch"],
                              **{m: result["test"][m] for m in METRICS}))
            for record in result["training"]["history"]:
                curves.append(dict(seed=job["seed"], budget=job["budget"], method=job["method"],
                                   epochs=epochs, epoch=record["epoch"], train_loss=record["train_loss"],
                                   val_relative_l2=record.get("val_relative_l2", "")))
    index = {(r["seed"], r["budget"], r["method"], r["epochs"]): r for r in cells}
    paired = []
    for budget in (1024, 4096):
        for epochs in (400, 800):
            for baseline in METHODS[1:]:
                for metric in METRICS:
                    gains = [100 * (1 - index[s, budget, OURS, epochs][metric] /
                                    index[s, budget, baseline, epochs][metric]) for s in (42, 43, 44)]
                    paired.append(dict(budget=budget, epochs=epochs, baseline=baseline, metric=metric,
                                       mean_paired_gain_percent=statistics.mean(gains),
                                       seed_sd_percent=statistics.stdev(gains), wins=sum(g > 0 for g in gains), n=3))
    write_csv(output / "test_cells_400_800.csv", cells)
    write_csv(output / "training_validation_histories.csv", curves)
    write_csv(output / "paired_gains_400_800.csv", paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True, help="Directory containing tailrisk_al")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Actually train; otherwise preflight only")
    mode.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = (args.output_root or project / "tailrisk_al/runs/burgers_static_convergence800_20261130").resolve()
    archive = project / "tailrisk_al/reports/NEUROCOMPUTING_SUBMISSION/03_numerical_data.zip"
    with zipfile.ZipFile(archive) as z:
        published = list(csv.DictReader(io.StringIO(z.read("data/all_policy_cells.csv").decode("utf-8-sig"))))
    published = {(int(r["seed"]), int(r["budget"]), r["method"]): r for r in published
                 if r["architecture"] == "DeepONet" and r["pde"] == "burgers"}
    jobs = []
    import numpy as np
    data_hashes = {}
    common_config = None
    for seed in (42, 43, 44):
        data = project / f"tailrisk_al/data/burgers_medium_seed{seed}.npz"
        data_hashes[str(data)] = digest(data)
        with np.load(data) as arrays:
            n = arrays["train_a"].shape[0]
        for budget in (1024, 4096):
            for method in METHODS:
                path = source_path(project, seed, budget, method)
                source = read(path)
                indices = source["selected_indices"]
                if len(indices) != budget or indices != sorted(set(indices)) or min(indices) < 0 or max(indices) >= n:
                    raise ValueError(f"Invalid or unsorted selection: {path}")
                job = dict(seed=seed, budget=budget, method=method, source_result=source,
                           source=str(path), data=str(data), name=f"s{seed}_b{budget}_{method}")
                checked_result(path, job, 400)
                config = source["training"]["config"]
                if config["eval_every"] != 40 or config["log_every"] != 40:
                    raise ValueError(f"Expected original 40-epoch interval: {path}")
                if common_config is not None and config != common_config:
                    raise ValueError(f"Different source training configuration: {path}")
                common_config = config
                for metric in METRICS:
                    if not math.isclose(source["test"][metric], float(published[seed, budget, method][metric]), rel_tol=1e-9, abs_tol=1e-12):
                        raise ValueError(f"Source does not match current paper: {path} ({metric})")
                jobs.append(job)
    code_hashes = {name: digest(project / "tailrisk_al" / name) for name in
                   ("audit_convergence.py", "model.py", "run_burgers.py", "burgers_data.py")}
    manifest = dict(protocol="Fixed current selections; fresh 800-epoch cosine schedule; validation every 40 epochs",
                    device=args.device, datasets=data_hashes, code=code_hashes,
                    jobs=[{k: v for k, v in j.items() if k != "source_result"} | {"source_sha256": digest(Path(j["source"]))} for j in jobs])
    print(f"PREFLIGHT PASS: {len(jobs)} jobs; all 400-epoch metrics match the current submission attachment.")
    print(f"Output: {output}")
    if (output / "manifest.json").exists() and read(output / "manifest.json") != manifest:
        raise ValueError("Existing output has a different protocol/source/code. Use a NEW --output-root.")
    if not args.run and not args.summarize_only:
        print("No training started and no results written. Add --run to train.")
        return
    if args.run:
        import torch
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in this Python environment. Use the project CUDA environment or explicitly --device cpu.")
        output.mkdir(parents=True, exist_ok=True)
        save(output / "manifest.json", manifest)
        save(output / "environment.json", dict(python=sys.version, numpy=np.__version__, torch=torch.__version__,
                                               cuda=torch.version.cuda, executable=sys.executable))
    elif not (output / "manifest.json").exists():
        raise FileNotFoundError("No matching audit manifest; run the audit first.")
    completed = {}
    for number, job in enumerate(jobs, 1):
        jobdir = output / job["name"]
        candidates = sorted(jobdir.glob(f"attempt_*/{job['method']}/budget_{job['budget']}/result.json"))
        if candidates:
            path = candidates[-1]
            completed[job["name"]] = checked_result(path, job, 800)
            if not path.with_name("model.pt").is_file():
                raise FileNotFoundError(f"Missing model checkpoint: {path}")
            print(f"[{number}/18] SKIP completed: {job['name']}")
            continue
        if args.summarize_only:
            raise RuntimeError(f"Incomplete job: {job['name']}; rerun with --run.")
        attempt = jobdir / datetime.now().strftime("attempt_%Y%m%d_%H%M%S_%f")
        attempt.mkdir(parents=True, exist_ok=False)
        command = [sys.executable, "-B", "-u", "-m", "tailrisk_al.audit_convergence",
                   "--data", job["data"], "--source_results", job["source"], "--output_dir", str(attempt),
                   "--budget", str(job["budget"]), "--epochs", "800", "--eval_every", "40",
                   "--seed", str(job["seed"]), "--device", args.device]
        save(attempt / "command.json", command)
        print(f"[{number}/18] RUN: {job['name']}", flush=True)
        env = dict(os.environ, OMP_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="1", PYTHONIOENCODING="utf-8")
        with (attempt / "training.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=project, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
        if code:
            raise RuntimeError(f"Training failed (exit {code}); see {attempt / 'training.log'}. Restart with the same command.")
        path = attempt / job["method"] / f"budget_{job['budget']}/result.json"
        completed[job["name"]] = checked_result(path, job, 800)
    summarize(output, jobs, completed)
    print(f"DONE: 18/18 jobs validated. Three comparison/history CSV files saved in {output}")


if __name__ == "__main__":
    main()
