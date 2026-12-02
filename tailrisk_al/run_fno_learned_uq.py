"""Frozen FNO Learned-UQ acquisition extension. Defaults to read-only preflight."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import traceback
from pathlib import Path
from statistics import mean, stdev

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np

from tailrisk_al import run_fno_acquisition as original
from tailrisk_al.fno_acquisition_model import FNOALConfig
from tailrisk_al.fno_learned_uq_acquisition import query, train_probe
from tailrisk_al.fno_model import predict_fno, train_fno
from tailrisk_al.fno_predictive_uq import PredictiveUQFNO, predict_uq
from tailrisk_al.model import metric_summary, per_sample_relative_l2, per_sample_rmse, seed_everything

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "tailrisk_al/reports/fno_learned_uq_v1"
RUNS = ROOT / "tailrisk_al/runs/fno_learned_uq_v1"
FNO_PLAN_PATH = ROOT / "tailrisk_al/reports/fno_evidence_extension_v1/plan.json"
FNO_AUDIT_PATH = ROOT / "tailrisk_al/reports/fno_evidence_extension_v1/analysis_20261022_v1/audit.json"
FNO_PAIRS_PATH = ROOT / "tailrisk_al/reports/fno_evidence_extension_v1/analysis_20261022_v1/paired_full_policy.csv"
FNO_MANIFEST_PATH = ROOT / "tailrisk_al/reports/fno_evidence_extension_v1/analysis_20261022_v1/analysis_manifest.json"
PDES = ("ce", "burgers", "darcy", "cns")
SEEDS = (42, 43, 44)
BUDGETS = (512, 1024, 2048, 4096)
METHOD = "learned_uq_fno"
BASELINES = ("random", "target_mass_random", "coreset_latent", "ensemble_uncertainty",
             "lcmd_latent", "residual_tail_static_allocation")
METRICS = ("relative_l2", "relative_l2_q95", "relative_l2_cvar90", "rmse", "sample_rmse_q95")
SPLITS = ("train", "validation", "test")
UQ_TRAINING = {"epochs": 150, "learning_rate": 1e-3, "weight_decay": 1e-6,
               "gradient_clip_norm": 5.0, "uncertainty_width": 128,
               "optimizer": "AdamW", "schedule": "CosineAnnealingLR",
               "checkpoint_rule": "last_epoch"}
CODE_FILES = (
    "tailrisk_al/run_fno_learned_uq.py",
    "tailrisk_al/fno_predictive_uq.py",
    "tailrisk_al/fno_learned_uq_acquisition.py",
    "tailrisk_al/run_fno_acquisition.py",
    "tailrisk_al/run_fno_evidence_extension.py",
    "tailrisk_al/fno_model.py",
    "tailrisk_al/fno_acquisition_model.py",
    "tailrisk_al/model.py",
    "tailrisk_al/predictive_uq_model.py",
    "tailrisk_al/burgers_data.py",
    "tailrisk_al/cns_data.py",
    "tailrisk_al/run_fno_transfer.py",
)
REFERENCE_FILES = (
    "tailrisk_al/reports/fno_evidence_extension_v1/plan.json",
    "tailrisk_al/reports/fno_evidence_extension_v1/analysis_20261022_v1/audit.json",
    "tailrisk_al/reports/fno_evidence_extension_v1/analysis_20261022_v1/analysis_manifest.json",
    "tailrisk_al/reports/fno_evidence_extension_v1/analysis_20261022_v1/paired_full_policy.csv",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def write_once(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Refusing to overwrite {path}")
    else:
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv_once(path: Path, rows):
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    payload = stream.getvalue().encode("utf-8-sig")
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Refusing to overwrite {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def runtime_info():
    import torch
    return {"python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "cuda_build": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
            "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT", "")}


def build_plan(device="cuda"):
    """Build from the existing frozen FNO plan without loading PDE arrays."""
    fno_plan = read_json(FNO_PLAN_PATH)
    source_specs = {}
    for job in fno_plan["jobs"]:
        if job.get("suite") == "high_budget" and job.get("budget") == 4096:
            key = (job["pde"], int(job["seed"]))
            source_specs[key] = job
    if set(source_specs) != {(p, s) for p in PDES for s in SEEDS}:
        raise ValueError("Frozen FNO source plan does not contain the expected 12 task/seed cells")

    jobs = []
    for pde in PDES:
        for seed in SEEDS:
            spec = dict(source_specs[pde, seed])
            job_id = f"{pde}_seed{seed}"
            stage = RUNS / job_id
            probe, final = original.configs(spec, stage)
            uq_probe = probe.to_dict()
            uq_probe["audit_dir"] = ""
            uq_probe["monitor_data"] = ""
            initial = np.sort(np.random.default_rng(seed).choice(int(spec["pool_size"]), 256, replace=False)).astype(np.int64)
            jobs.append({
                "job_id": job_id, "pde": pde, "seed": seed,
                "data": spec["data"], "data_sha256": spec["data_sha256"],
                "pool_size": int(spec["pool_size"]), "field_shape": spec["field_shape"],
                "field_channels": int(spec["field_channels"]), "output_channels": int(spec["output_channels"]),
                "initial_indices": initial.tolist(), "initial_indices_sha256": array_sha256(initial),
                "uq_probe_config": canonical(uq_probe), "final_config": canonical(final.to_dict()),
            })

    files = (*CODE_FILES, *REFERENCE_FILES)
    return {
        "kind": "learned_uq_fno_adapted_common_final", "version": 1,
        "device": device, "runtime": runtime_info(), "method": METHOD,
        "paper_reference": "Winovich et al. learned predictive uncertainty; FNO architecture adaptation, not full-system reproduction",
        "scope": {"pdes": list(PDES), "seeds": list(SEEDS), "budgets": list(BUDGETS),
                  "initial_n": 256, "query_size": 256, "trajectories": 12,
                  "uq_round_fits": 180, "final_fits": 48},
        "uq_training": UQ_TRAINING,
        "final_training": {"checkpoint_rule": "minimum validation relative-L2, as in the frozen FNO baseline",
                           "seed_rule": "seed + 13*B"},
        "selection": "global top-256 candidate inputs by scalar function-level log_sigma; score ties break by ascending pool index",
        "state_rule": "fresh FNO-UQ probe initialized from scratch at every query round; no validation checkpoint selection; final FNO retrained from scratch",
        "label_accounting": {"training_query_labels": "B includes initial 256",
                             "fixed_labeled_validation": 1000, "learning_total": "B+1000",
                             "test_labels": 1000, "test_separate": True},
        "references": {name: sha256(ROOT / name) for name in REFERENCE_FILES},
        "code_sha256": {name: sha256(ROOT / name) for name in CODE_FILES},
        "jobs": jobs,
        "output": RUNS.relative_to(ROOT).as_posix(),
        "selection_rule_caveat": "one scalar uncertainty per function, broadcast over output coordinates/channels; NLL is over each flattened output vector",
    }


def check_reference(plan):
    audit = read_json(FNO_AUDIT_PATH)
    if (audit.get("status") != "passed" or audit.get("full_policy_final_cells") != 288
            or audit.get("completed") != {"allocation_control_1024": 12, "high_budget_2048": 72, "high_budget_4096": 72}):
        raise ValueError("Existing FNO six-method audit is not complete/passed")
    rows = read_csv(FNO_PAIRS_PATH)
    if len(rows) != 2400:
        raise ValueError(f"Expected 2400 paired FNO reference rows, got {len(rows)}")
    expected_baselines = {"random", "target_mass_random", "coreset_latent", "ensemble_uncertainty", "lcmd_latent"}
    expected = {(p, s, b, split, metric, base)
                for p in PDES for s in SEEDS for b in BUDGETS for split in ("validation", "test")
                for metric in METRICS for base in expected_baselines}
    seen = set()
    for row in rows:
        key = (row["pde"], int(row["seed"]), int(row["budget"]), row["split"], row["metric"], row["baseline"])
        if key in seen or key not in expected:
            raise ValueError(f"Unexpected/duplicate FNO reference row: {key}")
        seen.add(key)
        if not np.isfinite([float(row["ours"]), float(row["baseline_value"]), float(row["gain_percent"]) ]).all():
            raise ValueError(f"Nonfinite FNO reference metric: {key}")
        if not math.isclose(float(row["gain_percent"]), 100. * (1. - float(row["ours"]) / float(row["baseline_value"])), rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"FNO reference gain mismatch: {key}")
    if seen != expected:
        raise ValueError(f"Missing FNO reference cells: {len(expected - seen)}")
    return rows


def check_plan(plan, check_runtime=True):
    if plan.get("kind") != "learned_uq_fno_adapted_common_final" or plan.get("version") != 1:
        raise ValueError("Unexpected plan identity")
    if plan.get("scope") != {"pdes": list(PDES), "seeds": list(SEEDS), "budgets": list(BUDGETS),
                              "initial_n": 256, "query_size": 256, "trajectories": 12,
                              "uq_round_fits": 180, "final_fits": 48}:
        raise ValueError("Frozen FNO Learned-UQ scope changed")
    for name, expected in plan["code_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    for name, expected in plan["references"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Frozen FNO reference changed: {name}")
    for job in plan["jobs"]:
        if sha256(ROOT / job["data"]) != job["data_sha256"]:
            raise ValueError(f"Frozen dataset changed: {job['data']}")
        initial = np.asarray(job["initial_indices"], dtype=np.int64)
        if len(initial) != 256 or len(np.unique(initial)) != 256 or array_sha256(initial) != job["initial_indices_sha256"]:
            raise ValueError(f"Initial set mismatch: {job['job_id']}")
        expected_initial = np.sort(np.random.default_rng(job["seed"]).choice(job["pool_size"], 256, replace=False))
        np.testing.assert_array_equal(initial, expected_initial)
    expected_plan = build_plan(device=plan["device"])
    if canonical(plan) != canonical(expected_plan):
        raise ValueError("Plan differs from the frozen protocol generated by the pinned source code")
    reference_rows = check_reference(plan)
    current = runtime_info()
    if check_runtime and current != plan["runtime"]:
        raise ValueError(f"Runtime mismatch: current={current}, frozen={plan['runtime']}")
    if plan["device"] == "cuda" and not current["cuda_available"] and check_runtime:
        raise RuntimeError("CUDA requested but unavailable")
    return reference_rows


def model_for(job, data, seed, device):
    config = FNOALConfig(**job["uq_probe_config"])
    seed_everything(seed)
    return PredictiveUQFNO(data.train_a.shape[1], data.x, config,
                           plan_head_width(job)).to(device)


def plan_head_width(job):
    # Kept explicit in the protocol below; model width is architecture-fixed.
    return int(UQ_TRAINING["uncertainty_width"])


def load_data(job):
    return (original.load_cns_dataset if job["pde"] == "cns" else original.load_dataset)(ROOT / job["data"])


def input_normalizers(data):
    mu = data.train_a.mean(axis=0, keepdims=True).astype(np.float32)
    sigma = np.maximum(data.train_a.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    return mu, sigma


def verify_artifacts(attempt: Path, expected_hashes: dict):
    for rel, digest in expected_hashes.items():
        path = attempt / rel
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Missing or changed result artifact: {path}")


def completed_round(job, round_id, previous, plan_hash):
    folder = RUNS / job["job_id"] / f"round_{round_id:02d}"
    result_path = folder / "result.json"
    if not result_path.exists():
        if folder.exists() and any(folder.glob("attempt_*/failure.json")):
            raise RuntimeError(f"A failed round is retained; inspect before proceeding: {folder}")
        return None
    result = read_json(result_path)
    if result.get("status") != "completed" or result.get("job_id") != job["job_id"]:
        raise RuntimeError(f"Recorded non-complete round; do not silently rerun: {result_path}")
    if result.get("round") != round_id or result.get("plan_sha256") != plan_hash:
        raise ValueError(f"Round identity/plan mismatch: {result_path}")
    if result.get("starting_indices_sha256") != array_sha256(previous):
        raise ValueError(f"Nonsequential round parent: {result_path}")
    attempt = folder / result["attempt"]
    verify_artifacts(attempt, result["artifacts_sha256"])
    added = np.asarray(result["added_indices"], dtype=np.int64)
    selected = np.asarray(result["selected_indices"], dtype=np.int64)
    if len(added) != 256 or len(np.unique(added)) != 256 or np.intersect1d(previous, added).size:
        raise ValueError(f"Invalid saved query batch: {result_path}")
    np.testing.assert_array_equal(selected, np.sort(np.r_[previous, added]))
    with np.load(attempt / "acquisition.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["starting_indices"], previous)
        np.testing.assert_array_equal(saved["added_indices"], added)
        np.testing.assert_array_equal(saved["selected_indices"], selected)
        candidates = saved["candidate_indices"]
        scores = saved["candidate_log_sigma"]
    expected_candidates = np.setdiff1d(np.arange(job["pool_size"], dtype=np.int64), previous)
    np.testing.assert_array_equal(candidates, expected_candidates)
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite saved query scores: {result_path}")
    from tailrisk_al.fno_learned_uq_acquisition import top_uncertainty
    np.testing.assert_array_equal(top_uncertainty(candidates, scores, 256), added)
    return selected


def run_round(job, round_id, previous, data, mu, sigma, plan, device, plan_hash):
    old = completed_round(job, round_id, previous, plan_hash)
    if old is not None:
        print(f"Verified/skipped {job['job_id']} round {round_id}", flush=True)
        return old
    folder = RUNS / job["job_id"] / f"round_{round_id:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    attempts = sorted(folder.glob("attempt_*"))
    attempt_num = len(attempts) + 1
    attempt = folder / f"attempt_{attempt_num:04d}"
    attempt.mkdir()
    proto = {"job_id": job["job_id"], "round": round_id, "n_before": int(len(previous)),
             "starting_indices_sha256": array_sha256(previous), "plan_sha256": plan_hash,
             "uq_probe_config": job["uq_probe_config"], "uq_training": plan["uq_training"],
             "training_seed": int(job["seed"] + 10000 * round_id + 2017), "used_candidate_labels": False}
    write_once(attempt / "protocol.json", proto)
    try:
        model = model_for(job, data, proto["training_seed"], device)
        training = train_probe(model, data.train_a, data.train_u, previous, mu, sigma,
                               FNOALConfig(**job["uq_probe_config"]), proto["training_seed"], device)
        candidates = np.setdiff1d(np.arange(job["pool_size"], dtype=np.int64), previous)
        added, scores = query(model, data.train_a, candidates, mu, sigma,
                             int(job["uq_probe_config"]["batch_size"]), 256, device)
        selected = np.sort(np.r_[previous, added]).astype(np.int64)
        np.savez_compressed(attempt / "acquisition.npz", starting_indices=previous,
            candidate_indices=candidates, candidate_log_sigma=scores, added_indices=added,
            selected_indices=selected)
        import torch
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "job_id": job["job_id"], "round": round_id, "selected_indices": previous,
                    "config": job["uq_probe_config"], "head_width": plan["uq_training"]["uncertainty_width"]},
                   attempt / "model.pt")
        write_once(attempt / "training.json", training)
        hashes = {p.name: sha256(p) for p in attempt.iterdir() if p.is_file()}
        result = {"status": "completed", "job_id": job["job_id"], "round": round_id,
            "n_before": int(len(previous)), "n_after": int(len(selected)), "attempt": attempt.name,
            "plan_sha256": plan_hash, "starting_indices_sha256": array_sha256(previous),
            "added_indices": added.tolist(), "selected_indices": selected.tolist(),
            "score": "function_log_sigma", "score_min": float(scores.min()),
            "score_max": float(scores.max()), "score_sd": float(scores.std()),
            "candidate_labels_used": False, "artifacts_sha256": hashes}
        write_once(folder / "result.json", result)
        return selected
    except BaseException as exc:
        if isinstance(exc, Exception):
            write_once(attempt / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc()})
            write_once(folder / "result.json", {"status": "failed", "job_id": job["job_id"],
                "round": round_id, "attempt": attempt.name, "error": repr(exc), "plan_sha256": plan_hash})
        else:
            write_once(attempt / "interrupted.json", {"traceback": traceback.format_exc()})
        raise


def final_folder(job, budget):
    return RUNS / job["job_id"] / f"final_b{budget}"


def final_result(job, budget, plan_hash):
    folder = final_folder(job, budget)
    path = folder / "result.json"
    if not path.exists():
        if folder.exists() and any(folder.glob("attempt_*/failure.json")):
            raise RuntimeError(f"A failed final fit is retained: {folder}")
        return None
    result = read_json(path)
    if result.get("status") != "completed" or result.get("plan_sha256") != plan_hash:
        raise RuntimeError(f"Recorded final result is failed or from a different plan: {path}")
    attempt = folder / result["attempt"]
    verify_artifacts(attempt, result["artifacts_sha256"])
    return result


def run_final(job, budget, selected, data, mu, sigma, plan, device, plan_hash):
    existing = final_result(job, budget, plan_hash)
    if existing is not None:
        np.testing.assert_array_equal(existing["selected_indices"], selected)
        print(f"Verified/skipped {job['job_id']} final B{budget}", flush=True)
        return existing
    folder = final_folder(job, budget)
    folder.mkdir(parents=True, exist_ok=True)
    attempt = folder / f"attempt_{len(list(folder.glob('attempt_*'))) + 1:04d}"
    attempt.mkdir()
    write_once(attempt / "protocol.json", {"job_id": job["job_id"], "budget": budget,
        "selected_indices_sha256": array_sha256(selected), "plan_sha256": plan_hash,
        "final_config": job["final_config"], "final_seed": int(job["seed"] + 13 * budget)})
    try:
        import torch
        final_config = FNOALConfig(**job["final_config"])
        model, training = train_fno(data.train_a, data.train_u, data.x,
            int(np.prod(job["field_shape"])) * int(job["field_channels"]),
            tuple(job["field_shape"]), selected, mu, sigma, final_config,
            int(job["seed"] + 13 * budget), device, data.val_a, data.val_u,
            int(job["field_channels"]))
        results, per_sample = {}, {}
        for split, a, u in (("train", data.train_a[selected], data.train_u[selected]),
                            ("validation", data.val_a, data.val_u), ("test", data.test_a, data.test_u)):
            pred = predict_fno(model, a, data.x,
                int(np.prod(job["field_shape"])) * int(job["field_channels"]),
                tuple(job["field_shape"]), mu, sigma, int(final_config.batch_size), device,
                int(job["field_channels"]))
            if not np.isfinite(pred).all():
                raise FloatingPointError(f"Nonfinite final {split} FNO prediction")
            results[split] = metric_summary(pred, u)
            per_sample[f"{split}_relative_l2"] = per_sample_relative_l2(pred, u)
            per_sample[f"{split}_rmse"] = per_sample_rmse(pred, u)
            if int(job["output_channels"]) > 1:
                width = int(np.prod(job["field_shape"]))
                results[f"{split}_per_channel"] = {
                    str(channel): metric_summary(pred[:, channel * width:(channel + 1) * width],
                                                 u[:, channel * width:(channel + 1) * width])
                    for channel in range(int(job["output_channels"]))}
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "config": job["final_config"], "input_mean": mu, "input_std": sigma,
                    "selected_indices": selected}, attempt / "model.pt")
        np.savez_compressed(attempt / "per_sample_errors.npz", **per_sample)
        write_once(attempt / "training.json", training)
        payload = {"status": "completed", "method": METHOD, "pde": job["pde"],
            "seed": int(job["seed"]), "budget": int(budget), "selected_indices": selected.tolist(),
            "final_seed": int(job["seed"] + 13 * budget), "training": training,
            "metrics": results, "used_candidate_labels": False, "final_test_evaluation": True,
            "attempt": attempt.name, "plan_sha256": plan_hash}
        payload["artifacts_sha256"] = {p.name: sha256(p) for p in attempt.iterdir() if p.is_file()}
        write_once(folder / "result.json", payload)
        return payload
    except BaseException as exc:
        if isinstance(exc, Exception):
            write_once(attempt / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc()})
            write_once(folder / "result.json", {"status": "failed", "pde": job["pde"],
                "seed": job["seed"], "budget": budget, "attempt": attempt.name,
                "error": repr(exc), "plan_sha256": plan_hash})
        else:
            write_once(attempt / "interrupted.json", {"traceback": traceback.format_exc()})
        raise


def gather_references(rows):
    refs = {}
    for row in rows:
        key = (row["pde"], int(row["seed"]), int(row["budget"]), row["split"], row["metric"])
        baseline = row["baseline"]
        refs[key + (baseline,)] = float(row["baseline_value"])
        ours_key = key + ("residual_tail_static_allocation",)
        ours = float(row["ours"])
        if ours_key in refs and not math.isclose(refs[ours_key], ours, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Inconsistent Error-Guided FNO reference for {key}")
        refs[ours_key] = ours
    return refs


def summarize_outputs(plan, refs):
    summaries, pairs = [], []
    for job in plan["jobs"]:
        for budget in BUDGETS:
            final = final_result(job, budget, plan_hash(plan))
            if final is None:
                raise FileNotFoundError(f"Missing final model: {job['job_id']} B{budget}")
            for split in SPLITS:
                for metric in METRICS:
                    value = float(final["metrics"][split][metric])
                    summaries.append({"pde": job["pde"], "seed": job["seed"], "budget": budget,
                                      "split": split, "metric": metric, "value": value})
                    if split == "train":
                        continue
                    for baseline in BASELINES:
                        base = refs[(job["pde"], job["seed"], budget, split, metric, baseline)]
                        pairs.append({"pde": job["pde"], "seed": job["seed"], "budget": budget,
                            "split": split, "metric": metric, "method": METHOD, "baseline": baseline,
                            "uq_error": value, "baseline_error": base,
                            "gain_percent": 100. * (1. - value / base), "strict_win": int(value < base)})
    write_csv_once(RUNS / "summary.csv", summaries)
    write_csv_once(RUNS / "paired_comparisons.csv", pairs)
    grouped = {}
    for row in pairs:
        key = (row["pde"], row["budget"], row["split"], row["metric"], row["baseline"])
        grouped.setdefault(key, []).append(row)
    paired_summary = []
    for key, group in sorted(grouped.items()):
        gains = [float(row["gain_percent"]) for row in group]
        paired_summary.append({"pde": key[0], "budget": key[1], "split": key[2], "metric": key[3],
            "baseline": key[4], "pairs": len(group), "gain_percent_mean": mean(gains),
            "gain_percent_sd": stdev(gains), "wins": sum(int(row["strict_win"]) for row in group)})
    write_csv_once(RUNS / "paired_summary.csv", paired_summary)
    return summaries, pairs


def plan_hash(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def run(plan, resume=False):
    reference_rows = check_plan(plan)
    import torch
    if plan["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no training started")
    if RUNS.exists():
        if not resume:
            raise FileExistsError(f"Output exists; use --run --resume to verify completed units: {RUNS}")
        if read_json(RUNS / "protocol.json") != plan:
            raise ValueError("Existing output protocol differs from frozen plan")
    else:
        if resume:
            raise FileNotFoundError("--resume requested but no output root exists")
        RUNS.mkdir(parents=True)
        write_once(RUNS / "protocol.json", plan)
    phash = plan_hash(plan)
    device = torch.device(plan["device"])
    for job in plan["jobs"]:
        data = load_data(job)
        mu, sigma = input_normalizers(data)
        selected = np.asarray(job["initial_indices"], dtype=np.int64)
        for round_id in range(1, 16):
            selected = run_round(job, round_id, selected, data, mu, sigma, plan, device, phash)
        for budget in BUDGETS:
            round_id = (budget - 256) // 256
            selected = np.asarray(read_json(RUNS / job["job_id"] / f"round_{round_id:02d}" / "result.json")["selected_indices"], dtype=np.int64)
            run_final(job, budget, selected, data, mu, sigma, plan, device, phash)
    refs = gather_references(reference_rows)
    summaries, pairs = summarize_outputs(plan, refs)
    audit = {"status": "passed", "trajectories": 12, "completed_round_fits": 180,
        "completed_query_rounds": 180, "completed_final_cells": 48,
        "expected_paired_comparisons": 2880, "paired_comparisons": len(pairs),
        "summary_rows": len(summaries), "failed_jobs": [],
        "learning_labels_by_budget": {str(b): b + 1000 for b in BUDGETS}, "test_labels_separate": 1000,
        "training_started": True, "test_arrays_used_for_query": False,
        "plan_sha256": phash}
    write_once(RUNS / "baseline_audit.json", audit)
    print(f"Completed FNO Learned-UQ: {RUNS}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=REPORT / "plan.json")
    parser.add_argument("--save_plan", action="store_true", help="write the frozen plan; never starts training")
    parser.add_argument("--run", action="store_true", help="start the full frozen 4-PDE, 3-seed, 4-budget run")
    parser.add_argument("--resume", action="store_true", help="verify and skip completed units after interruption")
    args = parser.parse_args()
    if args.save_plan:
        plan = build_plan()
        REPORT.mkdir(parents=True, exist_ok=True)
        write_once(args.plan, plan)
        print(f"Saved frozen plan: {args.plan}")
        return
    if not args.plan.is_file():
        raise FileNotFoundError(f"Frozen plan missing: {args.plan}; prepare it with --save_plan")
    plan = read_json(args.plan)
    reference_rows = check_plan(plan)
    print(json.dumps({"status": "preflight_passed", "training_started": False,
        "trajectories": len(plan["jobs"]), "uq_round_fits": plan["scope"]["uq_round_fits"],
        "final_fits": plan["scope"]["final_fits"], "existing_reference_rows": len(reference_rows),
        "runtime": plan["runtime"], "output": str(RUNS)}, indent=2))
    if args.run:
        run(plan, resume=args.resume)
    elif args.resume:
        raise ValueError("--resume must be combined with --run")
    else:
        print("Read-only preflight only. Add --run for the complete frozen experiment.")


if __name__ == "__main__":
    main()
