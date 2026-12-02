"""Extend the frozen learned-UQ trajectories from B=1024 through B=4096."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from tailrisk_al import run_learned_uq_baseline as base


ROOT = base.ROOT
REPORT = ROOT / "tailrisk_al/reports/learned_uq_high_budget_v1"
OUTPUT = ROOT / "tailrisk_al/runs/learned_uq_high_budget_v1"
BASE_PLAN_PATH = base.REPORT / "plan.json"
INVENTORY = ROOT / "tailrisk_al/reports/model_learnability_20261019_v1/history_inventory.csv"
EXTENSION_BUDGETS = (2048, 4096)
START_BUDGET = 1024


def read_inventory():
    with INVENTORY.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def add_pin(pins, path):
    relative = base.relative(path)
    digest = base.sha256(path)
    previous = pins.get(relative)
    if previous is not None and previous != digest:
        raise ValueError(f"Conflicting frozen source hash: {relative}")
    pins[relative] = digest


def add_unit_pins(pins, folder, result):
    attempt = folder / result["attempt"]
    add_pin(pins, folder / "result.json")
    for filename in result["artifacts_sha256"]:
        add_pin(pins, attempt / filename)


def build_plan(device):
    base_plan = base.build_plan(device)
    if base.read_json(BASE_PLAN_PATH) != base_plan:
        raise ValueError("Frozen 512/1024 learned-UQ plan changed")
    base.check_sources(base_plan)
    if base.read_json(base.OUTPUT / "protocol.json") != base_plan:
        raise ValueError("Completed 512/1024 run does not match its frozen plan")
    audit = base.read_json(base.OUTPUT / "baseline_audit.json")
    if audit["failed_jobs"] or audit["completed_final_cells"] != 24:
        raise ValueError("Need all existing learned-UQ 512/1024 cells complete before extension")

    pins = dict(base_plan["source_sha256"])
    add_pin(pins, Path(__file__))
    jobs = []
    arrays = {}
    for original_job in base_plan["jobs"]:
        job = dict(original_job)
        pde, seed = job["pde"], int(job["seed"])
        uq_folder = base.OUTPUT / job["job_id"] / "uq_n768"
        uq_result = base.read_json(uq_folder / "result.json")
        query_folder = base.OUTPUT / job["job_id"] / "query_03"
        query_result = base.read_json(query_folder / "result.json")
        query_ids = np.asarray(query_result["payload"]["selected_indices"], dtype=np.int64)
        if len(query_ids) != START_BUDGET or len(np.unique(query_ids)) != START_BUDGET:
            raise ValueError(f"Invalid B=1024 learned-UQ parent set: {job['job_id']}")
        q3_trace = np.load(query_folder / query_result["attempt"] / "acquisition.npz")
        ids768 = np.asarray(q3_trace["labeled_indices"], dtype=np.int64)
        q3_trace.close()
        if len(ids768) != 768:
            raise ValueError(f"B=1024 query has an unexpected parent size: {job['job_id']}")
        uq_ids = np.asarray(ids768, dtype=np.int64)
        base.validate_unit(uq_folder, uq_result, base.unit_key(job, "uq", uq_ids))
        if job["dataset"] not in arrays:
            arrays[job["dataset"]] = base.read_arrays(ROOT / job["dataset"])
        data = arrays[job["dataset"]]
        base.validate_semantics(job, base_plan, data, uq_folder, uq_result)
        base.validate_unit(query_folder, query_result, base.unit_key(job, "query", uq_ids, 3))
        base.validate_semantics(job, base_plan, data, query_folder, query_result)
        if query_result["payload"]["uq_state_sha256"] != uq_result["payload"]["training"]["end_state_sha256"]:
            raise ValueError(f"Query 03 did not use its saved UQ parent: {job['job_id']}")
        final1024_folder = base.OUTPUT / job["job_id"] / "final_b1024"
        final1024 = base.read_json(final1024_folder / "result.json")
        base.validate_unit(final1024_folder, final1024, base.unit_key(job, "final", query_ids))
        base.validate_semantics(job, base_plan, data, final1024_folder, final1024)
        np.testing.assert_array_equal(final1024["payload"]["selected_indices"], query_ids)
        add_unit_pins(pins, uq_folder, uq_result)
        add_unit_pins(pins, query_folder, query_result)
        add_unit_pins(pins, final1024_folder, final1024)
        job["continuation_indices"] = query_ids.tolist()
        job["continuation_parent_uq_ids"] = uq_ids.tolist()
        job["continuation_parent_uq_result"] = base.relative(uq_folder / "result.json")
        job["continuation_parent_query_result"] = base.relative(query_folder / "result.json")
        jobs.append(job)

    rows = [row for row in read_inventory()
            if row["architecture"] == "DeepONet" and int(row["budget"]) in EXTENSION_BUDGETS]
    expected = {(pde, seed, method, budget)
                for pde in base.PDES for seed in base.SEEDS
                for method in base.BASELINES for budget in EXTENSION_BUDGETS}
    indexed = {}
    for row in rows:
        key = (row["pde"], int(row["seed"]), row["method"], int(row["budget"]))
        if key in indexed:
            raise ValueError(f"Duplicate high-budget reference: {key}")
        indexed[key] = row
    if set(indexed) != expected or len(rows) != 144:
        raise ValueError("Expected all 144 existing DeepONet high-budget reference cells")

    references = []
    for job in jobs:
        for method in base.BASELINES:
            for budget in EXTENSION_BUDGETS:
                row = indexed[job["pde"], int(job["seed"]), method, budget]
                result_path = ROOT / row["result_path"]
                result = base.read_json(result_path)
                protocol_path = result_path.parents[2] / "protocol.json"
                protocol = base.read_json(protocol_path)
                identity = (result["method"], int(result["seed"]), int(result["budget"]))
                if identity != (method, int(job["seed"]), budget) or not all(
                    key in result for key in ("selected_indices", "validation", "test", "training")
                ):
                    raise ValueError(f"High-budget reference identity/status mismatch: {row['result_path']}")
                if row["dataset"] != job["dataset"] or protocol["data"] != job["dataset"]:
                    raise ValueError(f"High-budget data mismatch: {row['result_path']}")
                if protocol["initial_indices"] != job["initial_indices"]:
                    raise ValueError(f"High-budget initial set mismatch: {row['result_path']}")
                if protocol["final_config"] != job["final_config"] or result["training"]["config"] != job["final_config"]:
                    raise ValueError(f"High-budget final training config mismatch: {row['result_path']}")
                selected = np.asarray(result["selected_indices"], dtype=np.int64)
                if len(selected) != budget or len(np.unique(selected)) != budget:
                    raise ValueError(f"Invalid high-budget selected set: {row['result_path']}")
                if not set(job["initial_indices"]).issubset(selected):
                    raise ValueError(f"High-budget reference omits initial set: {row['result_path']}")
                for pin in (result_path, protocol_path, result_path.with_name("model.pt")):
                    add_pin(pins, pin)
                references.append(dict(pde=job["pde"], seed=int(job["seed"]), method=method,
                    budget=budget, path=base.relative(result_path), validation=result["validation"],
                    test=result["test"], selected_indices=selected.tolist()))

    uq_config = base_plan["uq_config"]
    additional_uq_updates = sum(math.ceil(n / uq_config["batch_size"]) * uq_config["epochs"]
                                for n in range(START_BUDGET, 4096, 256)) * len(jobs)
    additional_final_updates = sum(math.ceil(b / job["final_config"]["batch_size"]) *
                                   job["final_config"]["epochs"] * len(jobs)
                                   for job in jobs[:1] for b in EXTENSION_BUDGETS)
    plan = dict(kind="learned_uq_high_budget_extension", version=1, device=device,
        runtime=base_plan["runtime"], source_sha256=pins, base_plan_sha256=base.sha256(BASE_PLAN_PATH),
        base_run_protocol_sha256=base.sha256(base.OUTPUT / "protocol.json"),
        base_baseline_audit_sha256=base.sha256(base.OUTPUT / "baseline_audit.json"),
        architecture="deeponet", method=base.NAME, uq_config=uq_config,
        jobs=jobs, references=references, budgets=list(EXTENSION_BUDGETS),
        initial_budget=START_BUDGET, query_size=256, rounds_to_4096=15,
        semantics=dict(start="continue each saved Learned-UQ B1024 selected set; warm-start from its N768 UQ checkpoint",
            rounds="train at N1024,1280,...,3840; query256 each round; final evaluate at2048 and4096",
            uq="same frozen joint Gaussian NLL,1500epochs,optimizer reset,network last-state warm-start",
            final="same frozen mean-only relative-MSE final trainer from scratch and validation checkpoint rule",
            comparison="same task,seed,budget against six existing DeepONet methods; not an independent new seed"),
        cost=dict(trajectories=len(jobs), additional_uq_stages_per_trajectory=12,
            additional_uq_stages=12*len(jobs), additional_query_rounds=12*len(jobs),
            additional_final_cells=len(jobs)*len(EXTENSION_BUDGETS),
            additional_uq_gradient_updates=additional_uq_updates,
            additional_final_gradient_updates=additional_final_updates,
            new_unique_labels=0, new_pde_solves=0,
            learning_labels_by_budget={str(b): b+1000 for b in EXTENSION_BUDGETS}, test_labels=1000))
    return plan


def run(plan, resume):
    import torch
    torch.set_num_threads(1)
    if OUTPUT.exists() and not resume:
        raise ValueError("Output exists; use --resume to verify/skip completed units")
    if resume and (not (OUTPUT / "protocol.json").exists() or
                   base.read_json(OUTPUT / "protocol.json") != plan):
        raise ValueError("Resume requires the identical frozen high-budget plan")
    if base.runtime() != plan["runtime"]:
        raise ValueError("Runtime differs from the prepared plan")
    if plan["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no CPU fallback")
    base.check_sources(plan)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    base.write_once(OUTPUT / "protocol.json", plan)
    cache, failed = {}, []
    device = torch.device(plan["device"])
    for job in plan["jobs"]:
        if job["dataset"] not in cache:
            cache[job["dataset"]] = base.read_arrays(ROOT / job["dataset"])
        data = cache[job["dataset"]]
        ids = np.asarray(job["continuation_indices"], dtype=np.int64)
        parent_folder = ROOT / job["continuation_parent_uq_result"]
        parent_folder = parent_folder.parent
        parent_result = base.read_json(parent_folder / "result.json")
        parent_ids = np.asarray(job["continuation_parent_uq_ids"], dtype=np.int64)
        parent = (parent_folder, parent_result, parent_ids)
        if len(ids) != START_BUDGET or len(parent_ids) != START_BUDGET - 256:
            raise ValueError(f"Invalid saved continuation seam: {job['job_id']}")
        for number in range(4, 16):
            n = len(ids)
            uq_folder = OUTPUT / job["job_id"] / f"uq_n{n}"
            uq = base.unit(uq_folder, base.unit_key(job, "uq", ids),
                lambda attempt: base.execute_uq(job, plan, data, ids, parent, device, attempt))
            base.validate_semantics(job, plan, data, uq_folder, uq)
            if uq["status"] != "completed":
                failed.append(job["job_id"])
                break
            qfolder = OUTPUT / job["job_id"] / f"query_{number:02d}"
            qkey = base.unit_key(job, "query", ids, number)
            query = base.unit(qfolder, qkey,
                lambda attempt: base.execute_query(job, plan, data, ids, uq_folder, uq, number, device, attempt))
            base.validate_semantics(job, plan, data, qfolder, query)
            if query["status"] != "completed":
                failed.append(job["job_id"])
                break
            if query["payload"]["uq_state_sha256"] != uq["payload"]["training"]["end_state_sha256"]:
                raise ValueError("Query does not use its current UQ checkpoint")
            parent = (uq_folder, uq, ids.copy())
            ids = np.asarray(query["payload"]["selected_indices"], dtype=np.int64)
            if len(ids) in EXTENSION_BUDGETS:
                final_folder = OUTPUT / job["job_id"] / f"final_b{len(ids)}"
                final = base.unit(final_folder, base.unit_key(job, "final", ids),
                    lambda attempt: base.execute_final(job, plan, data, ids, device, attempt))
                base.validate_semantics(job, plan, data, final_folder, final)
                if final["status"] != "completed":
                    failed.append(job["job_id"])
        if job["job_id"] not in failed and len(ids) != 4096:
            raise ValueError(f"Trajectory did not reach B4096: {job['job_id']}")
    base.check_sources(plan)
    original_budgets = base.BUDGETS
    try:
        base.BUDGETS = EXTENSION_BUDGETS
        base.summarize(plan, OUTPUT)
        unions = base.label_unions(plan, OUTPUT)
    finally:
        base.BUDGETS = original_budgets
    completed = sum(base.read_json(path)["status"] == "completed"
                    for path in OUTPUT.glob("*/final_b*/result.json"))
    base.write_once(OUTPUT / "baseline_audit.json", dict(expected_trajectories=len(plan["jobs"]),
        failed_jobs=sorted(set(failed)), expected_final_cells=len(plan["jobs"]) * len(EXTENSION_BUDGETS),
        completed_final_cells=completed, label_unions_by_physical_dataset=unions,
        original_sources_unchanged=True, continuation_from_budget=START_BUDGET,
        interpretation=plan["semantics"]["comparison"]))
    print(f"Finished high-budget extension; failed jobs={len(set(failed))}; outputs={OUTPUT}", flush=True)
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--prepare", action="store_true", help="Freeze the isolated extension plan; no training")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan", type=Path, default=REPORT / "plan.json")
    args = parser.parse_args()
    if args.run and args.prepare:
        parser.error("Use --prepare or --run, not both")
    plan = build_plan(args.device)
    args.plan.resolve().relative_to((ROOT / "tailrisk_al").resolve())
    if args.prepare:
        if args.plan.exists():
            if base.read_json(args.plan) != plan:
                raise ValueError("Existing extension plan differs; do not overwrite it")
        else:
            args.plan.parent.mkdir(parents=True, exist_ok=True)
            base.write_once(args.plan, plan)
        print(json.dumps(dict(preflight="passed", plan=base.relative(args.plan),
            source_files=len(plan["source_sha256"]), cost=plan["cost"], formal_training_started=False), indent=2))
        return
    if args.plan.exists() and base.read_json(args.plan) != plan:
        raise ValueError("Code/data/runtime/parent results changed; do not regenerate the frozen plan")
    if args.run:
        if not args.plan.exists():
            raise ValueError("Prepare the isolated plan first with --prepare")
        run(plan, args.resume)
    else:
        print(json.dumps(dict(preflight="passed", source_files=len(plan["source_sha256"]),
            cost=plan["cost"], formal_training_started=False), indent=2))


if __name__ == "__main__":
    main()
