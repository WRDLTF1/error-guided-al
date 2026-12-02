"""Paired Darcy B1024 final-fit control; default preflight, explicit --run.

Six existing selectors, three existing method seeds, two schedules. No
acquisition, new data, test-array access, or changes to original experiments.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

from tailrisk_al.run_small_fit_diagnostic import (
    ROOT, INVENTORY, check_sources, read_arrays, read_json, sha256,
    validate_completed, write_once,
)

METHODS = ("random", "target_mass_random", "coreset_latent",
           "ensemble_uncertainty", "lcmd_latent", "residual_tail_static_allocation")
SEEDS = (42, 43, 44)
CONTROLS = ("cosine", "constant_lr")
BUDGET = 1024
DEFAULT_OUTPUT = ROOT / "tailrisk_al/runs/darcy_fixed_selection_control_v1"
PROTECTED = ROOT / "tailrisk_al/reports/al_budget_review_20261019/protected_files.json"
PACKAGE_CELLS = ROOT / "tailrisk_al/reports/overleaf_risc_al_v2/data/deeponet_cells.csv"


def array_digest(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def evaluation_epochs(config: dict) -> list[int]:
    return [e for e in range(1, config["epochs"] + 1)
            if e == 1 or e == config["epochs"] or e % config["eval_every"] == 0]


def build_plan(device: str) -> dict:
    """Audit original metadata/weights on CPU; never fit or read test arrays."""
    import torch
    torch.set_num_threads(1)
    with INVENTORY.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["architecture"] == "DeepONet"
                and r["pde"] == "darcy" and r["budget"] == str(BUDGET)]
    expected = {(m, s) for m in METHODS for s in SEEDS}
    if len(rows) != len(expected) or {(r["method"], int(r["seed"])) for r in rows} != expected:
        raise ValueError("Expected exactly six methods x three Darcy B1024 cells")
    with PACKAGE_CELLS.open(encoding="utf-8-sig", newline="") as f:
        cells = {(r["method"], int(r["seed"])): r for r in csv.DictReader(f)
                 if r["pde"] == "darcy" and int(r["budget"]) == BUDGET}
    if set(cells) != expected:
        raise ValueError("Active paper cells differ from inventory")
    protected = read_json(PROTECTED)
    for name, digest in protected.items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Original protected file changed: {name}")
    sources = {ROOT / name for name in protected}
    sources.update((Path(__file__).resolve(), INVENTORY, PROTECTED,
                    ROOT / "tailrisk_al/run_small_fit_diagnostic.py",
                    ROOT / "tailrisk_al/run_burgers.py",
                    ROOT / "tailrisk_al/reports/darcy_fixed_selection_control_v1/README_CN.md",
                    ROOT / "tailrisk_al/tests/test_darcy_fixed_selection_control.py"))
    data_path = ROOT / "tailrisk_al/data/darcy_medium_seed42.npz"
    data = read_arrays(data_path)
    mu = data["train_a"].mean(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(data["train_a"].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    config = dict(epochs=400, batch_size=64, learning_rate=1e-3,
                  weight_decay=1e-6, width=128, depth=3, latent_dim=64,
                  eval_every=20, log_every=20)
    jobs, initial_by_seed = [], {}
    for method in METHODS:
        for seed in SEEDS:
            row = next(r for r in rows if r["method"] == method and int(r["seed"]) == seed)
            path = ROOT / row["result_path"]
            protocol_path = path.parents[2] / "protocol.json"
            result, protocol = read_json(path), read_json(protocol_path)
            if result["training"]["config"] != config or protocol["final_config"] != config:
                raise ValueError(f"Original training configuration differs: {path}")
            if (result["method"], result["seed"], result["budget"]) != (method, seed, BUDGET):
                raise ValueError("Source cell identity mismatch")
            if (ROOT / protocol["data"]).resolve() != data_path.resolve() or protocol["seed"] != seed:
                raise ValueError("Source dataset or method seed mismatch")
            ids = np.asarray(result["selected_indices"], dtype=np.int64)
            if (ids.shape != (BUDGET,) or len(np.unique(ids)) != BUDGET
                    or ids.min() < 0 or ids.max() >= len(data["train_a"])):
                raise ValueError("Invalid original selected indices")
            initial = sorted(protocol["initial_indices"])
            if len(initial) != len(set(initial)) or len(initial) != 256 or not set(initial).issubset(ids):
                raise ValueError("Selected set does not include the initial 256 labels")
            if initial_by_seed.setdefault(seed, initial) != initial:
                raise ValueError("Methods do not share the original initial set within seed")
            counts = np.bincount(data["train_regime"][ids], minlength=5).tolist()
            if counts != result["selected_regime_counts"]:
                raise ValueError("Source-conditional selected counts mismatch")
            for key in ("relative_l2", "relative_l2_cvar90"):
                if not math.isclose(result["test"][key], float(cells[method, seed][key]), abs_tol=1e-12):
                    raise ValueError("Original saved result differs from active manuscript CSV")
            history = result["training"]["history"]
            if [h["epoch"] for h in history] != list(range(1, 401)):
                raise ValueError("Incomplete original training history")
            vals = [h for h in history if "val_relative_l2" in h]
            if [h["epoch"] for h in vals] != evaluation_epochs(config):
                raise ValueError("Original validation cadence mismatch")
            best = min(vals, key=lambda h: h["val_relative_l2"])
            if (best["epoch"] != result["training"]["best_epoch"] or
                    not math.isclose(best["val_relative_l2"], result["validation"]["relative_l2"], abs_tol=1e-7)):
                raise ValueError("Original best validation checkpoint rule mismatch")
            ck = torch.load(path.with_name("model.pt"), map_location="cpu", weights_only=False)
            if ck["config"] != config or ck["trunk_dim"] != 2:
                raise ValueError("Source checkpoint configuration mismatch")
            for name, value in (("selected_indices", ids), ("input_mean", mu), ("input_std", std)):
                np.testing.assert_array_equal(ck[name], value)
            if not all(torch.isfinite(v).all() for v in ck["model"].values()):
                raise ValueError("Nonfinite source weights")
            from tailrisk_al.model import DeepONet1D
            net = DeepONet1D(1024, 128, 3, 64, 2)
            net.load_state_dict(ck["model"], strict=True)
            if sum(p.numel() for p in net.parameters()) != 214145:
                raise ValueError("Source model shape mismatch")
            sources.update((path, protocol_path, path.with_name("model.pt")))
            for control in CONTROLS:
                jobs.append(dict(job_id=f"{method}_seed{seed}_{control}", pair_id=f"{method}_seed{seed}",
                    pde="darcy", method=method, seed=seed, n=BUDGET, control=control,
                    initialization_seed=seed + 13 * BUDGET,
                    selected_indices=ids.tolist(), selected_indices_sha256=array_digest(ids.astype("<i8")),
                    source_counts=counts, original_result=path.relative_to(ROOT).as_posix(),
                    original_best_validation=result["validation"], original_best_epoch=best["epoch"]))
    sources.add(data_path)
    snapshots = len(evaluation_epochs(config))
    return dict(kind="darcy_fixed_selection_final_training_control", version=1,
        device_requested=device, dataset=data_path.relative_to(ROOT).as_posix(),
        config=config, jobs=jobs, controls=list(CONTROLS), gradient_clip_norm=5.0,
        input_mean_sha256=array_digest(mu), input_std_sha256=array_digest(std),
        checkpoint_rules=["lowest validation mean relative L2, same epochs as original",
                          "lowest actual training relative MSE at these epochs (diagnostic only)", "last epoch"],
        validation_epochs=evaluation_epochs(config),
        cost=dict(fits=len(jobs), selected_sets=18, gradient_updates=len(jobs)*400*16,
                  training_example_presentations=len(jobs)*400*BUDGET,
                  snapshots_per_fit=snapshots, validation_forward_examples=len(jobs)*snapshots*1000,
                  training_diagnostic_forward_examples=len(jobs)*snapshots*BUDGET,
                  additional_labels=0, new_pde_solves=0, acquisition_rounds=0),
        label_accounting=dict(training_query_labels=BUDGET, extra_labeled_validation=1000,
                              learning_labels=2024, existing_test_labels=1000, test_arrays_used=False),
        qualifications=["Both controls fit from scratch; identical initial state and minibatch permutations within each pair.",
            "Only the learning-rate curve differs: AdamW 1e-3 cosine per epoch versus constant 1e-3; same 400 epochs.",
            "Old cosine records are contextual references; the new paired cosine is the primary control, avoiding runtime confounding.",
            "Each selector retains its own original 1024 inputs, including initial256. No probes or acquisition repeated.",
            "One fixed seed42 dataset, seeds42/43/44 vary selection/training; not independent data realizations.",
            "Validation-only diagnostic, not confirmation on a fresh held-out test or complete AL under the changed training protocol.",
            "Report all methods, both schedules, all seeds, adverse metrics and failures; do not replace paper results automatically.",
            "Selected-train distribution differs across policies; train/validation gaps alone do not diagnose generalization."],
        source_sha256={p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(sources)})


def make_optimizer(model, config, control):
    import torch
    if control not in CONTROLS:
        raise ValueError(f"Unknown control: {control}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
                 if control == "cosine" else None)
    return optimizer, scheduler


def state_digest(model) -> str:
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_fit(job: dict, data: dict, plan: dict, device, folder: Path) -> dict:
    import torch
    from tailrisk_al.model import DeepONet1D, seed_everything, predict, metric_summary, relative_training_loss
    cfg = plan["config"]
    seed_everything(job["initialization_seed"])
    model = DeepONet1D(data["train_a"].shape[1], cfg["width"], cfg["depth"], cfg["latent_dim"], 2).to(device)
    initial_digest = state_digest(model)
    mu = data["train_a"].mean(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(data["train_a"].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    if array_digest(mu) != plan["input_mean_sha256"] or array_digest(std) != plan["input_std_sha256"]:
        raise ValueError("Normalization differs from plan")
    ids = np.asarray(job["selected_indices"], dtype=np.int64)
    if array_digest(ids.astype("<i8")) != job["selected_indices_sha256"]:
        raise ValueError("Selected input order differs from frozen plan")
    optimizer, scheduler = make_optimizer(model, cfg, job["control"])
    rng = np.random.default_rng(job["initialization_seed"])
    x_tensor = torch.from_numpy(data["x"]).to(device)
    order_digest = hashlib.sha256()
    best, states, history = {}, {}, []
    started = time.perf_counter()
    with (folder / "history.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            shuffled = rng.permutation(ids)
            order_digest.update(shuffled.astype("<i8").tobytes())
            lr_used = float(optimizer.param_groups[0]["lr"])
            losses = []
            for start in range(0, len(ids), cfg["batch_size"]):
                batch_ids = shuffled[start:start + cfg["batch_size"]]
                branch = torch.from_numpy(((data["train_a"][batch_ids] - mu) / std).astype(np.float32)).to(device)
                target = torch.from_numpy(data["train_u"][batch_ids].astype(np.float32)).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = relative_training_loss(model(branch, x_tensor), target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=plan["gradient_clip_norm"])
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"Nonfinite gradient at epoch {epoch}")
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            if scheduler is not None:
                scheduler.step()
            row = dict(epoch=epoch, online_train_loss=float(np.mean(losses)), learning_rate_used=lr_used,
                       next_learning_rate=float(optimizer.param_groups[0]["lr"]))
            if epoch in plan["validation_epochs"]:
                train_pred = predict(model, data["train_a"][ids], data["x"], mu, std, cfg["batch_size"], device)
                val_pred = predict(model, data["val_a"], data["x"], mu, std, cfg["batch_size"], device)
                if not np.isfinite(train_pred).all() or not np.isfinite(val_pred).all():
                    raise FloatingPointError(f"Nonfinite prediction at epoch {epoch}")
                row.update(train=metric_summary(train_pred, data["train_u"][ids]),
                           validation=metric_summary(val_pred, data["val_u"]),
                           actual_train_relative_mse=float(relative_training_loss(
                               torch.from_numpy(train_pred), torch.from_numpy(data["train_u"][ids]))))
                for name, value in (("best_train", row["actual_train_relative_mse"]),
                                    ("best_validation", row["validation"]["relative_l2"])):
                    if name not in best or value < best[name]["value"]:
                        best[name] = dict(value=value, snapshot=copy.deepcopy(row))
                        states[name] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"{job['job_id']}: epoch {epoch}/{cfg['epochs']}, "
                      f"train L2={row['train']['relative_l2']:.6f}, val L2={row['validation']['relative_l2']:.6f}", flush=True)
            history.append(row)
            log.write(json.dumps(row, allow_nan=False) + "\n"); log.flush()
    states["last"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    saved = {}
    for name, state in states.items():
        path = folder / (name + ".pt")
        torch.save(dict(model=state, config=cfg, selected_indices=ids,
            input_mean=mu, input_std=std, trunk_dim=2, initialization_seed=job["initialization_seed"],
            checkpoint_rule=name, epoch=cfg["epochs"] if name == "last" else best[name]["snapshot"]["epoch"],
            control=job["control"], original_result=job["original_result"]), path)
        saved[name] = dict(file=path.name, sha256=sha256(path))
    return dict(status="completed", job=job, best=best, last=history[-1],
        initial_state_sha256=initial_digest, epoch_orders_sha256=order_digest.hexdigest(),
        elapsed_seconds=time.perf_counter() - started, device=str(device), torch_version=torch.__version__,
        cuda_version=torch.version.cuda, checkpoint_sha256=saved,
        history_file="history.jsonl", history_sha256=sha256(folder / "history.jsonl"))


def write_csv_once(path: Path, rows: list[dict]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    content = buffer.getvalue().replace("\r\n", "\n")
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Refusing to replace different summary: {path}")
    else:
        with path.open("x", encoding="utf-8", newline="") as f:
            f.write(content)


def save_summaries(output: Path, results: list[dict]) -> None:
    rows = []
    for result in results:
        job = result["job"]
        row = {k: job[k] for k in ("job_id", "method", "seed", "control", "initialization_seed")}
        row.update(status=result["status"], best_validation_epoch=None,
                   original_best_validation_relative_l2=job["original_best_validation"]["relative_l2"])
        for snapshot in ("best_validation", "best_train", "last"):
            for split in ("train", "validation"):
                for metric in ("relative_l2", "relative_l2_cvar90", "relative_l2_q95", "rmse", "sample_rmse_q95"):
                    row[f"{snapshot}_{split}_{metric}"] = None
        row.update(elapsed_seconds=None, error=result.get("error", ""))
        if result["status"] == "completed":
            row["best_validation_epoch"] = result["best"]["best_validation"]["snapshot"]["epoch"]
            row["elapsed_seconds"] = result["elapsed_seconds"]
            for name in ("best_validation", "best_train", "last"):
                snap = result["last"] if name == "last" else result["best"][name]["snapshot"]
                for split in ("train", "validation"):
                    for metric, value in snap[split].items():
                        row[f"{name}_{split}_{metric}"] = value
        rows.append(row)
    write_csv_once(output / "summary.csv", rows)


def run(plan: dict, output: Path, resume: bool) -> None:
    import torch
    torch.set_num_threads(1)
    if output.exists() and not resume:
        raise FileExistsError(f"Output exists; use --resume to verify and skip recorded outcomes: {output}")
    if resume and not (output / "protocol.json").exists():
        raise FileNotFoundError("--resume requires a saved protocol")
    requested = plan["device_requested"]
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available() else
                          "cpu" if requested == "auto" else requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no training started")
    check_sources(plan)
    output.mkdir(parents=True, exist_ok=resume)
    write_once(output / "protocol.json", plan)
    data = read_arrays(ROOT / plan["dataset"])
    results = []
    for job in plan["jobs"]:
        folder = output / job["job_id"]
        if (folder / "result.json").exists():
            result = read_json(folder / "result.json")
            validate_completed(folder, result, job)
            results.append(result)
            print(f"Verified and skipped {job['job_id']}: {result['status']}", flush=True)
            continue
        check_sources(plan)
        folder.mkdir(exist_ok=True)
        i = 0
        while (folder / f"attempt_{i:03d}").exists():
            i += 1
        attempt = folder / f"attempt_{i:03d}"; attempt.mkdir()
        try:
            result = train_fit(job, data, plan, device, attempt)
        except Exception as error:
            result = dict(status="failed", job=job, error=repr(error), traceback=traceback.format_exc(), device=str(device))
            print(f"FAILED {job['job_id']}: {error}; outcome retained.", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        result["attempt"] = attempt.name
        write_once(attempt / "result.json", result)
        write_once(folder / "result.json", result)
        results.append(result)
    check_sources(plan)
    verified_pairs = 0
    for pair_id in sorted({j["pair_id"] for j in plan["jobs"]}):
        pair = [r for r in results if r["job"]["pair_id"] == pair_id]
        if len(pair) == 2 and all(r["status"] == "completed" for r in pair):
            for key in ("initial_state_sha256", "epoch_orders_sha256", "device", "torch_version"):
                if pair[0][key] != pair[1][key]:
                    raise ValueError(f"Pair not controlled: {pair_id}, {key}")
            verified_pairs += 1
    save_summaries(output, results)
    failed = sum(r["status"] == "failed" for r in results)
    write_once(output / "audit.json", dict(expected_jobs=len(plan["jobs"]),
        completed=len(results)-failed, failed=failed, paired_starts_and_orders_verified=verified_pairs,
        source_hashes_unchanged=True, no_test_arrays_read=True, pde_solves=0, acquisition_rounds=0,
        original_results_modified=False))
    print(f"Saved {output / 'summary.csv'}; completed={len(results)-failed}, failed={failed}", flush=True)
    if failed:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip verified recorded outcomes; unfinished jobs restart in a new attempt directory, not optimizer-state continuation")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--save_plan", type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve(); output.relative_to((ROOT / "tailrisk_al").resolve())
    if args.resume and not args.run:
        parser.error("--resume requires --run")
    if args.save_plan and args.run:
        parser.error("Save the plan before --run")
    if args.run and not args.plan:
        parser.error("--run requires a reviewed --plan")
    plan = build_plan(args.device)
    if args.plan:
        args.plan.resolve().relative_to((ROOT / "tailrisk_al").resolve())
        if read_json(args.plan) != plan:
            raise ValueError("Code/data/indices/settings differ from frozen plan")
    if args.save_plan:
        path = args.save_plan.resolve(); path.relative_to((ROOT / "tailrisk_al").resolve())
        path.parent.mkdir(parents=True, exist_ok=True); write_once(path, plan)
    print(json.dumps(dict(preflight="passed", cost=plan["cost"], source_files=len(plan["source_sha256"]),
                          output_dir=str(output)), indent=2), flush=True)
    if not args.run:
        print("Preflight only; no training, test-array reads or run-directory creation.")
        return
    run(plan, output, args.resume)


if __name__ == "__main__":
    main()
