"""Prepare or run an isolated DeepONet small-set fitting diagnostic.

Default: read-only preflight, no torch import or training. --run: 24 fixed
fits, never acquisition or PDE solves. Existing paper runs are never changed.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "tailrisk_al/runs/deeponet_small_fit_diagnostic_v1"
INVENTORY = ROOT / "tailrisk_al/reports/model_learnability_20261019_v1/history_inventory.csv"
PDE_ORDER = ("ce", "burgers", "darcy", "cns")
SIZES = (32, 128)
INITIALIZATIONS = (101, 102, 103)
SAMPLE_SEED = 20261019
STEPS = 4000
EVAL_EVERY = 100


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_once(path: Path, value: dict) -> None:
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Refusing to replace existing content: {path}")
        return
    with path.open("x", encoding="utf-8") as f:
        f.write(text)


def balanced_nested_indices(regime: np.ndarray, maximum: int, seed: int) -> np.ndarray:
    """Round-robin source coverage; diagnostic sampling, never acquisition."""
    labels = np.asarray(regime)
    if labels.ndim != 1 or not np.array_equal(np.unique(labels), np.arange(5)):
        raise ValueError("Expected one-dimensional source labels R0--R4")
    if maximum <= 0 or maximum > labels.size:
        raise ValueError("Invalid diagnostic subset size")
    rng = np.random.default_rng(int(seed))
    pools = [rng.permutation(np.flatnonzero(labels == k)) for k in range(5)]
    ids = []
    for i in range(maximum):
        k, offset = i % 5, i // 5
        if offset >= pools[k].size:
            raise ValueError(f"Source R{k} has too few samples for balanced coverage")
        ids.append(int(pools[k][offset]))
    return np.asarray(ids, dtype=np.int64)


def read_arrays(path: Path) -> dict[str, np.ndarray]:
    # Do not even access test arrays: this is a train/validation diagnostic.
    with np.load(path) as source:
        data = {k: source[k].astype(np.float32) for k in
                ("x", "train_a", "train_u", "val_a", "val_u")}
        data["train_regime"] = source["train_regime"].astype(np.int64)
    for key, array in data.items():
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite {key}: {path}")
    if len(data["train_a"]) != len(data["train_u"]) or len(data["train_u"]) != len(data["train_regime"]):
        raise ValueError(f"Training row mismatch: {path}")
    if len(data["val_a"]) != 1000 or len(data["val_u"]) != 1000:
        raise ValueError(f"Expected 1000 fixed validation examples: {path}")
    if len(data["x"]) != data["train_u"].shape[1] or data["val_u"].shape[1] != data["train_u"].shape[1]:
        raise ValueError(f"Coordinate/output mismatch: {path}")
    return data


def parameter_count(branch_dim: int, trunk_dim: int, config: dict) -> int:
    w, d, r = (int(config[k]) for k in ("width", "depth", "latent_dim"))
    def mlp(n):
        return n*w+w + (d-1)*(w*w+w) + w*r+r
    return mlp(branch_dim)+mlp(trunk_dim)+1


def build_plan(device: str) -> dict:
    with INVENTORY.open(encoding="utf-8", newline="") as f:
        reference_rows = [r for r in csv.DictReader(f) if r["architecture"] == "DeepONet"
            and r["method"] == "residual_tail_static_allocation" and r["seed"] == "42" and r["budget"] == "1024"]
    if {r["pde"] for r in reference_rows} != set(PDE_ORDER) or len(reference_rows) != 4:
        raise ValueError("Missing/duplicate frozen reference configurations")
    refs = {r["pde"]:r for r in reference_rows}
    source_paths = {INVENTORY, Path(__file__).resolve(), ROOT/"tailrisk_al/model.py",
                    ROOT/"tailrisk_al/acquisition.py", ROOT/"tailrisk_al/reports/overleaf_risc_al_v2/main.tex"}
    datasets, jobs = [], []
    for pde_index, pde in enumerate(PDE_ORDER):
        ref = refs[pde]
        result_path = ROOT / ref["result_path"]
        protocol_path = result_path.parents[2] / "protocol.json"
        result, protocol = read_json(result_path), read_json(protocol_path)
        if result["training"]["config"] != protocol["final_config"]:
            raise ValueError(f"Reference configuration mismatch: {pde}")
        config = result["training"]["config"]
        if (config["width"], config["depth"], config["latent_dim"]) != (128, 3, 64):
            raise ValueError("Unexpected architecture; review before running")
        if config["learning_rate"] != 1e-3 or config["weight_decay"] != 1e-6:
            raise ValueError("Frozen optimizer configuration changed; review before running")
        path = ROOT / ref["dataset"]
        if path.resolve() != (ROOT/protocol["data"]).resolve():
            raise ValueError("Reference dataset mismatch")
        data = read_arrays(path)
        trunk_dim = 1 if data["x"].ndim == 1 else int(data["x"].shape[1])
        ids = balanced_nested_indices(data["train_regime"], max(SIZES), SAMPLE_SEED+pde_index)
        mu = data["train_a"].mean(axis=0,keepdims=True).astype(np.float32)
        sigma = np.maximum(data["train_a"].std(axis=0,keepdims=True),1e-6).astype(np.float32)
        datasets.append(dict(pde=pde, path=path.relative_to(ROOT).as_posix(),
            reference_result=result_path.relative_to(ROOT).as_posix(),
            source_configuration=config, branch_dim=int(data["train_a"].shape[1]),
            trunk_dim=trunk_dim, output_dim=int(data["train_u"].shape[1]),
            train_pool_size=len(data["train_a"]), validation_size=len(data["val_a"]),
            input_mean_sha256=hashlib.sha256(mu.tobytes()).hexdigest(),
            input_std_sha256=hashlib.sha256(sigma.tobytes()).hexdigest(),
            parameters=parameter_count(data["train_a"].shape[1],trunk_dim,config)))
        source_paths.update((path,result_path,protocol_path))
        for n in SIZES:
            selected = ids[:n]
            counts = np.bincount(data["train_regime"][selected], minlength=5).tolist()
            for seed in INITIALIZATIONS:
                jobs.append(dict(job_id=f"{pde}_n{n}_init{seed}",pde=pde,n=n,initialization_seed=seed,
                    selected_indices=selected.tolist(),source_counts=counts))
    return dict(kind="fixed_small_set_fit_diagnostic",version=1,datasets=datasets,jobs=jobs,
        steps=STEPS,eval_every=EVAL_EVERY,initializations=list(INITIALIZATIONS),sample_seed=SAMPLE_SEED,
        device_requested=device, optimizer="AdamW",scheduler="CosineAnnealingLR; T_max=4000 updates",
        batch_policy="Full selected subset each update; no repeated-label queries, no weighted loss or sampling",
        learning_rate=1e-3,weight_decay=1e-6,gradient_clip_norm=5.0,
        loss="Unchanged tailrisk_al.model.relative_training_loss",
        checkpoint_rules=["lowest actual train relative MSE at evaluation snapshots", "lowest validation mean relative L2 at snapshots", "last update"],
        diagnostic_milestone="First snapshot with mean train relative L2 <=0.01; descriptive only, no early stopping or universal adequacy claim",
        qualifications=["Source labels select representative diagnostic subsets only; not an acquisition policy.",
            "One frozen data realization per PDE (including Burgers seed42), three new network initializations; not three independent datasets.",
            "Same architecture/loss/optimizer settings as main; full-batch4000-step diagnostic is a DIFFERENT schedule, not a new fair-AL comparison.",
            "No validation gradients; no test arrays read; no acquisition/probes/PDE solves.",
            "Fitting small known sets does not establish generalization, and failure does not prove intrinsic unlearnability."],
        cost=dict(fits=len(jobs),gradient_updates=len(jobs)*STEPS,
                  training_example_presentations=sum(j["n"]*STEPS for j in jobs),
                  evaluation_snapshots_per_fit=STEPS//EVAL_EVERY+1,
                  validation_forward_examples=len(jobs)*(STEPS//EVAL_EVERY+1)*1000,
                  new_pde_solves=0,acquisition_rounds=0),
        source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in sorted(source_paths)})


def check_sources(plan: dict) -> None:
    for name,expected in plan["source_sha256"].items():
        if sha256(ROOT/name) != expected:
            raise ValueError(f"Source changed: {name}")


def fit_job(job: dict, dataset: dict, data: dict, plan: dict, device, folder: Path) -> dict:
    import torch
    from tailrisk_al.model import DeepONet1D, seed_everything, relative_training_loss, predict, metric_summary
    seed_everything(job["initialization_seed"])
    cfg = dataset["source_configuration"]
    model = DeepONet1D(dataset["branch_dim"],cfg["width"],cfg["depth"],cfg["latent_dim"],dataset["trunk_dim"]).to(device)
    if sum(p.numel() for p in model.parameters()) != dataset["parameters"]:
        raise ValueError("Model parameter count differs from preflight")
    mu = data["train_a"].mean(axis=0,keepdims=True).astype(np.float32)
    sigma = np.maximum(data["train_a"].std(axis=0,keepdims=True),1e-6).astype(np.float32)
    ids = np.asarray(job["selected_indices"],dtype=np.int64)
    selected_a, selected_u = data["train_a"][ids], data["train_u"][ids]
    a_tensor = torch.from_numpy(((selected_a-mu)/sigma).astype(np.float32)).to(device)
    target = torch.from_numpy(selected_u).to(device)
    x = torch.from_numpy(data["x"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=plan["learning_rate"],weight_decay=plan["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=plan["steps"])
    best, states, history = {}, {}, []
    started = time.perf_counter()
    online_loss = None
    with (folder/"history.jsonl").open("x",encoding="utf-8") as log:
        for step in range(plan["steps"]+1):
            if step:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = relative_training_loss(model(a_tensor,x),target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss at update {step}")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),plan["gradient_clip_norm"])
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"Nonfinite gradient at update {step}")
                optimizer.step()
                scheduler.step()
                online_loss = float(loss.detach().cpu())
            if step % plan["eval_every"] and step != plan["steps"]:
                continue
            model.eval()
            train_pred = predict(model,selected_a,data["x"],mu,sigma,128,device)
            val_pred = predict(model,data["val_a"],data["x"],mu,sigma,128,device)
            if not np.isfinite(train_pred).all() or not np.isfinite(val_pred).all():
                raise FloatingPointError(f"Nonfinite diagnostic predictions at update {step}")
            actual_loss = float(relative_training_loss(torch.from_numpy(train_pred),torch.from_numpy(selected_u)))
            row = dict(step=step,online_train_loss_before_last_update=online_loss,
                actual_train_relative_mse=actual_loss,train=metric_summary(train_pred,selected_u),
                validation=metric_summary(val_pred,data["val_u"]),next_learning_rate=float(optimizer.param_groups[0]["lr"]))
            history.append(row)
            log.write(json.dumps(row,allow_nan=False)+"\n"); log.flush()
            for name,value in (("best_train",actual_loss),("best_validation",row["validation"]["relative_l2"])):
                if name not in best or value < best[name]["value"]:
                    best[name] = dict(value=value,snapshot=copy.deepcopy(row))
                    states[name] = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if step % 1000 == 0:
                print(f"{job['job_id']}: update {step}/{plan['steps']}, "
                      f"train L2={row['train']['relative_l2']:.6f}, val L2={row['validation']['relative_l2']:.6f}",flush=True)
    states["last"] = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    saved = {}
    for name,state in states.items():
        path = folder/(name+".pt")
        torch.save(dict(model=state,architecture="DeepONet",config={k:cfg[k] for k in ("width","depth","latent_dim")},
            source_training_configuration=cfg,diagnostic_batch_size=job["n"],
            diagnostic_optimizer=dict(name="AdamW",learning_rate=plan["learning_rate"],weight_decay=plan["weight_decay"]),
            diagnostic_scheduler=plan["scheduler"],
            diagnostic_steps=plan["steps"],selected_indices=ids,input_mean=mu,input_std=sigma,
            trunk_dim=dataset["trunk_dim"],initialization_seed=job["initialization_seed"],
            checkpoint_rule=name,step=(plan["steps"] if name == "last" else best[name]["snapshot"]["step"])),path)
        saved[name] = dict(file=path.name,sha256=sha256(path))
    reached = [h["step"] for h in history if h["train"]["relative_l2"] <= .01]
    return dict(status="completed",job=job,dataset=dataset["path"],elapsed_seconds=time.perf_counter()-started,
        device=str(device),torch_version=torch.__version__,best=best,last=history[-1],
        first_train_mean_l2_le_1percent_step=min(reached) if reached else None,
        checkpoint_sha256=saved,history_file="history.jsonl",history_sha256=sha256(folder/"history.jsonl"))


def validate_completed(folder: Path, result: dict, job: dict) -> None:
    if result["job"] != job:
        raise ValueError(f"Saved job differs from protocol: {folder}")
    attempt = folder/result["attempt"]
    if result["status"] == "completed":
        for record in result["checkpoint_sha256"].values():
            if sha256(attempt/record["file"]) != record["sha256"]:
                raise ValueError(f"Saved diagnostic checkpoint changed: {attempt}")
        if sha256(attempt/result["history_file"]) != result["history_sha256"]:
            raise ValueError(f"Saved diagnostic history changed: {attempt}")


def run(plan: dict, output: Path, resume: bool) -> None:
    import torch
    torch.set_num_threads(1)
    if output.exists() and not resume:
        raise FileExistsError(f"Output already exists; use --resume to verify/skip finished jobs: {output}")
    if resume and not (output/"protocol.json").exists():
        raise FileNotFoundError("--resume requires an existing diagnostic protocol")
    requested = plan["device_requested"]
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available() else
                          "cpu" if requested == "auto" else requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no training started")
    if device.type not in ("cpu","cuda"):
        raise ValueError("Use cpu, cuda, or auto")
    output.mkdir(parents=True,exist_ok=resume)
    write_once(output/"protocol.json",plan)
    print(f"Executing {plan['cost']['fits']} independent small fits on {device}; no PDE solves or acquisition.",flush=True)
    datasets = {d["pde"]:d for d in plan["datasets"]}
    cache, results = {}, []
    for job in plan["jobs"]:
        folder = output/job["job_id"]
        if (folder/"result.json").exists():
            result = read_json(folder/"result.json")
            validate_completed(folder,result,job)
            results.append(result)
            print(f"Verified saved {job['job_id']}: {result['status']}; skipped.",flush=True)
            continue
        check_sources(plan)
        folder.mkdir(exist_ok=True)
        attempt_index = 0
        while (folder/f"attempt_{attempt_index:03d}").exists():
            attempt_index += 1
        attempt = folder/f"attempt_{attempt_index:03d}"
        attempt.mkdir()
        data_spec = datasets[job["pde"]]
        if job["pde"] not in cache:
            cache[job["pde"]] = read_arrays(ROOT/data_spec["path"])
        try:
            result = fit_job(job,data_spec,cache[job["pde"]],plan,device,attempt)
        except Exception as error:
            result = dict(status="failed",job=job,dataset=data_spec["path"],
                error=repr(error),traceback=traceback.format_exc(),device=str(device))
            print(f"FAILED {job['job_id']}: {error}; retained, continuing other jobs.",flush=True)
            if device.type == "cuda": torch.cuda.empty_cache()
        result["attempt"] = attempt.name
        write_once(attempt/"result.json",result)
        write_once(folder/"result.json",result)
        results.append(result)
    check_sources(plan)
    rows = []
    for result in results:
        row = dict(job_id=result["job"]["job_id"],pde=result["job"]["pde"],n=result["job"]["n"],
            initialization_seed=result["job"]["initialization_seed"],status=result["status"],
            best_train_step=None,best_train_relative_l2=None,val_at_best_train=None,
            best_validation_step=None,train_at_best_validation=None,best_validation_relative_l2=None,
            last_train_relative_l2=None,last_val_relative_l2=None,first_train_l2_le_1percent_step=None,
            elapsed_seconds=None,error=result.get("error",""))
        if result["status"] == "completed":
            bt,bv = (result["best"][k]["snapshot"] for k in ("best_train","best_validation"))
            row.update(best_train_step=bt["step"],best_train_relative_l2=bt["train"]["relative_l2"],
                val_at_best_train=bt["validation"]["relative_l2"],best_validation_step=bv["step"],
                train_at_best_validation=bv["train"]["relative_l2"],best_validation_relative_l2=bv["validation"]["relative_l2"],
                last_train_relative_l2=result["last"]["train"]["relative_l2"],last_val_relative_l2=result["last"]["validation"]["relative_l2"],
                first_train_l2_le_1percent_step=result["first_train_mean_l2_le_1percent_step"],elapsed_seconds=result["elapsed_seconds"])
        rows.append(row)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = output/"summary.csv"
    if summary.exists():
        if summary.read_text(encoding="utf-8") != buffer.getvalue().replace("\r\n","\n"):
            raise ValueError("Refusing to replace a different diagnostic summary")
    else:
        with summary.open("x",encoding="utf-8",newline="") as f: f.write(buffer.getvalue())
    write_once(output/"audit.json",dict(expected_jobs=24,completed=sum(r["status"] == "completed" for r in results),
        failed=sum(r["status"] == "failed" for r in results),source_hashes_unchanged=True,
        no_test_arrays_read=True,pde_solves=0,acquisition_rounds=0,original_results_modified=False))
    print(f"Saved {summary}; completed={sum(r['status']=='completed' for r in results)}, "
          f"failed={sum(r['status']=='failed' for r in results)}",flush=True)
    if any(r["status"] == "failed" for r in results):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--resume",action="store_true",help="Skip verified finished jobs; restart interrupted attempts in a NEW subfolder. Never continue optimizer state or retry recorded failures.")
    parser.add_argument("--device",default="auto",choices=("auto","cpu","cuda"))
    parser.add_argument("--output_dir",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--plan",type=Path,help="Require exact match with a previously saved preflight plan")
    parser.add_argument("--save_plan",type=Path,help="Save a reviewable frozen plan without training")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.relative_to((ROOT/"tailrisk_al").resolve())
    if args.resume and not args.run:
        parser.error("--resume requires --run")
    if args.save_plan and args.run:
        parser.error("Save the plan before using --run")
    plan = build_plan(args.device)
    if args.plan:
        args.plan.resolve().relative_to((ROOT/"tailrisk_al").resolve())
        if read_json(args.plan) != plan:
            raise ValueError("Code/data/settings differ from the frozen preflight plan; review before running")
    if args.save_plan:
        path = args.save_plan.resolve()
        path.relative_to((ROOT/"tailrisk_al").resolve())
        path.parent.mkdir(parents=True,exist_ok=True)
        write_once(path,plan)
    print(json.dumps(dict(preflight="passed",cost=plan["cost"],
        datasets=[{k:d[k] for k in ("pde","branch_dim","trunk_dim","output_dim","parameters")} for d in plan["datasets"]],
        output_dir=str(output),source_files=len(plan["source_sha256"])),indent=2),flush=True)
    if not args.run:
        print("Read-only preflight: no training, test-array access or output directory creation. Add --run to execute.")
        return
    run(plan,output,args.resume)


if __name__ == "__main__":
    main()
