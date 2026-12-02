"""Prepare/run a paper-based learned-UQ acquisition baseline, DeepONet only.

Default preflight never trains. --phase initial_uq trains the reusable initial
UQ states; --phase baseline queries/retrains at512/1024 with the frozen plan.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
from statistics import mean, stdev
import traceback

import numpy as np

from tailrisk_al.run_small_fit_diagnostic import ROOT, INVENTORY, read_arrays, read_json, sha256, check_sources, write_once
from tailrisk_al.run_darcy_fixed_selection_control import array_digest, state_digest, write_csv_once

REPORT = ROOT / "tailrisk_al/reports/learned_uq_baseline_v1"
OUTPUT = ROOT / "tailrisk_al/runs/learned_uq_baseline_v1"
NAME = "winovich_learned_uq"
PDES = ("ce", "burgers", "darcy", "cns")
SEEDS = (42,43,44)
BUDGETS = (512,1024)
BASELINES = ("random","target_mass_random","coreset_latent","ensemble_uncertainty","lcmd_latent","residual_tail_static_allocation")
METRICS = ("relative_l2","relative_l2_cvar90","relative_l2_q95","rmse","sample_rmse_q95")


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def runtime():
    import torch
    return dict(python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),cuda=torch.version.cuda)


def initial_ids(seed, pool_size=10000):
    return np.sort(np.random.default_rng(seed).choice(pool_size,256,replace=False)).astype(np.int64)


def build_plan(device):
    from tailrisk_al.predictive_uq_model import UQConfig
    old_path = ROOT / "tailrisk_al/reports/fno_evidence_extension_v1/plan.json"
    hard_path = ROOT / "tailrisk_al/reports/hard_example_control_v1/plan.json"
    paper_manifest = ROOT / "tailrisk_al/reports/winovich_learned_uq_design_20261028/source_manifest.json"
    old,hard = read_json(old_path),read_json(hard_path)
    check_sources(old); check_sources(hard)
    sources = dict(old["source_sha256"])
    for key,value in hard["source_sha256"].items():
        if key in sources and sources[key]!=value:
            raise ValueError(f"Inconsistent frozen source: {key}")
        sources[key] = value
    for path in (old_path,hard_path,paper_manifest,INVENTORY,Path(__file__),
        ROOT/"tailrisk_al/predictive_uq_model.py",ROOT/"tailrisk_al/learned_uq_acquisition.py",
        ROOT/"tailrisk_al/tests/test_learned_uq_baseline.py",REPORT/"README_CN.md"):
        sources[relative(path)] = sha256(path)
    with INVENTORY.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["architecture"]=="DeepONet" and int(r["budget"]) in BUDGETS]
    paper_cells_path = ROOT/"tailrisk_al/reports/overleaf_risc_al_v2/data/deeponet_cells.csv"
    with paper_cells_path.open(encoding="utf-8-sig") as f:
        paper_cells = {(v["pde"],int(v["seed"]),v["method"],int(v["budget"])):v for v in csv.DictReader(f)}
    sources[relative(paper_cells_path)] = sha256(paper_cells_path)
    if len(rows)!=144:
        raise ValueError("Expected original144 comparison cells")
    cache, jobs, references = {}, [], []
    for pde in PDES:
        for seed in SEEDS:
            group = [r for r in rows if r["pde"]==pde and int(r["seed"])==seed]
            if len(group)!=12 or {(r["method"],int(r["budget"])) for r in group}!={(m,b) for m in BASELINES for b in BUDGETS}:
                raise ValueError("Missing/duplicate original baseline references")
            first = next(r for r in group if r["method"]==BASELINES[-1] and r["budget"]=="1024")
            dataset = first["dataset"]
            if dataset not in cache:
                data = read_arrays(ROOT/dataset)
                mu = data["train_a"].mean(axis=0,keepdims=True).astype(np.float32)
                std = np.maximum(data["train_a"].std(axis=0,keepdims=True),1e-6).astype(np.float32)
                cache[dataset] = data,mu,std
            data,mu,std = cache[dataset]
            if len(data["train_a"])!=10000:
                raise ValueError("Unexpected pool size")
            ids = initial_ids(seed)
            configs = []
            for row in group:
                path = ROOT/row["result_path"]
                proto_path = path.parents[2]/"protocol.json"
                result,proto = read_json(path),read_json(proto_path)
                if (result["method"],result["seed"],result["budget"])!=(row["method"],seed,int(row["budget"])):
                    raise ValueError("Original identity mismatch")
                cell = paper_cells[pde,seed,row["method"],int(row["budget"])]
                if any(float(cell[k])!=result["test"][k] for k in ("relative_l2","relative_l2_cvar90")):
                    raise ValueError("Original reference metrics differ from active manuscript CSV")
                if row["dataset"]!=dataset or (ROOT/proto["data"]).resolve()!=(ROOT/dataset).resolve():
                    raise ValueError("Dataset mismatch")
                if proto["initial_indices"]!=ids.tolist() or proto["initial_n"]!=256 or proto["query_size"]!=256:
                    raise ValueError("Original initial/query protocol differs")
                cfg = result["training"]["config"]
                if cfg!=proto["final_config"]:
                    raise ValueError("Final configuration mismatch")
                configs.append(cfg)
                selected = np.asarray(result["selected_indices"],dtype=np.int64)
                if len(selected)!=result["budget"] or len(np.unique(selected))!=len(selected) or not set(ids).issubset(selected):
                    raise ValueError("Invalid original selected set")
                references.append(dict(pde=pde,seed=seed,method=row["method"],budget=int(row["budget"]),
                    path=relative(path),validation=result["validation"],test=result["test"],selected_indices=selected.tolist()))
                for pin in (path,proto_path,path.with_name("model.pt")):
                    sources[relative(pin)] = sha256(pin)
            cfg = configs[0]
            if any(c!=cfg for c in configs) or (cfg["epochs"],cfg["batch_size"],cfg["width"],cfg["depth"],cfg["latent_dim"])!=(400,64,128,3,64):
                raise ValueError("Original shared final settings changed")
            sources[dataset] = sha256(ROOT/dataset)
            jobs.append(dict(job_id=f"{pde}_seed{seed}",pde=pde,seed=seed,dataset=dataset,initial_indices=ids.tolist(),
                initial_model_seed=seed+12017,final_config=cfg,branch_dim=data["train_a"].shape[1],
                output_dim=data["train_u"].shape[1],trunk_dim=1 if data["x"].ndim==1 else data["x"].shape[1],
                input_mean_sha256=array_digest(mu),input_std_sha256=array_digest(std)))
    uq = UQConfig()
    updates_uq = sum(math.ceil(n/uq.batch_size)*uq.epochs for n in (256,512,768))*12
    updates_final = sum(math.ceil(b/64)*400 for b in BUDGETS)*12
    return dict(kind="winovich_learned_uq_acquisition_deeponet",version=1,device=device,runtime=runtime(),
        paper_reference=dict(arxiv="2503.03178v4",doi="10.1016/j.jcp.2026.114791",
            provided_pdf_sha256=read_json(paper_manifest)["provided_pdf_sha256"],
            source_sections="Eq1,AppendixC.2/D.2; fixed-terminal/shared-final adaptation"),
        architecture="deeponet",method=NAME,uq_config=uq.to_dict(),jobs=jobs,references=references,
        budgets=list(BUDGETS),initial_n=256,query_size=256,source_sha256=sources,
        semantics=dict(uncertainty="one scalar log_sigma per fixed terminal state; shared early branch,128/128/1SiLU head",
            loss="joint absolute Gaussian NLL including constant; float64 reduction; no detach/energy normalization/clipping",
            optimizer="Adam2.5e-4, .99 decay per epoch to5e-5, reset each round,clip5",
            weights="network warm-start; LAST weights; initial sigma1 by zero final UQ layer",
            query="global top256 by log_sigma; ascending candidate ID for exact ties; no candidate labels",
            final="original mean-only relative-MSE final training from scratch, seed+13B, best validation mean-L2",
            interpretation="paper-based acquisition adaptation under shared final training, not native end-to-end replication"),
        cost=dict(trajectories=12,initial_uq_fits_reused=12,total_uq_training_stages=36,shared_final_fits=24,
            initial_uq_gradient_updates=12*math.ceil(256/uq.batch_size)*uq.epochs,
            total_uq_gradient_updates=updates_uq,final_gradient_updates=updates_final,
            total_gradient_updates=updates_uq+updates_final,
            training_presentations=12*uq.epochs*(256+512+768)+12*400*(512+1024),
            new_pde_solves=0,extra_unique_labels_for_calibration=0),
        label_accounting=dict(training_budget_includes_initial=True,extra_labeled_validation=1000,
            learning_labels_by_budget={str(b):b+1000 for b in BUDGETS},test_labels=1000,
            initial_uq_phase_test_arrays_read=False,baseline_test_arrays_read="only final reporting; not acquisition/selection",
            method_seeds_not_independent_datasets=True),
        qualifications=["User approved ONE additional acquisition baseline,not Random-NLL or native endpoints.",
            "Four PDEs and all three seeds retained,including negative outcomes; no manuscript replacement.",
            "Initial-UQ phase is first actual acquisition fit,reused unchanged; no extra calibration labels.",
            "1500epochs follows paper AppendixC.2 DeepONet AL,not the150-epoch FNOadvection setting.",
            "Same target output/context normalization as current tasks;no reference-energy rescaling in NLL.",
            "Clip5,zero UQ output initialization,shared GELU mean/SiLU head and float64 NLL are disclosed implementation choices.",
            "Training/validation diagnostics cannot select UQ epochs,checkpoints,weights or candidates.",
            "Sufficient fitting/calibration remains to be checked from actual initial-UQ histories,not certified by preflight.",
            "Validation/test repeatedly used in project development,not pristine new independent confirmation."])


def normalizers(data,job):
    mu = data["train_a"].mean(axis=0,keepdims=True).astype(np.float32)
    std = np.maximum(data["train_a"].std(axis=0,keepdims=True),1e-6).astype(np.float32)
    if array_digest(mu)!=job["input_mean_sha256"] or array_digest(std)!=job["input_std_sha256"]:
        raise ValueError("Changed normalization")
    return mu,std


def validate_unit(folder,result,key):
    if result["key"]!=key or result["status"] not in ("completed","failed"):
        raise ValueError("Unit identity/status changed")
    attempt = folder/result["attempt"]
    if attempt.parent!=folder or not attempt.name.startswith("attempt_") or attempt.is_symlink():
        raise ValueError("Invalid attempt path")
    if read_json(attempt/"result.json")!=result:
        raise ValueError("Attempt marker differs")
    for name,digest in result["artifacts_sha256"].items():
        if Path(name).name!=name or sha256(attempt/name)!=digest:
            raise ValueError(f"Changed unit artifact: {attempt/name}")
    return result


def unit(folder,key,execute):
    """Never overwrite or rerun recorded outcomes; preserve interrupted attempts."""
    folder.mkdir(parents=True,exist_ok=True)
    if folder.is_symlink():
        raise ValueError("Unit cannot be a symlink")
    if (folder/"result.json").exists():
        result = validate_unit(folder,read_json(folder/"result.json"),key)
        print(f"Verified/skipped {folder.name}: {result['status']}",flush=True)
        return result
    recover = list(folder.glob("attempt_*/result.json"))
    if len(recover)>1:
        raise ValueError("Multiple recorded outcomes; do not choose an attempt")
    if recover:
        result = validate_unit(folder,read_json(recover[0]),key)
        write_once(folder/"result.json",result)
        return result
    i = 1
    while (folder/f"attempt_{i:04d}").exists():
        i += 1
    attempt = folder/f"attempt_{i:04d}"; attempt.mkdir()
    try:
        payload = execute(attempt)
        status,error = "completed",None
    except Exception as exc:
        status,error,payload = "failed",repr(exc),{}
        write_once(attempt/"failure.json",dict(error=error,traceback=traceback.format_exc()))
        print(f"FAILED {key}: {error}; retained, no automatic retry",flush=True)
    except BaseException:
        write_once(attempt/"interrupted.json",dict(traceback=traceback.format_exc()))
        raise
    result = dict(status=status,key=key,attempt=attempt.name,payload=payload,error=error,
        artifacts_sha256={p.name:sha256(p) for p in sorted(attempt.iterdir()) if p.is_file()})
    write_once(attempt/"result.json",result)
    validate_unit(folder,result,key)
    write_once(folder/"result.json",result)
    return result


def unit_key(job,kind,indices,number=None):
    return dict(job_id=job["job_id"],kind=kind,selected_indices_sha256=array_digest(np.asarray(indices,dtype="<i8")),
                n=len(indices),number=number)


def make_uq(job,plan):
    from tailrisk_al.predictive_uq_model import create_model,UQConfig
    return create_model(job["branch_dim"],job["trunk_dim"],job["final_config"],job["initial_model_seed"],UQConfig(**plan["uq_config"]))


def load_uq(job,plan,folder,result,indices,device):
    import torch
    validate_unit(folder,result,unit_key(job,"uq",indices))
    path = folder/result["attempt"]/"model.pt"
    ck = torch.load(path,map_location="cpu",weights_only=False)
    if ck["uq_config"]!=plan["uq_config"] or ck["mean_config"]!=job["final_config"] or ck["job_id"]!=job["job_id"]:
        raise ValueError("UQ checkpoint configuration changed")
    np.testing.assert_array_equal(ck["selected_indices"],indices)
    if ck["input_mean_sha256"]!=job["input_mean_sha256"] or ck["input_std_sha256"]!=job["input_std_sha256"]:
        raise ValueError("UQ checkpoint normalization changed")
    model = make_uq(job,plan)
    model.load_state_dict(ck["model"],strict=True)
    if state_digest(model)!=result["payload"]["training"]["end_state_sha256"]:
        raise ValueError("UQ state linkage changed")
    return model.to(device)


def execute_uq(job,plan,data,ids,parent,device,attempt):
    import torch
    from tailrisk_al.predictive_uq_model import UQConfig,predict_distribution,distribution_diagnostics
    from tailrisk_al.learned_uq_acquisition import train_uq_round
    mu,std = normalizers(data,job)
    if parent is None:
        model,expected = make_uq(job,plan).to(device),None
    else:
        parent_folder,parent_result,parent_ids = parent
        model = load_uq(job,plan,parent_folder,parent_result,parent_ids,device)
        expected = parent_result["payload"]["training"]["end_state_sha256"]
    before = state_digest(model)
    if expected is not None and before!=expected:
        raise ValueError("Warm-start is not the preceding last state")
    number = (len(ids)-256)//256+1
    training = train_uq_round(model,data["train_a"][ids],data["train_u"][ids],data["x"],mu,std,
        UQConfig(**plan["uq_config"]),job["seed"]+10000*number+2017,device,attempt)
    if training["start_state_sha256"]!=before:
        raise ValueError("UQ training reset the inherited network")
    # Monitoring only, after weights are fixed; never passed into train_uq_round.
    pred,scores = predict_distribution(model,data["val_a"],data["x"],mu,std,32,device)
    validation = distribution_diagnostics(pred,scores,data["val_u"])
    train_pred,train_scores = predict_distribution(model,data["train_a"][ids],data["x"],mu,std,32,device)
    np.savez_compressed(attempt/"diagnostics.npz",selected_indices=ids,train_prediction=train_pred,
        train_log_sigma=train_scores,validation_prediction=pred,validation_log_sigma=scores)
    torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},job_id=job["job_id"],
        uq_config=plan["uq_config"],mean_config=job["final_config"],selected_indices=ids,
        input_mean_sha256=job["input_mean_sha256"],input_std_sha256=job["input_std_sha256"]),attempt/"model.pt")
    write_once(attempt/"training.json",training)
    return dict(training=training,validation_monitor_only=validation,
        parent_end_state_sha256=expected,used_test_arrays=False,
        source_parent_checkpoint=None if parent is None else relative(parent[0]/parent[1]["attempt"]/"model.pt"))


def execute_query(job,plan,data,ids,uq_folder,uq_result,number,device,attempt):
    from tailrisk_al.predictive_uq_model import UQConfig
    from tailrisk_al.learned_uq_acquisition import query
    model = load_uq(job,plan,uq_folder,uq_result,ids,device)
    mu,std = normalizers(data,job)
    candidates = np.setdiff1d(np.arange(len(data["train_a"])),ids)
    added,scores = query(model,data["train_a"][candidates],candidates,data["x"],mu,std,256,UQConfig(**plan["uq_config"]),device)
    selected = np.sort(np.r_[ids,added]).astype(np.int64)
    np.savez_compressed(attempt/"acquisition.npz",labeled_indices=ids,candidate_indices=candidates,
        candidate_log_sigma=scores,added_indices=added,selected_indices=selected)
    return dict(method=NAME,round=number,before_n=len(ids),after_n=len(selected),added_indices=added.tolist(),
        selected_indices=selected.tolist(),score="log_sigma",uq_state_sha256=uq_result["payload"]["training"]["end_state_sha256"],
        score_min=float(scores.min()),score_max=float(scores.max()),score_std=float(scores.std()),
        candidate_labels_used=False,used_test_arrays=False)


def read_test(path):
    with np.load(path) as saved:
        return saved["test_a"].astype(np.float32),saved["test_u"].astype(np.float32)


def execute_final(job,plan,data,ids,device,attempt):
    import torch
    from tailrisk_al.model import TrainConfig,train_model,predict,metric_summary,per_sample_relative_l2,per_sample_rmse
    mu,std = normalizers(data,job)
    # Original trainer instantiates a NEW mean-only network; no UQ model argument.
    model,training = train_model(data["train_a"],data["train_u"],data["x"],ids,mu,std,TrainConfig(**job["final_config"]),
        job["seed"]+13*len(ids),device,val_a=data["val_a"],val_u=data["val_u"])
    test_a,test_u = read_test(ROOT/job["dataset"])
    metrics,per_sample = {},{}
    for split,a,u in (("train",data["train_a"][ids],data["train_u"][ids]),
                      ("validation",data["val_a"],data["val_u"]),("test",test_a,test_u)):
        pred = predict(model,a,data["x"],mu,std,job["final_config"]["batch_size"],device)
        if not np.isfinite(pred).all():
            raise FloatingPointError("Nonfinite common-final prediction")
        metrics[split] = metric_summary(pred,u)
        per_sample[f"{split}_relative_l2"] = per_sample_relative_l2(pred,u)
        per_sample[f"{split}_rmse"] = per_sample_rmse(pred,u)
        if job["pde"]=="cns":
            metrics[f"{split}_per_channel"] = {str(c):metric_summary(pred[:,c*128:(c+1)*128],u[:,c*128:(c+1)*128]) for c in range(3)}
    torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},config=job["final_config"],
        input_mean=mu,input_std=std,trunk_dim=job["trunk_dim"],selected_indices=ids,
        method=NAME,seed=job["seed"]+13*len(ids)),attempt/"model.pt")
    np.savez_compressed(attempt/"per_sample_errors.npz",selected_indices=ids,**per_sample)
    write_once(attempt/"training.json",training)
    return dict(method=NAME,pde=job["pde"],seed=job["seed"],budget=len(ids),selected_indices=ids.tolist(),
        selected_regime_counts=np.bincount(data["train_regime"][ids],minlength=5).tolist(),
        training=training,**metrics,used_test_arrays=True,final_seed=job["seed"]+13*len(ids),
        interpretation="common final-training acquisition comparison, not native NLL endpoint")


def validate_semantics(job,plan,data,folder,result):
    """Check protocol, histories, ranks and state seams beyond artifact hashes."""
    key = result["key"]
    validate_unit(folder,result,key)
    if result["status"]!="completed":
        return
    payload,attempt = result["payload"],folder/result["attempt"]
    if key["kind"]=="uq":
        t = payload["training"]
        if t!=read_json(attempt/"training.json") or t["config"]!=plan["uq_config"]:
            raise ValueError("UQ config/history linkage changed")
        history = [json.loads(line) for line in (attempt/"history.jsonl").read_text(encoding="utf-8").splitlines()]
        if history!=t["history"] or [r["epoch"] for r in history]!=list(range(1,plan["uq_config"]["epochs"]+1)):
            raise ValueError("Incomplete UQ history")
        if not t["optimizer_start_state_empty"] or t["n"]!=key["n"] or t["gradient_updates"]!=math.ceil(key["n"]/plan["uq_config"]["batch_size"])*plan["uq_config"]["epochs"]:
            raise ValueError("UQ training budget changed")
        for row in history:
            expected = max(plan["uq_config"]["minimum_learning_rate"],plan["uq_config"]["learning_rate"]*plan["uq_config"]["learning_rate_decay"]**(row["epoch"]-1))
            if not math.isclose(row["learning_rate"],expected,rel_tol=1e-12):
                raise ValueError("UQ learning rate changed")
        if key["n"]>256 and payload["parent_end_state_sha256"]!=t["start_state_sha256"]:
            raise ValueError("Broken UQ warm-start")
    elif key["kind"]=="query":
        from tailrisk_al.learned_uq_acquisition import top_uncertainty
        with np.load(attempt/"acquisition.npz") as saved:
            ids,candidates,scores = saved["labeled_indices"],saved["candidate_indices"],saved["candidate_log_sigma"]
            if array_digest(ids.astype("<i8"))!=key["selected_indices_sha256"]:
                raise ValueError("Query parent selected set changed")
            np.testing.assert_array_equal(candidates,np.setdiff1d(np.arange(len(data["train_a"])),ids))
            added = top_uncertainty(candidates,scores,256)
            np.testing.assert_array_equal(added,saved["added_indices"])
            np.testing.assert_array_equal(added,payload["added_indices"])
            np.testing.assert_array_equal(np.sort(np.r_[ids,added]),payload["selected_indices"])
    elif key["kind"]=="final":
        if payload["training"]["config"]!=job["final_config"] or payload["final_seed"]!=job["seed"]+13*key["n"]:
            raise ValueError("Common final trainer changed")
        if array_digest(np.asarray(payload["selected_indices"],dtype="<i8"))!=key["selected_indices_sha256"]:
            raise ValueError("Final selected set changed")
        vals = [v for v in payload["training"]["history"] if "val_relative_l2" in v]
        best = min(vals,key=lambda v:v["val_relative_l2"])
        if best["epoch"]!=payload["training"]["best_epoch"] or not np.isclose(best["val_relative_l2"],payload["validation"]["relative_l2"],rtol=2e-6,atol=2e-7):
            raise ValueError("Final best-validation rule changed")
    else:
        raise ValueError("Unknown unit kind")


def summarize(plan,output):
    cells,pairs = [],[]
    for job in plan["jobs"]:
        for budget in BUDGETS:
            path = output/job["job_id"]/f"final_b{budget}"/"result.json"
            result = read_json(path) if path.exists() else None
            ok = result is not None and result["status"]=="completed"
            row = dict(pde=job["pde"],seed=job["seed"],budget=budget,status="completed" if ok else "missing_or_failed")
            for split in ("train","validation","test"):
                for metric in METRICS:
                    row[f"{split}_{metric}"] = result["payload"][split][metric] if ok else None
            cells.append(row)
            refs = [r for r in plan["references"] if (r["pde"],r["seed"],r["budget"])==(job["pde"],job["seed"],budget)]
            for ref in refs:
                for split in ("validation","test"):
                    for metric in METRICS:
                        new = result["payload"][split][metric] if ok else None
                        baseline = ref[split][metric]
                        # Positive: Error-Guided AL beats the new UQ baseline.
                        ours,base = (baseline,new) if ref["method"]==BASELINES[-1] else (new,baseline)
                        pairs.append(dict(pde=job["pde"],seed=job["seed"],budget=budget,split=split,metric=metric,
                            comparison="ours_vs_learned_uq" if ref["method"]==BASELINES[-1] else f"learned_uq_vs_{ref['method']}",
                            status="completed" if ok else "missing_or_failed",new_error=new,reference_error=baseline,
                            gain_percent=100*(1-ours/base) if ok and base>0 else None,strict_win=int(ours<base) if ok else None))
    summaries = []
    for key in sorted({(r["pde"],r["budget"],r["split"],r["metric"],r["comparison"]) for r in pairs}):
        rr = [r for r in pairs if (r["pde"],r["budget"],r["split"],r["metric"],r["comparison"])==key]
        gains = [r["gain_percent"] for r in rr if r["gain_percent"] is not None]
        summaries.append(dict(zip(("pde","budget","split","metric","comparison"),key),expected_pairs=3,completed_pairs=len(gains),
            mean_gain_percent=mean(gains) if gains else None,sample_sd_percent=stdev(gains) if len(gains)>1 else None,
            wins=sum(r["strict_win"] or 0 for r in rr)))
    write_csv_once(output/"summary.csv",cells)
    write_csv_once(output/"paired_comparisons.csv",pairs)
    write_csv_once(output/"paired_summary.csv",summaries)


def label_unions(plan,output):
    grouped = {}
    for job in plan["jobs"]:
        entry = grouped.setdefault(job["dataset"],dict(new=set(),comparison=set()))
        entry["new"].update(job["initial_indices"])
        for path in (output/job["job_id"]).glob("query_*/result.json"):
            query_result = read_json(path)
            if query_result["status"]=="completed":
                entry["new"].update(query_result["payload"]["selected_indices"])
        for ref in plan["references"]:
            if (ref["pde"],ref["seed"])==(job["pde"],job["seed"]):
                entry["comparison"].update(ref.get("selected_indices",[]))
    return [dict(dataset=dataset,new_policy_training_union=len(d["new"]),
        comparison_training_union_including_old_methods=len(d["new"]|d["comparison"]),
        new_union_plus_fixed_validation=len(d["new"])+1000,
        comparison_union_plus_fixed_validation=len(d["new"]|d["comparison"])+1000,
        existing_test_labels_separate=1000) for dataset,d in sorted(grouped.items())]


def run(plan,phase,resume=False):
    import torch
    torch.set_num_threads(1)
    if OUTPUT.exists() and not resume:
        raise ValueError("Output exists; add --resume to preserve and verify all outcomes")
    if resume and (not (OUTPUT/"protocol.json").exists() or read_json(OUTPUT/"protocol.json")!=plan):
        raise ValueError("Resume requires identical saved protocol")
    if runtime()!=plan["runtime"]:
        raise ValueError("Runtime changed from frozen plan")
    if plan["device"]=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU fallback")
    device = torch.device(plan["device"])
    check_sources(plan)
    OUTPUT.mkdir(parents=True,exist_ok=True); write_once(OUTPUT/"protocol.json",plan)
    if phase=="baseline":
        for job in plan["jobs"]:
            key = unit_key(job,"uq",job["initial_indices"])
            folder = OUTPUT/job["job_id"]/"uq_n256"
            if not (folder/"result.json").exists() or validate_unit(folder,read_json(folder/"result.json"),key)["status"]!="completed":
                raise ValueError("Run all initial_uq jobs first; no baseline training started")
    cache,initial_results,failed = {},[],[]
    for job in plan["jobs"]:
        check_sources(plan)
        if job["dataset"] not in cache:
            cache[job["dataset"]] = read_arrays(ROOT/job["dataset"])
        data = cache[job["dataset"]]
        ids = np.asarray(job["initial_indices"],dtype=np.int64)
        parent = None
        for number in (1,2,3):
            folder = OUTPUT/job["job_id"]/f"uq_n{len(ids)}"
            key = unit_key(job,"uq",ids)
            uq = unit(folder,key,lambda attempt:execute_uq(job,plan,data,ids,parent,device,attempt))
            validate_semantics(job,plan,data,folder,uq)
            if number==1:
                initial_results.append(dict(job_id=job["job_id"],status=uq["status"],
                    train_last=uq["payload"].get("training",{}).get("history",[{}])[-1],
                    validation_monitor_only=uq["payload"].get("validation_monitor_only")))
            if uq["status"]!="completed":
                failed.append(job["job_id"]); break
            if parent is not None and uq["payload"]["training"]["start_state_sha256"]!=parent[1]["payload"]["training"]["end_state_sha256"]:
                raise ValueError("Saved UQ round does not inherit its actual parent")
            if phase=="initial_uq":
                break
            qfolder = OUTPUT/job["job_id"]/f"query_{number:02d}"
            qkey = unit_key(job,"query",ids,number)
            qr = unit(qfolder,qkey,lambda attempt:execute_query(job,plan,data,ids,folder,uq,number,device,attempt))
            validate_semantics(job,plan,data,qfolder,qr)
            if qr["status"]!="completed":
                failed.append(job["job_id"]); break
            if qr["payload"]["uq_state_sha256"]!=uq["payload"]["training"]["end_state_sha256"]:
                raise ValueError("Query did not use the current UQ last state")
            parent = folder,uq,ids.copy()
            ids = np.asarray(qr["payload"]["selected_indices"],dtype=np.int64)
            if len(ids) in BUDGETS:
                ff = OUTPUT/job["job_id"]/f"final_b{len(ids)}"
                final = unit(ff,unit_key(job,"final",ids),lambda attempt:execute_final(job,plan,data,ids,device,attempt))
                validate_semantics(job,plan,data,ff,final)
                if final["status"]!="completed":
                    failed.append(job["job_id"])
                    # Acquisition can still continue; retain the failed final.
    check_sources(plan)
    if phase=="initial_uq":
        write_once(OUTPUT/"initial_uq_audit.json",dict(expected=len(plan["jobs"]),completed=sum(r["status"]=="completed" for r in initial_results),
            results=initial_results,used_test_arrays=False,used_validation_for_training=False,
            qualifications="Numerical completion is not a certificate of training sufficiency/calibration; inspect histories before baseline phase."))
    else:
        summarize(plan,OUTPUT)
        completed_finals = sum(read_json(p)["status"]=="completed" for p in OUTPUT.glob("*/final_b*/result.json"))
        write_once(OUTPUT/"baseline_audit.json",dict(expected_trajectories=len(plan["jobs"]),failed_jobs=sorted(set(failed)),
            expected_final_cells=len(plan["jobs"])*len(BUDGETS),completed_final_cells=completed_finals,
            label_unions_by_physical_dataset=label_unions(plan,OUTPUT),
            original_sources_unchanged=True,interpretation=plan["semantics"]["interpretation"]))
    print(f"Finished phase {phase}; failed jobs={len(set(failed))}; outputs={OUTPUT}",flush=True)
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--phase",choices=("initial_uq","baseline"),default="initial_uq")
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--plan",type=Path)
    parser.add_argument("--save_plan",type=Path)
    args = parser.parse_args()
    if (args.run and (not args.plan or args.save_plan)) or (args.resume and not args.run):
        parser.error("--run requires --plan; --resume requires --run; save plan before running")
    plan = build_plan(args.device)
    if args.plan:
        args.plan.resolve().relative_to((ROOT/"tailrisk_al").resolve())
        if read_json(args.plan)!=plan:
            raise ValueError("Code/data/runtime changed; do not regenerate plan after outcomes")
    if args.save_plan:
        args.save_plan.resolve().relative_to((ROOT/"tailrisk_al").resolve())
        args.save_plan.parent.mkdir(parents=True,exist_ok=True); write_once(args.save_plan,plan)
    print(json.dumps(dict(preflight="passed",source_files=len(plan["source_sha256"]),cost=plan["cost"],
                         formal_training_started=False),indent=2),flush=True)
    if args.run:
        run(plan,args.phase,args.resume)
    else:
        print("Preflight only; no training,model inference,test-array reads or run-directory creation.")


if __name__=="__main__":
    main()
