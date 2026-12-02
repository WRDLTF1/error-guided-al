"""Prepare frozen FNO quota controls and high-budget continuations; --run only."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import mean, stdev
import time
import traceback

import numpy as np

from tailrisk_al import run_fno_acquisition as original
from tailrisk_al.run_small_fit_diagnostic import ROOT, read_json, sha256, write_once, check_sources
from tailrisk_al.run_burgers import json_ready

OLD = Path("tailrisk_al/runs/fno_acquisition_medium")
REPORT = ROOT / "tailrisk_al/reports/fno_evidence_extension_v1"
OUTPUTS = dict(allocation_control=ROOT / "tailrisk_al/runs/fno_mass_only_v1",
               high_budget=ROOT / "tailrisk_al/runs/fno_high_budget_v1")
STATIC = "residual_tail_static_allocation"
MASS = "residual_tail_static_mass_only"
METRICS = ("relative_l2", "relative_l2_cvar90", "relative_l2_q95", "rmse", "sample_rmse_q95")
PROBES = dict(random=0, target_mass_random=0, coreset_latent=1,
              lcmd_latent=1, ensemble_uncertainty=3,
              residual_tail_static_allocation=3, residual_tail_static_mass_only=3)


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def digest_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def digest_plan(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode("utf-8")).hexdigest()


def save_once(path, payload):
    write_once(Path(path), json_ready(payload))


def runtime():
    import torch, scipy, sklearn
    return dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                cuda=torch.version.cuda, scipy=scipy.__version__, sklearn=sklearn.__version__,
                OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"),
                LOKY_MAX_CPU_COUNT=os.environ.get("LOKY_MAX_CPU_COUNT"))


def initial_indices(job):
    return np.sort(np.random.default_rng(job["seed"]).choice(job["pool_size"], 256, replace=False)).astype(np.int64)


def old_round_paths(job):
    return [original.stage_path(OLD, job, 512) / job["method"] / "round_01.json"] + [
        original.stage_path(OLD, job, 1024) / job["method"] / f"round_{n:02d}.json" for n in (2, 3)]


def replay_random(initial, paths, pool_size, seed):
    """Verify complete history across directories, returning the exact next RNG."""
    rng = np.random.default_rng(int(seed) + 7919)
    selected = np.asarray(initial, dtype=np.int64).copy()
    for number, path in enumerate(paths, 1):
        row = read_json(path)
        if row["round"] != number or row["before_n"] != len(selected):
            raise ValueError(f"Missing or reordered Random prefix: {path}")
        candidates = np.setdiff1d(np.arange(pool_size), selected, assume_unique=False)
        added = np.sort(rng.choice(candidates, size=256, replace=False)).astype(np.int64)
        np.testing.assert_array_equal(added, row["added_indices"])
        selected = np.sort(np.r_[selected, added])
        np.testing.assert_array_equal(selected, row["selected_indices"])
    return selected, rng


def partition_from_inputs(job):
    """Preflight uses observable inputs only; no PDE output/test array access."""
    from tailrisk_al.acquisition import AcquisitionConfig, fit_region_partition
    with np.load(ROOT / job["data"], allow_pickle=False) as arrays:
        train_a = arrays["train_a"].astype(np.float32)
        val_a = arrays["val_a"].astype(np.float32)
    part = fit_region_partition(train_a, val_a, AcquisitionConfig(), job["seed"],
                                field_dim=int(np.prod(job["field_shape"])) * job["field_channels"],
                                field_shape=tuple(job["field_shape"]), field_channels=job["field_channels"])
    source = {**job, "method": STATIC}
    path = original.stage_path(OLD, source, 512) / "region_partition.npz"
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(part.train_clusters, saved["train_clusters"])
        np.testing.assert_array_equal(part.target_mass, saved["target_mass"])
        np.testing.assert_allclose(part.scaler.mean_, saved["scaler_mean"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(part.scaler.scale_, saved["scaler_scale"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(part.kmeans.cluster_centers_, saved["centers"], rtol=1e-5, atol=1e-6)
    return part


def stage_folder(job):
    return OUTPUTS[job["suite"]] / job["pde"] / f"seed{job['seed']}" / job["method"] / f"budget_{job['budget']}"


def old_result(job, budget=1024):
    spec = {**job, "method": job.get("source_method", job["method"])}
    return original.stage_path(OLD, spec, budget) / spec["method"] / f"budget_{budget}/result.json"


def build_plan(device="cuda"):
    if Path.cwd().resolve() != ROOT:
        raise ValueError("Run from the project root")
    if any(os.environ.get(k) != "1" for k in ("OMP_NUM_THREADS", "LOKY_MAX_CPU_COUNT")):
        raise ValueError("Set OMP_NUM_THREADS=1 and LOKY_MAX_CPU_COUNT=1 before starting Python")
    manifest = read_json(OLD / "protocol.json")
    specs = manifest["jobs"]
    assert len(specs) == 72 and manifest["budgets"] == [512, 1024]
    assert {(s["pde"], s["seed"], s["method"]) for s in specs} == {
        (p, s, m) for p in original.PDES for s in original.SEEDS for m in original.METHODS}
    jobs, designs, hashes = [], [], {}
    for spec in specs:
        for budget in (512, 1024):
            if not original.validate_stage(OLD, spec, budget):
                raise ValueError(f"Incomplete original FNO source: {spec}/{budget}")
        if spec["data"] not in hashes:
            hashes[spec["data"]] = sha256(ROOT / spec["data"])
        assert hashes[spec["data"]] == spec["data_sha256"]
        if spec["method"] == STATIC:
            part = partition_from_inputs(spec)
            designs.append(dict(pde=spec["pde"], seed=spec["seed"], data=spec["data"],
                                train_features_sha256=digest_array(part.train_features),
                                target_mass=part.target_mass.tolist(),
                                partition_source=relative(original.stage_path(OLD, spec, 512) / "region_partition.npz")))
            jobs.append({**spec, "suite": "allocation_control", "source_method": STATIC,
                         "method": MASS, "budget": 1024, "start_budget": 256})
        if spec["method"] == "random":
            selected, _ = replay_random(initial_indices(spec), old_round_paths(spec), spec["pool_size"], spec["seed"])
            np.testing.assert_array_equal(selected, read_json(old_result(spec))["selected_indices"])
    # Budget-major order: every 2048 stage precedes every 4096 stage.
    for budget, start in ((2048, 1024), (4096, 2048)):
        jobs.extend({**s, "suite": "high_budget", "source_method": s["method"],
                     "budget": budget, "start_budget": start} for s in specs)
    sources = {p for p in OLD.rglob("*") if p.is_file()}
    sources.update(ROOT / p for p in hashes)
    codes = ["run_fno_evidence_extension.py", "run_fno_acquisition.py", "run_fno_transfer.py",
             "run_burgers.py", "run_cns.py", "model.py", "fno_model.py", "fno_acquisition_model.py",
             "acquisition.py", "burgers_data.py", "cns_data.py", "run_small_fit_diagnostic.py"]
    sources.update(ROOT / "tailrisk_al" / p for p in codes)
    sources.update((ROOT / "tailrisk_al/tests/test_fno_evidence_extension.py", REPORT / "README_CN.md"))
    return dict(kind="fixed_protocol_fno_evidence_extension", version=1, device=device, runtime=runtime(),
                jobs=jobs, designs=designs, original_root=relative(OLD),
                output_roots={k: relative(v) for k, v in OUTPUTS.items()},
                frozen_budgets=[1024, 2048, 4096], initial_n=256, query_size=256,
                primary_metrics=["relative_l2", "relative_l2_cvar90"], secondary_metrics=list(METRICS[2:]),
                checkpoint_rule="original minimum validation mean relative-L2, every20 plus first/final epoch",
                cost=dict(allocation_control=dict(trajectories=12, final_fits=12, probe_fits=108, query_rounds=36),
                          high_budget_2048=dict(trajectories=72, final_fits=72, probe_fits=384, query_rounds=288),
                          high_budget_4096_increment=dict(trajectories=72, final_fits=72, probe_fits=768, query_rounds=576)),
                label_accounting=dict(validation_per_dataset=1000, test_per_dataset=1000,
                                      training_budget_includes_initial=True,
                                      learning_labels_by_budget={"1024": 2024, "2048": 3048, "4096": 5096},
                                      new_pde_solves=0, pool_outputs_precomputed=True,
                                      oracle="Original post-query oracle diagnostics preserved; diagnostic accesses are not query decisions or an online label-saving claim",
                                      datasets="CE/Darcy/CNS each shared across method seeds; Burgers has three original datasets; count unions by data path"),
                qualifications=["Both high budgets and all tasks/methods/seeds fixed before new outcomes; stage gates only correctness/resources.",
                                "Original static mass-only, no cumulative-count correction, new loss, pool or architecture change.",
                                "Validation reused for checkpoint selection; existing test already inspected, not pristine independent confirmation.",
                                "Final models train from scratch; only selected input IDs continue, never probe/final weights.",
                                "Original CNS context/normalization and unresolved R2 provenance disclosure unchanged.",
                                "All attempts/negative results retained. Source/runtime mismatch refuses mixing."],
                code_sha256={relative(ROOT / "tailrisk_al" / p): sha256(ROOT / "tailrisk_al" / p) for p in codes},
                source_sha256={relative(p): sha256(p) for p in sorted(sources)})


def query_batch(job, number, data, selected, partition, mu, sigma, probe, rng, device):
    """Call the same six original selectors, with exactly their original seeds."""
    from tailrisk_al import acquisition as core
    method, seed = job["method"], job["seed"] + 10000 * number
    config = core.AcquisitionConfig()
    if method == "random":
        candidates = np.setdiff1d(np.arange(job["pool_size"]), selected, assume_unique=False)
        added = np.sort(rng.choice(candidates, size=256, replace=False)).astype(np.int64)
        return added, dict(kind="uniform_random"), None
    if method == "target_mass_random":
        return core.target_mass_random_batch(job["pool_size"], selected, partition, 256, config, seed=seed)
    args = (data.train_a, data.train_u, data.x, selected, mu, sigma, 256, probe)
    if method in ("coreset_latent", "lcmd_latent"):
        fn = core.coreset_latent_batch if method == "coreset_latent" else core.lcmd_latent_batch
        return fn(*args, seed=seed, device=device)
    if method == "ensemble_uncertainty":
        return core.ensemble_uncertainty_batch(*args, config, seed=seed, device=device)
    if method in (STATIC, MASS):
        return core.residual_tail_batch(data.train_a, data.train_u, data.x, selected, partition,
                                       mu, sigma, 256, probe, config, seed=seed, device=device,
                                       run_oracle_diagnostics=True, within_selector="risk_weighted_coverage",
                                       risk_signal="residual_predictor", target_mass_mode="deployment",
                                       allocator="static_mass_only" if method == MASS else "static_risk_mass")
    raise ValueError(f"Unsupported method: {method}")


def prefix(job, plan):
    if job["start_budget"] == 256:
        return initial_indices(job), [], None
    source_spec = {**job, "method": job["source_method"]}
    paths = list(old_round_paths(source_spec))
    if job["start_budget"] == 1024:
        path = old_result(job)
    else:
        parent = {**job, "budget": 2048, "start_budget": 1024}
        parent_result, parent_attempt = validate_stage(parent, plan)
        path = parent_attempt / job["method"] / "budget_2048/result.json"
        paths += [parent_attempt / job["method"] / f"round_{n:02d}.json" for n in range(4, 8)]
        assert parent_result["budget"] == 2048
    return np.asarray(read_json(path)["selected_indices"], dtype=np.int64), paths, path


def execute_stage(job, plan, attempt, data, partition, device):
    from tailrisk_al.run_burgers import evaluate_budget
    start = time.perf_counter()
    selected, paths, parent_path = prefix(job, plan)
    rng = np.random.default_rng(job["seed"] + 7919)
    if job["method"] == "random":
        replayed, rng = replay_random(initial_indices(job), paths, job["pool_size"], job["seed"])
        np.testing.assert_array_equal(replayed, selected)
    probe, final = original.configs(job, Path(relative(attempt)))
    source_proto = read_json(old_result(job).parents[2] / "protocol.json")
    proto = {**source_proto, "methods": [job["method"]], "budgets": [job["budget"]],
             "probe_config": original.canonical(probe.to_dict()), "final_config": original.canonical(final.to_dict()),
             "device": str(device), "start_budget": job["start_budget"],
             "starting_indices_sha256": digest_array(selected.astype("<i8")),
             "parent_result": relative(parent_path) if parent_path else None,
             "parent_result_sha256": sha256(parent_path) if parent_path else None,
             "rng_prefix_sources": [relative(p) for p in paths], "plan_sha256": digest_plan(plan)}
    save_once(attempt / "protocol.json", proto)
    np.savez_compressed(attempt / "region_partition.npz", centers=partition.kmeans.cluster_centers_,
                        scaler_mean=partition.scaler.mean_, scaler_scale=partition.scaler.scale_,
                        train_clusters=partition.train_clusters, target_mass=partition.target_mass)
    mu = data.train_a.mean(axis=0, keepdims=True).astype(np.float32)
    sigma = np.maximum(data.train_a.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    method_dir = attempt / job["method"]; method_dir.mkdir()
    last = (job["budget"] - 256) // 256
    for number in range((job["start_budget"] - 256) // 256 + 1, last + 1):
        print(f"{job['pde']}/seed{job['seed']}/{job['method']}: round{number}, N={len(selected)}", flush=True)
        tick = time.perf_counter()
        added, diagnostics, trace = query_batch(job, number, data, selected, partition, mu, sigma, probe, rng, device)
        assert len(added) == len(np.unique(added)) == 256 and not np.intersect1d(selected, added).size
        assert added.min() >= 0 and added.max() < job["pool_size"]
        diagnostics.update(elapsed_seconds=time.perf_counter() - tick, acquisition_architecture="fno")
        if job["method"] in ("coreset_latent", "lcmd_latent"):
            diagnostics["feature_rule"] = probe.feature_rule
        before = len(selected); selected = np.sort(np.r_[selected, added]).astype(np.int64)
        save_once(method_dir / f"round_{number:02d}.json", dict(method=job["method"], round=number,
                  before_n=before, after_n=len(selected), added_indices=added, selected_indices=selected,
                  added_regime_counts=np.bincount(data.train_regime[added], minlength=5),
                  selected_regime_counts=np.bincount(data.train_regime[selected], minlength=5), diagnostics=diagnostics))
        if trace is not None:
            np.savez_compressed(method_dir / f"round_{number:02d}_acquisition.npz", **trace)
    result = evaluate_budget(job["method"], job["budget"], selected, data, mu, sigma,
                             final, job["seed"], device, attempt)
    save_once(attempt / "execution.json", dict(job=job, elapsed_seconds=time.perf_counter() - start,
              random_rng_state=rng.bit_generator.state if job["method"] == "random" else None,
              final_weights_from_scratch=True))
    return result


def validate_stage(job, plan, attempt=None, check_hashes=True, completion=None):
    folder = stage_folder(job)
    if attempt is None:
        completion = read_json(folder / "completed.json")
        attempt = folder / completion["attempt"]
        assert attempt.parent.resolve() == folder.resolve() and not attempt.is_symlink()
        assert read_json(attempt / "completion.json") == completion
    elif completion is None:
        completion = read_json(attempt / "completion.json")
    assert completion["job"] == job and completion["plan_sha256"] == digest_plan(plan)
    if check_hashes:
        for name, expected in completion["artifacts_sha256"].items():
            path = attempt / name
            assert path.resolve().is_relative_to(attempt.resolve()) and sha256(path) == expected
    probe, final = original.configs(job, Path(relative(attempt)))
    proto = read_json(attempt / "protocol.json")
    assert proto["plan_sha256"] == digest_plan(plan) and proto["device"] == plan["device"]
    assert proto["probe_config"] == original.canonical(probe.to_dict())
    assert proto["final_config"] == original.canonical(final.to_dict())
    assert proto["acquisition_config"] == original.AcquisitionConfig().to_dict()
    selected, paths, parent_path = prefix(job, plan)
    assert proto["starting_indices_sha256"] == digest_array(selected.astype("<i8"))
    assert proto["parent_result_sha256"] == (sha256(parent_path) if parent_path else None)
    assert proto["rng_prefix_sources"] == [relative(p) for p in paths]
    rng = None
    if job["method"] == "random":
        replayed, rng = replay_random(initial_indices(job), paths, job["pool_size"], job["seed"])
        np.testing.assert_array_equal(replayed, selected)
    audits = [read_json(p) for p in (attempt / "probe_audits").glob("seed*.json")]
    nrounds = (job["budget"] - job["start_budget"]) // 256
    assert len(audits) == PROBES[job["method"]] * nrounds
    with np.load(attempt / "region_partition.npz") as part:
        train_clusters, mass = part["train_clusters"], part["target_mass"]
    design = next(d for d in plan["designs"] if d["pde"] == job["pde"] and d["seed"] == job["seed"])
    with np.load(ROOT / design["partition_source"]) as saved:
        np.testing.assert_array_equal(train_clusters, saved["train_clusters"])
        np.testing.assert_array_equal(mass, saved["target_mass"])
    for number in range((job["start_budget"]-256)//256+1, (job["budget"]-256)//256+1):
        path = attempt / job["method"] / f"round_{number:02d}.json"
        row = read_json(path); added = np.asarray(row["added_indices"], dtype=np.int64)
        assert row["method"] == job["method"] and row["round"] == number and row["before_n"] == len(selected)
        assert len(added) == len(np.unique(added)) == 256 and not np.intersect1d(selected, added).size
        assert added.min() >= 0 and added.max() < job["pool_size"]
        assert row["diagnostics"]["acquisition_architecture"] == "fno"
        if rng is not None:
            candidates = np.setdiff1d(np.arange(job["pool_size"]), selected)
            np.testing.assert_array_equal(added, np.sort(rng.choice(candidates, size=256, replace=False)))
        else:
            with np.load(path.with_name(path.stem + "_acquisition.npz")) as trace:
                np.testing.assert_array_equal(trace["labeled_indices"], selected)
                np.testing.assert_array_equal(np.sort(trace["selected_indices"]), added)
                np.testing.assert_array_equal(np.sort(np.r_[selected, trace["candidate_indices"]]), np.arange(job["pool_size"]))
                for fold in range(PROBES[job["method"]]):
                    seed = job["seed"] + 10000*number + (1009*(fold+1) if PROBES[job["method"]] == 3 else 1409)
                    matches = [a for a in audits if a["seed"] == seed]
                    assert len(matches) == 1
                    audit = matches[0]
                    trained = selected[trace["fold_ids"] != fold] if PROBES[job["method"]] == 3 else selected
                    np.testing.assert_array_equal(audit["train_indices"], trained)
                    assert audit["config"] == original.canonical(probe.to_dict())
                    assert audit["architecture"] == "fno" and audit["checkpoint_rule"] == "last_epoch"
                    assert [r["epoch"] for r in audit["history"]] == list(range(1, 151))
                if job["method"] in (STATIC, MASS, "target_mass_random"):
                    from tailrisk_al.acquisition import allocate_static_tail_budget, allocate_target_mass_budget, AcquisitionConfig
                    labels = train_clusters[trace["candidate_indices"]]
                    np.testing.assert_array_equal(labels, trace["candidate_clusters"])
                    counts = np.bincount(train_clusters[selected], minlength=10)
                    diag = row["diagnostics"]
                    if job["method"] == "target_mass_random":
                        quotas = allocate_target_mass_budget(labels, counts, mass, 256, AcquisitionConfig())
                    else:
                        assert diag["allocator"] == ("static_mass_only" if job["method"] == MASS else "static_risk_mass")
                        assert diag["within_selector"] == "risk_weighted_coverage" and diag["risk_signal"] == "residual_predictor"
                        risk = np.ones(10) if job["method"] == MASS else np.asarray(diag["region_risk"])
                        quotas = allocate_static_tail_budget(labels, risk, mass, 256, AcquisitionConfig())
                    np.testing.assert_array_equal(quotas, diag["quotas"])
                    np.testing.assert_array_equal(np.bincount(train_clusters[added], minlength=10), quotas)
        selected = np.sort(np.r_[selected, added])
        assert row["after_n"] == len(selected)
        np.testing.assert_array_equal(selected, row["selected_indices"])
    result = read_json(attempt / job["method"] / f"budget_{job['budget']}/result.json")
    assert (result["method"], result["seed"], result["budget"]) == (job["method"], job["seed"], job["budget"])
    np.testing.assert_array_equal(selected, result["selected_indices"])
    training = result["training"]
    assert training["config"] == original.canonical(final.to_dict())
    assert training["seed"] == job["seed"] + 13*job["budget"]
    assert [r["epoch"] for r in training["history"]] == list(range(1, final.epochs+1))
    evaluated = [r for r in training["history"] if "val_relative_l2" in r]
    assert [r["epoch"] for r in evaluated] == [1] + list(range(20, final.epochs+1, 20))
    assert training["best_epoch"] == min(evaluated, key=lambda r: r["val_relative_l2"])["epoch"]
    for split in ("validation", "test"):
        assert np.isfinite([result[split][m] for m in METRICS]).all()
    if rng is not None:
        assert rng.bit_generator.state == read_json(attempt / "execution.json")["random_rng_state"]
    return result, attempt


def write_csv(path, rows):
    import csv, io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    content = stream.getvalue().encode("utf-8")
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Refusing to overwrite {path}")
    else:
        with path.open("xb") as handle:
            handle.write(content)


def comparisons(plan, suite, max_budget):
    root = OUTPUTS[suite]
    budgets = [1024] if suite == "allocation_control" else [b for b in (2048, 4096) if b <= max_budget]
    for budget in budgets:
        jobs = [j for j in plan["jobs"] if j["suite"] == suite and j["budget"] == budget]
        results = {(j["pde"], j["seed"], j["method"]): validate_stage(j, plan)[0] for j in jobs}
        rows, unions = [], {}
        for pde in original.PDES:
            for seed in original.SEEDS:
                job = next(j for j in jobs if j["pde"] == pde and j["seed"] == seed)
                if suite == "allocation_control":
                    ours = read_json(old_result(job)); bases = [(MASS, results[pde, seed, MASS])]
                else:
                    ours = results[pde, seed, STATIC]
                    bases = [(m, results[pde, seed, m]) for m in original.METHODS if m != STATIC]
                for name, baseline in bases:
                    for split in ("validation", "test"):
                        for metric in METRICS:
                            a, b = ours[split][metric], baseline[split][metric]
                            rows.append(dict(pde=pde, seed=seed, budget=budget, baseline=name, split=split,
                                             metric=metric, ours=a, baseline_value=b, gain_percent=100*(1-a/b)))
                union = unions.setdefault(job["data"], set())
                for _, baseline in bases:
                    union.update(baseline["selected_indices"])
                union.update(ours["selected_indices"])
        summaries = []
        for key in sorted({(r["pde"],r["baseline"],r["split"],r["metric"]) for r in rows}):
            group = [r for r in rows if (r["pde"],r["baseline"],r["split"],r["metric"]) == key]
            gains = [r["gain_percent"] for r in group]
            summaries.append(dict(pde=key[0], baseline=key[1], split=key[2], metric=key[3], budget=budget,
                                  pairs=3, gain_percent_mean=mean(gains), gain_percent_sd=stdev(gains),
                                  wins=sum(g > 0 for g in gains), ours_mean=mean(r["ours"] for r in group),
                                  baseline_mean=mean(r["baseline_value"] for r in group)))
        write_csv(root / f"paired_budget_{budget}.csv", rows)
        write_csv(root / f"summary_budget_{budget}.csv", summaries)
        save_once(root / f"audit_budget_{budget}.json", dict(suite=suite, budget=budget,
                  completed_final_models=len(jobs), pairs=len(rows), summaries=len(summaries),
                  learning_labels_per_arm=budget+1000, test_labels_per_dataset=1000,
                  comparison_training_label_union_by_dataset={p: len(v) for p,v in unions.items()},
                  note="Same dataset shared by some method seeds; budgets correlated. Full policy vs baselines is not an allocation-component decomposition."))


def check_code(plan):
    for path, expected in plan["code_sha256"].items():
        if sha256(ROOT/path) != expected:
            raise ValueError(f"Frozen implementation changed: {path}")


def run(plan, suite, max_budget, resume=False):
    import torch
    check_sources(plan)
    if runtime() != plan["runtime"]:
        raise ValueError("Runtime differs from frozen plan")
    if plan["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    root = OUTPUTS[suite]
    if root.is_symlink() or not root.resolve().is_relative_to((ROOT / "tailrisk_al/runs").resolve()):
        raise ValueError("Output root must be an ordinary directory inside tailrisk_al/runs")
    if root.exists() and any(root.iterdir()) and not resume:
        raise ValueError("Output exists; use --resume to verify/skip complete stages and preserve incomplete attempts")
    root.mkdir(parents=True, exist_ok=True)
    save_once(root / "protocol.json", plan)
    jobs = [j for j in plan["jobs"] if j["suite"] == suite and j["budget"] <= max_budget]
    data_cache, partition_cache = {}, {}
    for job in jobs:
        check_code(plan)
        folder = stage_folder(job)
        assert folder.resolve().is_relative_to(root.resolve()) and not folder.is_symlink()
        if (folder / "completed.json").exists():
            validate_stage(job, plan)
            print(f"Verified complete, skipped: {folder}", flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        save_once(folder / "job.json", job)
        recovered = False
        for attempt in sorted(folder.glob("attempt_*")):
            if (attempt / "completion.json").exists():
                validate_stage(job, plan, attempt)
                save_once(folder / "completed.json", read_json(attempt / "completion.json"))
                recovered = True
                break
        if recovered:
            continue
        if job["data"] not in data_cache:
            assert sha256(ROOT/job["data"]) == job["data_sha256"]
            data_cache[job["data"]] = (original.load_cns_dataset if job["pde"] == "cns" else original.load_dataset)(job["data"])
        key = (job["pde"], job["seed"])
        if key not in partition_cache:
            part = partition_from_inputs(job)
            design = next(d for d in plan["designs"] if (d["pde"], d["seed"]) == key)
            assert digest_array(part.train_features) == design["train_features_sha256"]
            partition_cache[key] = part
        number = 1
        while (folder / f"attempt_{number:04d}").exists():
            number += 1
        attempt = folder / f"attempt_{number:04d}"; attempt.mkdir()
        save_once(attempt / "started.json", dict(job=job, runtime=runtime(), plan_sha256=digest_plan(plan)))
        try:
            execute_stage(job, plan, attempt, data_cache[job["data"]], partition_cache[key], torch.device(plan["device"]))
            completion = dict(job=job, attempt=attempt.name, plan_sha256=digest_plan(plan),
                              artifacts_sha256={p.relative_to(attempt).as_posix(): sha256(p)
                                                for p in sorted(attempt.rglob("*")) if p.is_file()})
            validate_stage(job, plan, attempt, completion=completion)
            save_once(attempt / "completion.json", completion)
            save_once(folder / "completed.json", completion)
        except BaseException:
            save_once(attempt / "failure.json", dict(job=job, traceback=traceback.format_exc()))
            raise
    check_sources(plan)
    comparisons(plan, suite, max_budget)
    print(f"Completed {suite} through {max_budget}: {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate_only", action="store_true")
    parser.add_argument("--suite", choices=tuple(OUTPUTS), default="allocation_control")
    parser.add_argument("--max_budget", choices=(2048,4096), type=int, default=2048)
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--save_plan", type=Path)
    args = parser.parse_args()
    if args.run and args.validate_only:
        parser.error("Choose --run or --validate_only")
    if args.run or args.validate_only:
        if args.plan is None or args.save_plan is not None:
            parser.error("Require --plan without --save_plan")
        plan = read_json(args.plan)
        if plan != build_plan(args.device):
            raise ValueError("Plan/source/runtime mismatch; do not overwrite or mix frozen plans")
        maximum = 1024 if args.suite == "allocation_control" else args.max_budget
        if args.validate_only:
            root = OUTPUTS[args.suite]
            assert read_json(root / "protocol.json") == plan
            for job in plan["jobs"]:
                if job["suite"] == args.suite and job["budget"] <= maximum:
                    validate_stage(job, plan)
            comparisons(plan, args.suite, maximum)
            print("Validation complete, no training.")
        else:
            run(plan, args.suite, maximum, args.resume)
    else:
        if args.plan is not None or args.resume:
            parser.error("--plan/--resume require execution or validation")
        plan = build_plan(args.device)
        if args.save_plan:
            if not args.save_plan.resolve().is_relative_to((ROOT/"tailrisk_al").resolve()):
                raise ValueError("Plan must stay inside tailrisk_al")
            args.save_plan.parent.mkdir(parents=True, exist_ok=True)
            save_once(args.save_plan, plan)
        print(json.dumps(dict(preflight="passed", training_started=False, sources=len(plan["source_sha256"]),
                              cost=plan["cost"], label_accounting=plan["label_accounting"]), indent=2))


if __name__ == "__main__":
    main()
