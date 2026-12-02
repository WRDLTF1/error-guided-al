"""One-factor regional-risk allocation control; expensive training is user-run.

Only w_k=p_k*R_k becomes w_k=p_k in the SAME current-batch allocator.
Actual predicted candidate risks still enter the unchanged coverage selector.
This is not target_mass_random, and not a new proposed method or tuning gate.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from tailrisk_al.acquisition import AcquisitionConfig, allocate_static_tail_budget
from tailrisk_al.analyze_component_ablations import audit_job, load_json, reference_path
from tailrisk_al.run_component_ablations import build_jobs as component_jobs, command_for

METHOD = "residual_tail_static_mass_only"
ROOT = Path("tailrisk_al/runs/allocation_control_budget1024")


def build_jobs():
    return [replace(j, name=f"{j.pde}_seed{j.seed}_mass_only", method=METHOD)
            for j in component_jobs() if j.method == "residual_tail_static_no_diversity"]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalized_acquisition(config):
    return {**AcquisitionConfig().to_dict(), **config}


def check_reference(job):
    path = reference_path(job.pde, job.seed)
    result = load_json(path)
    protocol = load_json(path.parents[2] / "protocol.json")
    assert result["method"] == "residual_tail_static_allocation"
    assert result["seed"] == job.seed and result["budget"] == 1024
    assert Path(protocol["data"]).resolve() == Path(job.data).resolve()
    assert protocol["initial_n"] == protocol["query_size"] == 256
    initial = np.sort(np.random.default_rng(job.seed).choice(10000, 256, replace=False))
    assert np.array_equal(initial, protocol["initial_indices"])
    assert normalized_acquisition(protocol["acquisition_config"]) == AcquisitionConfig().to_dict()
    for key, epochs in (("probe_config", 150), ("final_config", 400)):
        c = protocol[key]
        assert c["epochs"] == epochs and c["batch_size"] == 64
        assert c["width"] == 128 and c["depth"] == 3 and c["latent_dim"] == 64
        assert c["learning_rate"] == 0.001 and c["weight_decay"] == 1e-6
        assert c.get("architecture", "deeponet") == "deeponet"
        assert c["eval_every"] == (150 if key == "probe_config" else job.eval_every)
        assert c["log_every"] == (50 if key == "probe_config" else job.eval_every)
    assert protocol["final_config"]["eval_every"] == job.eval_every
    assert (path.parent / "model.pt").is_file()
    return path, protocol


def validate_complete(root, job):
    """Reject a stale/incorrect complete result instead of silently skipping it."""
    result, reference = audit_job(root, job, expected_allocator="static_mass_only")
    _, ref = check_reference(job)
    protocol = load_json(root / job.name / "protocol.json")
    for key in ("probe_config", "final_config"):
        assert protocol[key] == ref[key], f"Training config mismatch: {job.name}/{key}"
    assert normalized_acquisition(protocol["acquisition_config"]) == AcquisitionConfig().to_dict()
    assert protocol["methods"] == [METHOD] and protocol["seed"] == job.seed
    with np.load(root / job.name / "region_partition.npz") as part:
        for round_id in (1, 2, 3):
            base = root / job.name / METHOD / f"round_{round_id:02d}"
            payload = load_json(base.with_suffix(".json"))
            d = payload["diagnostics"]
            assert d["target_mass_mode"] == "deployment"
            with np.load(str(base) + "_acquisition.npz") as trace:
                candidates = trace["candidate_indices"]
                labels = trace["candidate_clusters"]
                assert np.array_equal(labels, part["train_clusters"][candidates])
                assert np.array_equal(np.sort(np.concatenate([
                    trace["labeled_indices"], candidates])), np.arange(10000))
                assert np.isfinite(trace["predicted_candidate_risk"]).all()
                quotas = allocate_static_tail_budget(
                    labels, np.ones(10), part["target_mass"], 256, AcquisitionConfig())
                assert np.array_equal(quotas, d["quotas"])
                counts = np.bincount(part["train_clusters"][trace["selected_indices"]], minlength=10)
                assert np.array_equal(counts, quotas)
    return result, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=ROOT)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--validate_only", action="store_true")
    parser.add_argument("--restart_incomplete", action="store_true",
                        help="Preserve an incomplete job in a timestamped sibling, then restart it.")
    args = parser.parse_args()
    root = args.output_dir
    jobs = build_jobs()
    records = []
    hashes = {}
    for job in jobs:
        path, _ = check_reference(job)
        if job.data not in hashes:
            hashes[job.data] = digest(job.data)
        records.append({**asdict(job), "reference": str(path),
                        "reference_sha256": digest(path),
                        "reference_protocol_sha256": digest(path.parents[2] / "protocol.json"),
                        "partition_sha256": digest(path.parents[2] / "region_partition.npz"),
                        "data_sha256": hashes[job.data]})
    manifest = {
        "version": 1, "method": METHOD, "budget": 1024, "jobs": records,
        "intervention": "Only allocation R_k becomes 1; keep candidate risk and coverage unchanged",
        "primary_metric": "relative_l2_cvar90", "secondary_metric": "relative_l2",
        "reporting": "All 12 paired cells and PDE means; 100*(control/full-1), positive=worse. No tuning or gate.",
        "scope": "Conditional allocation-policy effect at 1024; no all-budget/profile guarantee",
    }
    manifest_path = root / "allocation_control_manifest.json"
    if manifest_path.exists() and load_json(manifest_path) != manifest:
        raise ValueError("Manifest/source changed; refuse to mix protocols or overwrite evidence")
    if not args.dry_run and not args.validate_only:
        root.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    complete = []
    for job in jobs:
        result_path = root / job.name / METHOD / "budget_1024/result.json"
        if result_path.exists() and (result_path.parent / "model.pt").exists():
            complete.append(job.name)
            validate_complete(root, job)
    print(f"Allocation control: 12 trajectories, complete={len(complete)}, pending={12-len(complete)}")
    if args.validate_only:
        if len(complete) != 12:
            raise RuntimeError("Suite incomplete; no training started")
        return
    for job in jobs:
        if job.name in complete:
            continue
        command = command_for(root, job, args.device)
        print(subprocess.list2cmdline(command), flush=True)
        if args.dry_run:
            continue
        job_root = root / job.name
        if job_root.exists() and any(job_root.iterdir()):
            if not args.restart_incomplete:
                raise RuntimeError(f"Incomplete {job_root}; use --restart_incomplete to preserve and restart")
            # Both source and destination are explicit children of this suite root.
            if job_root.resolve().parent != root.resolve() or job_root.is_symlink():
                raise ValueError("Unsafe incomplete-job path")
            archive = job_root.with_name(job.name + ".incomplete_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            job_root.rename(archive)
            print(f"Preserved incomplete job: {archive}", flush=True)
        subprocess.run(command, check=True)
        validate_complete(root, job)
    print("Dry run complete; no training started." if args.dry_run
          else f"Saved allocation control: {root}")


if __name__ == "__main__":
    main()
