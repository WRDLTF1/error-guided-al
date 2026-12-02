"""补齐最终静态方法的 Burgers mild/severe；不重跑基线、不改变方法。

--dry_run 只核查数据/旧基线/分区并打印命令，不训练、不创建结果目录。
正式执行只新增 6 条轨迹，每条评估 512/1024；medium 仍复用冻结结果。
旧动态 residual_tail 的结果不会被当成 Error-Guided AL。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

# Keep K-means and child training CPU workers consistent with the frozen suite.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
from threadpoolctl import threadpool_limits

from tailrisk_al.acquisition import AcquisitionConfig, fit_region_partition
from tailrisk_al.burgers_data import load_dataset
from tailrisk_al.model import TrainConfig

METHOD = "residual_tail_static_allocation"
BASELINES = ("random", "target_mass_random", "lcmd_latent")
BUDGETS = (512, 1024)
COUNTS = {"mild": [3500, 2500, 1800, 1300, 900],
          "severe": [7000, 1500, 700, 500, 300]}
ROOT = Path("tailrisk_al/runs/imbalance_confirmation")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jobs():
    return [(profile, seed) for profile in COUNTS for seed in (42, 43, 44)]


def name(profile, seed):
    return f"burgers_{profile}_seed{seed}_static"


def dataset(profile, seed):
    return Path(f"tailrisk_al/data/burgers_{profile}_seed{seed}.npz")


def old_root(profile, seed):
    return Path(f"tailrisk_al/runs/burgers_{profile}_seed{seed}")


def command_for(root, profile, seed):
    return [sys.executable, "-m", "tailrisk_al.run_burgers",
            "--data", str(dataset(profile, seed)),
            "--output_dir", str(root / name(profile, seed)),
            "--methods", METHOD, "--architecture", "deeponet",
            "--initial_n", "256", "--query_size", "256", "--budgets", "512", "1024",
            "--clusters", "10", "--folds", "3", "--risk_quantile", "0.90",
            "--probe_epochs", "150", "--final_epochs", "400",
            "--final_eval_every", "40", "--batch_size", "64",
            "--width", "128", "--latent_dim", "64", "--seed", str(seed),
            "--device", "cuda"]


def check_protocol(protocol, data, seed):
    """Older protocols omit residual_target_mode; its unchanged default is OOF."""
    require(Path(protocol["data"]).resolve() == Path(data).resolve(), "Wrong dataset")
    require(protocol["seed"] == seed and protocol["device"] == "cuda", "Wrong seed/device")
    require(protocol["initial_n"] == protocol["query_size"] == 256, "Wrong query protocol")
    require(protocol.get("resume_dir") is None, "Expected a fresh trajectory")
    initial = np.sort(np.random.default_rng(seed).choice(10000, 256, replace=False))
    require(np.array_equal(initial, protocol["initial_indices"]), "Initial set mismatch")
    cfg = AcquisitionConfig().to_dict()
    require({**cfg, **protocol["acquisition_config"]} == cfg, "Acquisition config changed")
    for key, epochs, interval, log in (("probe_config", 150, 150, 50),
                                      ("final_config", 400, 40, 40)):
        expected = TrainConfig(epochs=epochs, eval_every=interval, log_every=log).to_dict()
        require(protocol[key] == expected, f"Training config changed: {key}")
    return initial


def check_result(path, method, seed, budget, initial):
    r = read(path)
    require((r["method"], r["seed"], r["budget"]) == (method, seed, budget),
            f"Result identity mismatch: {path}")
    selected = np.asarray(r["selected_indices"])
    require(selected.dtype.kind in "iu" and selected.shape == (budget,), "Invalid indices")
    require(len(np.unique(selected)) == budget and selected.min() >= 0 and selected.max() < 10000,
            "Invalid selected set")
    require(np.isin(initial, selected).all(), "Initial set missing from selected set")
    metrics = [r["test"][k] for k in ("relative_l2_cvar90", "relative_l2", "relative_l2_q95", "rmse")]
    require(np.isfinite(metrics).all() and np.all(np.asarray(metrics) >= 0), "Invalid metrics")
    require(path.with_name("model.pt").is_file(), f"Missing checkpoint: {path}")
    return selected


def check_history(run, method, seed, budgets):
    p = read(run / "protocol.json")
    previous = np.asarray(p["initial_indices"])
    initial = previous.copy()
    for rid, before in enumerate(range(256, max(budgets), 256), 1):
        r = read(run / method / f"round_{rid:02d}.json")
        added = np.asarray(r["added_indices"])
        after = np.asarray(r["selected_indices"])
        require((r["method"], r["round"], r["before_n"], r["after_n"])
                == (method, rid, before, before + 256), "Invalid round identity")
        require(added.shape == (256,) and added.dtype.kind in "iu" and
                len(np.unique(added)) == 256 and added.min() >= 0 and added.max() < 10000,
                "Invalid round additions")
        require(not np.isin(added, previous).any() and
                np.array_equal(np.sort(np.concatenate([previous, added])), after),
                "Invalid round history")
        if method != "random":
            with np.load(run / method / f"round_{rid:02d}_acquisition.npz") as trace:
                require(np.array_equal(np.sort(trace["selected_indices"]), np.sort(added)),
                        "JSON/NPZ selections differ")
                if method == METHOD:
                    require(np.array_equal(np.sort(trace["labeled_indices"]), previous),
                            "Trace labeled set differs")
                    require(np.array_equal(np.sort(np.concatenate([
                        trace["candidate_indices"], previous])), np.arange(10000)),
                        "Trace candidate set differs")
        if method == METHOD:
            d = r["diagnostics"]
            for key, expected in (("allocator", "static_risk_mass"),
                                  ("risk_signal", "residual_predictor"),
                                  ("residual_target_mode", "cross_fitted"),
                                  ("within_selector", "risk_weighted_coverage")):
                require(d[key] == expected, f"Wrong method component: {key}")
            require(set(d["fold_ids"]) == {0, 1, 2}, "Invalid OOF folds")
            with np.load(run / "region_partition.npz") as part:
                actual = np.bincount(part["train_clusters"][added], minlength=10)
                require(np.array_equal(actual, d["quotas"]), "Quota/selection mismatch")
        if before + 256 in budgets:
            saved = check_result(run / method / f"budget_{before+256}/result.json",
                                 method, seed, before + 256, initial)
            require(np.array_equal(saved, after), "Result/round selection mismatch")
        previous = after


def same_partition(first, second):
    with np.load(first) as a, np.load(second) as b:
        for key in ("train_clusters", "target_mass", "centers", "scaler_mean", "scaler_scale"):
            require(np.array_equal(a[key], b[key]) if key == "train_clusters"
                    else np.allclose(a[key], b[key], rtol=1e-6, atol=1e-8),
                    f"Partition mismatch: {key}")


def audit_sources():
    """Read-only preflight. Recompute only cheap input clustering, never a probe."""
    sources = set()
    for profile, seed in jobs():
        path, old = dataset(profile, seed), old_root(profile, seed)
        anchor = dataset("medium", seed)
        with np.load(path) as data, np.load(anchor) as medium:
            require(np.array_equal(np.bincount(data["train_regime"], minlength=5), COUNTS[profile]),
                    f"Wrong mixture: {path}")
            require(data["train_a"].shape == data["train_u"].shape == (10000, 128), "Wrong grid")
            for key in ("x", "val_a", "val_u", "val_regime", "test_a", "test_u", "test_regime"):
                require(np.array_equal(data[key], medium[key]), f"Anchor split mismatch: {key}")
            for key in ("val_regime", "test_regime"):
                require(np.array_equal(np.bincount(data[key], minlength=5), [200]*5), "Wrong target mixture")
        meta = read(path.with_suffix(".json"))
        require(meta["seed"] == seed and meta["imbalance"] == profile and
                meta["shared_anchor_validation_test"] and meta["nested_per_regime"], "Wrong metadata")
        protocol = read(old / "protocol.json")
        check_protocol(protocol, path, seed)
        require(set(BASELINES) <= set(protocol["methods"]), "Missing old baselines")
        for method in BASELINES:
            check_history(old, method, seed, BUDGETS)
            sources.update((old / method).glob("round_0[123]*"))
            sources.update(old / method / f"budget_{b}/result.json" for b in BUDGETS)
        # Confirm that the current feature/partition implementation matches the
        # partition used by the stored target-frequency baseline.
        data = load_dataset(path)
        with threadpool_limits(limits=1):
            part = fit_region_partition(data.train_a, data.val_a, AcquisitionConfig(), seed,
                                        field_dim=128, field_shape=(128,))
        with np.load(old / "region_partition.npz") as saved:
            require(np.array_equal(part.train_clusters, saved["train_clusters"]), "Clustering changed")
            for key, value in (("target_mass", part.target_mass), ("centers", part.kmeans.cluster_centers_),
                               ("scaler_mean", part.scaler.mean_), ("scaler_scale", part.scaler.scale_)):
                require(np.allclose(value, saved[key], rtol=1e-6, atol=1e-8), f"Changed {key}")
        sources.update([path, path.with_suffix(".json"), anchor, old / "protocol.json",
                        old / "region_partition.npz"])
        # Medium's two budget evaluations were saved in separate frozen jobs.
        for budget in BUDGETS:
            directory = (f"static_low_budget_confirmation/burgers_seed{seed}_static_b512"
                         if budget == 512 else f"burgers_medium_controlled_ablations_seed{seed}")
            run = Path("tailrisk_al/runs") / directory
            initial = check_protocol(read(run / "protocol.json"), anchor, seed)
            result = run / METHOD / f"budget_{budget}/result.json"
            check_result(result, METHOD, seed, budget, initial)
            sources.update([result, run / "protocol.json", run / "region_partition.npz"])
        print(f"Source audit passed: {profile}, seed {seed}", flush=True)
    # These snapshots lock the current audit inputs, not a historical code hash
    # (the old runs did not save one). Old model weights are checked for presence.
    sources.update(Path("tailrisk_al") / f for f in
                   ("run_burgers.py", "acquisition.py", "model.py", "burgers_data.py"))
    return {p.as_posix(): digest(p) for p in sorted(sources)}


def validate_complete(root, profile, seed):
    run = root / name(profile, seed)
    protocol = read(run / "protocol.json")
    check_protocol(protocol, dataset(profile, seed), seed)
    require(protocol["methods"] == [METHOD] and protocol["budgets"] == list(BUDGETS),
            "Wrong completed-job scope")
    same_partition(run / "region_partition.npz", old_root(profile, seed) / "region_partition.npz")
    check_history(run, METHOD, seed, BUDGETS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry_run", action="store_true")
    mode.add_argument("--validate_only", action="store_true")
    parser.add_argument("--restart_incomplete", action="store_true",
                        help="Archive incomplete new jobs, then restart; old baselines remain untouched.")
    args = parser.parse_args()
    root = args.output_dir
    # Only a new child suite under the active runs directory may be written.
    require(root.resolve().parent == Path("tailrisk_al/runs").resolve() and
            root.name.startswith("imbalance_confirmation") and not root.is_symlink(),
            "Use an imbalance_confirmation* directory directly under tailrisk_al/runs")
    manifest = {"version": 1, "method": METHOD, "profiles": COUNTS, "budgets": list(BUDGETS),
                "seeds": [42, 43, 44], "reused_baselines": list(BASELINES),
                "source_sha256": audit_sources(),
                "metrics": ["relative_l2_cvar90", "relative_l2", "relative_l2_q95", "rmse"],
                "reporting": "All seeds/profiles; no tuning or pass gate. Medium reused. No mass-only job."}
    manifest_path = root / "imbalance_manifest.json"
    if manifest_path.exists():
        require(read(manifest_path) == manifest, "Manifest/source changed; refusing to mix evidence")
    elif root.exists() and any(root.iterdir()):
        raise ValueError("Nonempty suite without a manifest; refusing to overwrite")
    complete, pending = [], []
    for profile, seed in jobs():
        run = root / name(profile, seed)
        require(not run.is_symlink() and run.resolve().parent == root.resolve(), "Unsafe job path")
        if all((run / METHOD / f"budget_{b}" / f).is_file()
               for b in BUDGETS for f in ("result.json", "model.pt")):
            validate_complete(root, profile, seed)
            complete.append((profile, seed))
        else:
            pending.append((profile, seed))
    print(f"Compact imbalance: 6 trajectories / 12 final evaluations; complete={len(complete)}, pending={len(pending)}")
    if args.validate_only:
        require(not pending, "Suite incomplete; no training started")
        return
    if args.dry_run:
        for profile, seed in pending:
            print(subprocess.list2cmdline(command_for(root, profile, seed)))
        print("Dry run complete; no training and no result files written.")
        return
    # Fail before launching any work if an existing job would be overwritten.
    for profile, seed in pending:
        run = root / name(profile, seed)
        if run.exists() and any(run.iterdir()) and not args.restart_incomplete:
            raise ValueError(f"Incomplete {run}; use --restart_incomplete to archive and restart")
    root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for profile, seed in pending:
        run = root / name(profile, seed)
        if run.exists() and any(run.iterdir()):
            archive = run.with_name(run.name + ".incomplete_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            require(archive.resolve().parent == root.resolve(), "Unsafe archive path")
            run.rename(archive)
            print(f"Preserved incomplete job: {archive}", flush=True)
        command = command_for(root, profile, seed)
        print(subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, check=True)
        validate_complete(root, profile, seed)
    print(f"Saved compact imbalance confirmation: {root}")


if __name__ == "__main__":
    main()
