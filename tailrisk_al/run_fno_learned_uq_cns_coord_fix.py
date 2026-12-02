"""Append-only continuation after the frozen FNO-UQ run's CNS x-grid bug."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tailrisk_al import fno_model, run_fno_learned_uq as runner


ERROR = "ValueError('cannot reshape array of size 1536 into shape (128,1)')"
FIX_ID = "cns_channel_expanded_coordinates_to_shared_1d_grid_v1"
PLAN_PATH = runner.REPORT / "plan.json"
FAILURE_RESULT = runner.RUNS / "cns_seed42" / "final_b512" / "result.json"
ARCHIVED_FAILURE = FAILURE_RESULT.with_name("failed_attempt_0001_result.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fixed_coordinates(x, field_shape):
    """Unwrap CNS's x-plus-channel-one-hot table to its shared 1D grid."""
    coordinates = np.asarray(x, dtype=np.float32)
    shape = tuple(int(value) for value in field_shape)
    n = int(np.prod(shape))
    if len(shape) == 1 and coordinates.shape == (3 * n, 4):
        blocks = coordinates.reshape(3, n, 4)
        one_hot = np.broadcast_to(np.eye(3, dtype=np.float32)[:, None, :], (3, n, 3))
        if (not np.allclose(blocks[0, :, 0], blocks[1, :, 0])
                or not np.allclose(blocks[0, :, 0], blocks[2, :, 0])
                or not np.allclose(blocks[:, :, 1:], one_hot)):
            raise ValueError("CNS output coordinates do not match x plus channel one-hot layout")
        coordinates = blocks[0, :, 0]
    return fno_model._original_normalized_coordinates(coordinates, shape)


def hotfix_record():
    return {
        "id": FIX_ID,
        "wrapper": "tailrisk_al/run_fno_learned_uq_cns_coord_fix.py",
        "wrapper_sha256": sha256(Path(__file__).resolve()),
        "scope": "CNS final-model input coordinates only",
        "rule": "validate the three repeated spatial grids and channel one-hot blocks, then use the shared first-block x grid",
        "selection_or_training_config_changed": False,
    }


def verify_existing(plan):
    runner.check_plan(plan)
    if not runner.RUNS.is_dir():
        raise FileNotFoundError(f"No existing run to resume: {runner.RUNS}")
    if runner.read_json(runner.RUNS / "protocol.json") != plan:
        raise ValueError("Existing run protocol differs from frozen plan")
    failure_path = ARCHIVED_FAILURE if ARCHIVED_FAILURE.is_file() else FAILURE_RESULT
    if not failure_path.is_file():
        raise FileNotFoundError("Neither the original nor archived CNS failure record exists")
    failure = runner.read_json(failure_path)
    if (failure.get("status") != "failed" or failure.get("pde") != "cns"
            or int(failure.get("seed", -1)) != 42 or int(failure.get("budget", -1)) != 512
            or failure.get("error") != ERROR
            or failure.get("plan_sha256") != runner.plan_hash(plan)):
        raise ValueError("Existing failed unit is not the known CNS coordinate-reshape failure")
    failure_attempt = runner.RUNS / "cns_seed42" / "final_b512" / "attempt_0001" / "failure.json"
    if not failure_attempt.is_file() or runner.read_json(failure_attempt).get("error") != ERROR:
        raise ValueError("Original CNS failure attempt does not match the known error")
    if FAILURE_RESULT.exists() and runner.read_json(FAILURE_RESULT).get("status") == "completed":
        if not ARCHIVED_FAILURE.exists():
            raise ValueError("Completed CNS retry exists without the original failure archive")
        completed = runner.read_json(FAILURE_RESULT)
        if completed.get("plan_sha256") != runner.plan_hash(plan):
            raise ValueError("Completed CNS retry belongs to a different frozen plan")
    if ARCHIVED_FAILURE.exists():
        archived = runner.read_json(ARCHIVED_FAILURE)
        if archived.get("status") != "failed" or archived.get("error") != ERROR:
            raise ValueError("Archived failure does not match the known CNS coordinate error")
    return failure


def install_runtime_fix():
    if not hasattr(fno_model, "_original_normalized_coordinates"):
        fno_model._original_normalized_coordinates = fno_model._normalized_coordinates
    fno_model._normalized_coordinates = fixed_coordinates

    original_final_result = runner.final_result

    def final_result(job, budget, plan_hash):
        if job["job_id"] == "cns_seed42" and int(budget) == 512:
            if FAILURE_RESULT.exists():
                failure = runner.read_json(FAILURE_RESULT)
                if failure.get("status") == "failed" and failure.get("error") == ERROR:
                    return None
            elif ARCHIVED_FAILURE.exists():
                return None
        return original_final_result(job, budget, plan_hash)

    runner.final_result = final_result
    original_write_once = runner.write_once

    def write_once(path, value):
        path = Path(path)
        payload = dict(value) if isinstance(value, dict) else value
        if path == FAILURE_RESULT and isinstance(payload, dict) and payload.get("status") == "completed":
            if FAILURE_RESULT.exists():
                old_bytes = FAILURE_RESULT.read_bytes()
                old_value = json.loads(old_bytes.decode("utf-8"))
                if old_value.get("status") != "failed" or old_value.get("error") != ERROR:
                    raise ValueError("Refusing to archive an unexpected result at the failed CNS cell")
                if ARCHIVED_FAILURE.exists():
                    if ARCHIVED_FAILURE.read_bytes() != old_bytes:
                        raise ValueError("Archived failure differs from retained failed result")
                    FAILURE_RESULT.unlink()
                else:
                    FAILURE_RESULT.replace(ARCHIVED_FAILURE)
            payload["runtime_coordinate_fix"] = hotfix_record()
        elif (path.name == "result.json" and isinstance(payload, dict)
              and payload.get("status") == "completed" and "cns_seed" in str(path)):
            payload["runtime_coordinate_fix"] = hotfix_record()
        elif path == runner.RUNS / "baseline_audit.json" and isinstance(payload, dict):
            payload["runtime_coordinate_fix"] = hotfix_record()
            payload["recovered_attempts"] = ["cns_seed42/final_b512/attempt_0001"]
            payload["failed_attempt_artifacts_preserved"] = [
                "cns_seed42/final_b512/attempt_0001/failure.json",
                "cns_seed42/final_b512/failed_attempt_0001_result.json",
            ]
        return original_write_once(path, payload)

    runner.write_once = write_once


def check_coordinates(plan):
    job = next(item for item in plan["jobs"] if item["job_id"] == "cns_seed42")
    data = runner.load_data(job)
    mean, std = runner.input_normalizers(data)
    field_dim = int(np.prod(job["field_shape"])) * int(job["field_channels"])
    prepared = fno_model.prepare_fno_inputs(
        data.train_a[:1], data.x, field_dim, tuple(job["field_shape"]),
        mean, std, int(job["field_channels"]),
    )
    expected_channels = (data.train_a.shape[1] - field_dim) + int(job["field_channels"]) + 1
    expected_shape = (1, *tuple(job["field_shape"]), expected_channels)
    if prepared.shape != expected_shape or not np.isfinite(prepared).all():
        raise AssertionError(f"Unexpected prepared CNS FNO input: {prepared.shape}")
    return prepared.shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN_PATH)
    parser.add_argument("--run", action="store_true", help="resume missing stages and final fits")
    parser.add_argument("--resume", action="store_true", help="required because the frozen run exists")
    args = parser.parse_args()
    if args.run and not args.resume:
        parser.error("resume the existing output with both --run and --resume")
    plan = runner.read_json(args.plan)
    failure = verify_existing(plan)
    install_runtime_fix()
    shape = check_coordinates(plan)
    print(json.dumps({
        "status": "hotfix_preflight_passed",
        "training_started": False,
        "plan_sha256": runner.plan_hash(plan),
        "preserved_failure": failure,
        "cns_prepared_input_shape": shape,
        "hotfix": hotfix_record(),
        "output": str(runner.RUNS),
    }, indent=2))
    if args.run:
        runner.run(plan, resume=True)


if __name__ == "__main__":
    main()
