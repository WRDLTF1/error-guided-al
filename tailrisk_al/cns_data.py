"""Prepare a long-tailed 1D compressible Navier--Stokes benchmark.

The raw trajectories are the five official PDEBench 1D-CFD training files.
Each file defines one physical regime.  We learn the fixed-time operator

    (rho(x, 0), p(x, 0), v(x, 0), context) -> (rho(x, T), p(x, T), v(x, T)).

The training pool uses the project's frozen medium mixture, while validation
and test are balanced across the same five public regimes.  Raw trajectory
indices are disjoint across all splits and are saved for provenance checks.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import shutil
import ssl
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
import h5py
import numpy as np

from tailrisk_al.burgers_data import balanced_counts, counts_from_probabilities


MEDIUM_MIXTURE = np.asarray([0.50, 0.25, 0.12, 0.08, 0.05], dtype=np.float64)
CHANNEL_NAMES = ("density", "pressure", "Vx")
REGIME_NAMES = (
    "periodic_random_eta_1e-1",
    "periodic_random_eta_1e-2",
    "periodic_random_eta_1e-8",
    "transmissive_random_eta_1e-8",
    "transmissive_shock_eta_1e-8",
)


@dataclass(frozen=True)
class CNSSource:
    filename: str
    url: str
    md5: str
    eta: float
    boundary: str
    initial_condition: str


# Exact filenames, direct DaRUS data-file URLs, and checksums from PDEBench's
# public pdebench_data_urls.csv manifest (DOI: 10.18419/darus-2986).
CNS_SOURCES = (
    CNSSource(
        "1D_CFD_Rand_Eta0.1_Zeta0.1_periodic_Train.hdf5",
        "https://darus.uni-stuttgart.de/api/access/datafile/164668",
        "45655bd77d006ab539c52b7fbcf099b9",
        1.0e-1,
        "periodic",
        "random",
    ),
    CNSSource(
        "1D_CFD_Rand_Eta0.01_Zeta0.01_periodic_Train.hdf5",
        "https://darus.uni-stuttgart.de/api/access/datafile/164672",
        "2fdd00138f1d7abc794fb953021a9f43",
        1.0e-2,
        "periodic",
        "random",
    ),
    CNSSource(
        "1D_CFD_Rand_Eta1.e-8_Zeta1.e-8_periodic_Train.hdf5",
        "https://darus.uni-stuttgart.de/api/access/datafile/135485",
        "ad22fe08b8abc721179dbb34f2cc8b2a",
        1.0e-8,
        "periodic",
        "random",
    ),
    CNSSource(
        "1D_CFD_Rand_Eta1.e-8_Zeta1.e-8_trans_Train.hdf5",
        "https://darus.uni-stuttgart.de/api/access/datafile/133155",
        "79857a11ad9a69d77b8cf249a1c72d06",
        1.0e-8,
        "transmissive",
        "random",
    ),
    CNSSource(
        "1D_CFD_Shock_Eta1.e-8_Zeta1.e-8_trans_Train.hdf5",
        "https://darus.uni-stuttgart.de/api/access/datafile/133156",
        "08dffc3d84033c7574a70614703dd753",
        1.0e-8,
        "transmissive",
        "shock",
    ),
)


@dataclass(frozen=True)
class CNSDataset:
    x: np.ndarray
    input_field_dim: int
    input_field_channels: int
    input_field_shape: tuple[int, ...]
    output_channels: int
    channel_names: tuple[str, ...]
    channel_scales: np.ndarray
    normalization: str
    train_a: np.ndarray
    train_u: np.ndarray
    train_regime: np.ndarray
    train_source_index: np.ndarray
    val_a: np.ndarray
    val_u: np.ndarray
    val_regime: np.ndarray
    val_source_index: np.ndarray
    test_a: np.ndarray
    test_u: np.ndarray
    test_regime: np.ndarray
    test_source_index: np.ndarray


def _md5(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(int(chunk_size))
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _download_one(
    source: CNSSource,
    raw_dir: Path,
    max_retries: int = 12,
    timeout_seconds: float = 120.0,
    prefer_curl: bool = True,
) -> Path:
    """Download one large file with resume and transient TLS/network retries."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / source.filename
    if target.exists() and _md5(target) == source.md5:
        print(f"Verified existing raw file: {target}", flush=True)
        return target
    part = target.with_suffix(target.suffix + ".part")
    curl = (shutil.which("curl.exe") or shutil.which("curl")) if prefer_curl else None
    if curl is not None:
        # Windows curl uses Schannel rather than Python/OpenSSL, which is more
        # reliable for long DaRUS transfers on machines where urllib's TLS
        # handshake is closed with EOF.  -C - resumes the existing .part file.
        print(
            f"Downloading {source.filename} with curl resume support: {part}",
            flush=True,
        )
        completed = subprocess.run(
            [
                curl,
                "--location",
                "--fail",
                "--http1.1",
                "--tlsv1.2",
                "--connect-timeout",
                "60",
                # A TCP connection can remain technically open while DaRUS
                # sends no bytes. Treat <1 KiB/s for 60 s as a transient
                # failure so curl's retry and -C - continuation can recover.
                "--speed-limit",
                "1024",
                "--speed-time",
                "60",
                "--keepalive-time",
                "30",
                "--retry",
                "100",
                "--retry-all-errors",
                "--retry-delay",
                "3",
                "--continue-at",
                "-",
                "--user-agent",
                "TailRisk-AL-PDEBench/1.0",
                "--output",
                str(part),
                source.url,
            ],
            check=False,
        )
        if part.exists() and _md5(part) == source.md5:
            part.replace(target)
            print(f"Downloaded and verified: {target}", flush=True)
            return target
        if completed.returncode == 0:
            raise ValueError(f"MD5 mismatch after curl download: {source.filename}")
        print(
            f"curl exited with code {completed.returncode}; preserving {part} "
            "and falling back to urllib retries",
            flush=True,
        )
    retryable_http = {408, 425, 429, 500, 502, 503, 504}
    retryable_errors = (
        urllib.error.URLError,
        ssl.SSLError,
        TimeoutError,
        ConnectionError,
        OSError,
        http.client.IncompleteRead,
        http.client.RemoteDisconnected,
    )
    for attempt in range(1, int(max_retries) + 1):
        start = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(
            source.url,
            headers={
                "User-Agent": "TailRisk-AL-PDEBench/1.0",
                "Accept-Encoding": "identity",
                "Connection": "close",
            },
        )
        if start:
            request.add_header("Range", f"bytes={start}-")
        try:
            print(
                f"Downloading {source.filename}: attempt {attempt}/{max_retries}, "
                f"resume byte {start}",
                flush=True,
            )
            with urllib.request.urlopen(
                request, timeout=float(timeout_seconds)
            ) as response:
                status = getattr(response, "status", None)
                append = start > 0 and status == 206
                mode = "ab" if append else "wb"
                if start and not append:
                    print(
                        f"Server did not honor Range for {source.filename}; restarting file",
                        flush=True,
                    )
                content_range = response.headers.get("Content-Range")
                content_length = response.headers.get("Content-Length")
                expected_total = None
                if content_range and "/" in content_range:
                    total_text = content_range.rsplit("/", 1)[-1]
                    if total_text.isdigit():
                        expected_total = int(total_text)
                elif content_length and content_length.isdigit():
                    expected_total = (start if append else 0) + int(content_length)
                with part.open(mode) as handle:
                    shutil.copyfileobj(response, handle, length=16 * 1024 * 1024)
            actual_size = part.stat().st_size
            if expected_total is not None and actual_size != expected_total:
                raise http.client.IncompleteRead(
                    b"", max(0, int(expected_total) - int(actual_size))
                )
            break
        except urllib.error.HTTPError as error:
            if error.code not in retryable_http or attempt >= int(max_retries):
                raise
            delay = min(30.0, 2.0 ** min(attempt, 5))
            print(
                f"Transient HTTP {error.code}; retrying in {delay:.0f}s. "
                f"Saved bytes remain in {part}",
                flush=True,
            )
            time.sleep(delay)
        except retryable_errors as error:
            if attempt >= int(max_retries):
                raise RuntimeError(
                    f"Download failed after {max_retries} attempts: {source.filename}. "
                    f"Partial bytes, if any, remain at {part}."
                ) from error
            delay = min(30.0, 2.0 ** min(attempt, 5))
            print(
                f"Transient {type(error).__name__}: {error}; retrying in "
                f"{delay:.0f}s. Saved bytes remain in {part}",
                flush=True,
            )
            time.sleep(delay)
    else:
        raise RuntimeError(f"Download retry loop ended unexpectedly: {source.filename}")
    if _md5(part) != source.md5:
        raise ValueError(f"MD5 mismatch after download: {source.filename}")
    part.replace(target)
    print(f"Downloaded and verified: {target}", flush=True)
    return target


def download_cns_sources(raw_dir: str | Path) -> list[Path]:
    return [_download_one(source, Path(raw_dir)) for source in CNS_SOURCES]


def verify_cns_sources(raw_dir: str | Path, verify_md5: bool = True) -> list[Path]:
    paths = []
    for source in CNS_SOURCES:
        path = Path(raw_dir) / source.filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing PDEBench CNS file: {path}. Re-run with --download."
            )
        if verify_md5 and _md5(path) != source.md5:
            raise ValueError(f"MD5 mismatch: {path}")
        paths.append(path)
    return paths


def _read_initial_final(
    path: Path,
    source_indices: np.ndarray,
    spatial_stride: int,
    target_time: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Read selected rows at t=0 and one common physical target time."""
    source_indices = np.asarray(source_indices, dtype=np.int64)
    order = np.argsort(source_indices)
    sorted_indices = source_indices[order]
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    initial_channels = []
    final_channels = []
    with h5py.File(path, "r") as handle:
        missing = [name for name in (*CHANNEL_NAMES, "x-coordinate", "t-coordinate") if name not in handle]
        if missing:
            raise KeyError(f"{path} is missing datasets: {missing}")
        reference_shape = tuple(handle[CHANNEL_NAMES[0]].shape)
        if len(reference_shape) != 3:
            raise ValueError(
                f"Expected PDEBench [sample,time,x] arrays, got {reference_shape} in {path}"
            )
        if sorted_indices.size and int(sorted_indices[-1]) >= int(reference_shape[0]):
            raise IndexError(f"Requested source row outside {path}: {sorted_indices[-1]}")
        coordinate_t = np.asarray(handle["t-coordinate"], dtype=np.float64)
        if coordinate_t.size < reference_shape[1]:
            raise ValueError(
                f"Time coordinate has {coordinate_t.size} entries but states have "
                f"{reference_shape[1]} steps in {path}"
            )
        # The official files contain one trailing coordinate without a matching
        # state (101 states / 102 coordinates, or 81 / 82 for Shock).  Only the
        # prefix aligned to stored states is eligible for target selection.
        state_time = coordinate_t[: reference_shape[1]]
        endpoint_tolerance = max(1.0e-7, 1.0e-6 * max(1.0, abs(float(target_time))))
        if (
            float(target_time) < float(state_time[0]) - endpoint_tolerance
            or float(target_time) > float(state_time[-1]) + endpoint_tolerance
        ):
            raise ValueError(
                f"target_time={target_time} is outside stored state times "
                f"[{state_time[0]}, {state_time[-1]}] in {path}"
            )
        target_index = int(np.argmin(np.abs(state_time - float(target_time))))
        actual_target_time = float(state_time[target_index])
        if state_time.size > 1:
            local_dt = float(np.median(np.diff(state_time)))
            if abs(actual_target_time - float(target_time)) > 0.51 * abs(local_dt):
                raise ValueError(
                    f"No stored state sufficiently close to target_time={target_time} in {path}"
                )
        for name in CHANNEL_NAMES:
            dataset = handle[name]
            if tuple(dataset.shape) != reference_shape:
                raise ValueError(f"Inconsistent {name} shape in {path}: {dataset.shape}")
            # h5py requires an increasing row index for fancy indexing.
            first = np.asarray(dataset[sorted_indices, 0, :], dtype=np.float32)
            last = np.asarray(dataset[sorted_indices, target_index, :], dtype=np.float32)
            initial_channels.append(first[:, :: int(spatial_stride)][inverse])
            final_channels.append(last[:, :: int(spatial_stride)][inverse])
        x = np.asarray(handle["x-coordinate"], dtype=np.float32)[:: int(spatial_stride)]
        time_info = {
            "state_time_steps": int(reference_shape[1]),
            "coordinate_time_steps": int(coordinate_t.size),
            "stored_initial_time": float(state_time[0]),
            "stored_final_time": float(state_time[-1]),
            "target_index": int(target_index),
            "actual_target_time": actual_target_time,
            "hdf5_attrs": {str(key): float(value) for key, value in handle.attrs.items()},
        }
    initial = np.stack(initial_channels, axis=1).astype(np.float32)
    final = np.stack(final_channels, axis=1).astype(np.float32)
    return initial, final, x, time_info


def _context(source: CNSSource, count: int) -> np.ndarray:
    """Observable equation context: log-viscosity, boundary type, and shock flag."""
    row = np.asarray(
        [
            np.log10(float(source.eta)),
            float(source.boundary == "transmissive"),
            float(source.initial_condition == "shock"),
        ],
        dtype=np.float32,
    )
    return np.repeat(row[None, :], int(count), axis=0)


def build_output_coordinates(x: np.ndarray, channels: int = 3) -> np.ndarray:
    """Encode each output location by x and a channel one-hot vector."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    blocks = []
    identity = np.eye(int(channels), dtype=np.float32)
    for channel in range(int(channels)):
        blocks.append(
            np.column_stack(
                [x, np.repeat(identity[channel][None, :], x.size, axis=0)]
            )
        )
    return np.concatenate(blocks, axis=0).astype(np.float32)


def _shuffle_split(
    fields: list[np.ndarray],
    outputs: list[np.ndarray],
    regimes: list[np.ndarray],
    indices: list[np.ndarray],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a = np.concatenate(fields, axis=0).astype(np.float32)
    u = np.concatenate(outputs, axis=0).astype(np.float32)
    r = np.concatenate(regimes, axis=0).astype(np.int64)
    s = np.concatenate(indices, axis=0).astype(np.int64)
    order = np.random.default_rng(int(seed)).permutation(a.shape[0])
    return a[order], u[order], r[order], s[order]


def _input_rms_channel_scales(
    train_a: np.ndarray, field_dim: int, channels: int
) -> np.ndarray:
    """Compute label-free state scales from training-pool initial conditions.

    CNS variables have different physical units and magnitudes. A concatenated
    loss on raw values would therefore be dominated by pressure. One positive
    RMS scale per channel is estimated only from observable t=0 training-pool
    inputs; validation/test inputs and all target states are excluded.
    """
    if int(field_dim) % int(channels):
        raise ValueError("field_dim must be divisible by channels")
    width = int(field_dim) // int(channels)
    fields = np.asarray(train_a[:, :field_dim], dtype=np.float64).reshape(
        train_a.shape[0], int(channels), width
    )
    scales = np.sqrt(np.mean(np.square(fields), axis=(0, 2)))
    if not np.isfinite(scales).all() or np.any(scales <= 1.0e-12):
        raise ValueError(f"Invalid CNS input-RMS channel scales: {scales}")
    return scales.astype(np.float32)


def _scale_split_channels(
    split: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    field_dim: int,
    channels: int,
    scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply the same per-channel nondimensionalization to inputs and targets."""
    inputs, outputs, regimes, indices = split
    if int(field_dim) % int(channels) or outputs.shape[1] % int(channels):
        raise ValueError("CNS input/output widths must be divisible by channels")
    input_width = int(field_dim) // int(channels)
    output_width = outputs.shape[1] // int(channels)
    scaled_inputs = inputs.copy()
    scaled_inputs[:, :field_dim] = (
        inputs[:, :field_dim].reshape(-1, int(channels), input_width)
        / scales[None, :, None]
    ).reshape(-1, int(field_dim))
    scaled_outputs = (
        outputs.reshape(-1, int(channels), output_width) / scales[None, :, None]
    ).reshape(outputs.shape).astype(np.float32)
    return scaled_inputs.astype(np.float32), scaled_outputs, regimes, indices


def _physical_channel_summary(
    split: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    field_dim: int,
    channels: int,
) -> dict:
    """Record raw-unit ranges before the stored arrays are nondimensionalized."""
    inputs, outputs, _, _ = split
    input_state = inputs[:, :field_dim].reshape(inputs.shape[0], int(channels), -1)
    output_state = outputs.reshape(outputs.shape[0], int(channels), -1)
    return {
        "input_min": input_state.min(axis=(0, 2)),
        "input_max": input_state.max(axis=(0, 2)),
        "input_rms": np.sqrt(
            np.mean(np.square(input_state.astype(np.float64)), axis=(0, 2))
        ),
        "output_min": output_state.min(axis=(0, 2)),
        "output_max": output_state.max(axis=(0, 2)),
        "output_rms": np.sqrt(
            np.mean(np.square(output_state.astype(np.float64)), axis=(0, 2))
        ),
    }


def _split_key_pairs(regime: np.ndarray, index: np.ndarray) -> set[tuple[int, int]]:
    return set(zip(np.asarray(regime, dtype=int).tolist(), np.asarray(index, dtype=int).tolist()))


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(_json_ready(payload), indent=2, sort_keys=True), encoding="utf-8"
    )


def prepare_cns_dataset(
    raw_dir: str | Path,
    output: str | Path,
    train_n: int = 10_000,
    val_n: int = 1_000,
    test_n: int = 1_000,
    spatial_stride: int = 8,
    target_time: float = 0.4,
    seed: int = 42,
    verify_md5: bool = True,
) -> Path:
    """Build deterministic, disjoint medium/balanced splits from official files."""
    if int(spatial_stride) <= 0:
        raise ValueError("spatial_stride must be positive")
    if int(val_n) % 5 or int(test_n) % 5:
        raise ValueError("val_n and test_n must be divisible by five")
    paths = verify_cns_sources(raw_dir, verify_md5=verify_md5)
    train_counts = counts_from_probabilities(int(train_n), MEDIUM_MIXTURE)
    val_counts = balanced_counts(int(val_n), groups=5)
    test_counts = balanced_counts(int(test_n), groups=5)

    split_fields = {name: [] for name in ("train", "val", "test")}
    split_outputs = {name: [] for name in ("train", "val", "test")}
    split_regimes = {name: [] for name in ("train", "val", "test")}
    split_indices = {name: [] for name in ("train", "val", "test")}
    reference_x = None
    source_time_info = []

    for regime, (source, path) in enumerate(zip(CNS_SOURCES, paths)):
        with h5py.File(path, "r") as handle:
            source_n = int(handle[CHANNEL_NAMES[0]].shape[0])
        required = int(train_counts[regime] + val_counts[regime] + test_counts[regime])
        if required > source_n:
            raise ValueError(
                f"Regime {regime} needs {required} rows but {path} has {source_n}"
            )
        rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), 1_000_003, int(regime)])
        )
        chosen = rng.permutation(source_n)[:required].astype(np.int64)
        n_train = int(train_counts[regime])
        n_val = int(val_counts[regime])
        index_parts = {
            "train": chosen[:n_train],
            "val": chosen[n_train : n_train + n_val],
            "test": chosen[n_train + n_val :],
        }
        initial, final, x, time_info = _read_initial_final(
            path, chosen, spatial_stride, target_time
        )
        source_time_info.append({"filename": source.filename, **time_info})
        if reference_x is None:
            reference_x = x
        elif not np.allclose(reference_x, x):
            raise ValueError(f"Spatial-coordinate mismatch across PDEBench CNS files: {path}")
        if not np.isclose(time_info["actual_target_time"], float(target_time)):
            raise ValueError(
                f"Stored target time differs from requested common horizon in {path}: "
                f"{time_info['actual_target_time']} versus {target_time}"
            )
        offsets = {
            "train": (0, n_train),
            "val": (n_train, n_train + n_val),
            "test": (n_train + n_val, required),
        }
        for split, (start, stop) in offsets.items():
            state0 = initial[start:stop]
            state_t = final[start:stop]
            fields = state0.reshape((state0.shape[0], -1))
            model_input = np.concatenate([fields, _context(source, fields.shape[0])], axis=1)
            split_fields[split].append(model_input)
            split_outputs[split].append(state_t.reshape((state_t.shape[0], -1)))
            split_regimes[split].append(
                np.full(fields.shape[0], regime, dtype=np.int64)
            )
            split_indices[split].append(index_parts[split])

    train = _shuffle_split(
        split_fields["train"], split_outputs["train"], split_regimes["train"],
        split_indices["train"], int(seed) + 11,
    )
    val = _shuffle_split(
        split_fields["val"], split_outputs["val"], split_regimes["val"],
        split_indices["val"], int(seed) + 13,
    )
    test = _shuffle_split(
        split_fields["test"], split_outputs["test"], split_regimes["test"],
        split_indices["test"], int(seed) + 17,
    )
    if _split_key_pairs(train[2], train[3]) & _split_key_pairs(val[2], val[3]):
        raise AssertionError("Raw source-row leakage between train and validation")
    if _split_key_pairs(train[2], train[3]) & _split_key_pairs(test[2], test[3]):
        raise AssertionError("Raw source-row leakage between train and test")
    if _split_key_pairs(val[2], val[3]) & _split_key_pairs(test[2], test[3]):
        raise AssertionError("Raw source-row leakage between validation and test")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(reference_x, dtype=np.float32)
    output_coordinates = build_output_coordinates(x, channels=len(CHANNEL_NAMES))
    field_dim = int(len(CHANNEL_NAMES) * x.size)
    channels = len(CHANNEL_NAMES)
    physical_channel_stats = {
        "train": _physical_channel_summary(train, field_dim, channels),
        "val": _physical_channel_summary(val, field_dim, channels),
        "test": _physical_channel_summary(test, field_dim, channels),
    }
    channel_scales = _input_rms_channel_scales(train[0], field_dim, channels)
    train = _scale_split_channels(train, field_dim, channels, channel_scales)
    val = _scale_split_channels(val, field_dim, channels, channel_scales)
    test = _scale_split_channels(test, field_dim, channels, channel_scales)
    normalization = "per_channel_train_input_rms_no_centering"
    # Write atomically so interrupted compression cannot leave a formal NPZ
    # that looks complete but is unreadable.
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    with temporary_output.open("wb") as handle:
        np.savez_compressed(
            handle,
            x=output_coordinates,
            spatial_x=x,
            input_field_dim=np.asarray(field_dim, dtype=np.int64),
            input_field_channels=np.asarray(channels, dtype=np.int64),
            input_field_shape=np.asarray([x.size], dtype=np.int64),
            output_channels=np.asarray(channels, dtype=np.int64),
            channel_names=np.asarray(CHANNEL_NAMES),
            channel_scales=channel_scales,
            normalization=np.asarray(normalization),
            train_a=train[0], train_u=train[1], train_regime=train[2], train_source_index=train[3],
            val_a=val[0], val_u=val[1], val_regime=val[2], val_source_index=val[3],
            test_a=test[0], test_u=test[1], test_regime=test[2], test_source_index=test[3],
        )
    temporary_output.replace(output)
    metadata = {
        "benchmark": "PDEBench 1D compressible Navier-Stokes",
        "source_doi": "10.18419/darus-2986",
        "operator": (
            f"(density, pressure, Vx) at t=0 -> same state at common "
            f"t={float(target_time):g}"
        ),
        "channel_order": CHANNEL_NAMES,
        "normalization": normalization,
        "channel_scales_from_train_t0_rms": channel_scales,
        "physical_channel_stats_before_normalization": physical_channel_stats,
        "context_order": ["log10_eta", "is_transmissive", "is_shock_initial_condition"],
        "seed": int(seed),
        "spatial_stride": int(spatial_stride),
        "source_resolution": int(x.size * spatial_stride),
        "model_resolution": int(x.size),
        "target_time": float(target_time),
        "source_time_info": source_time_info,
        "train_counts": train_counts,
        "val_counts": val_counts,
        "test_counts": test_counts,
        "regime_names": REGIME_NAMES,
        "sources": [source.__dict__ for source in CNS_SOURCES],
    }
    _write_json(output.with_suffix(".json"), metadata)
    diagnostics = diagnose_dataset(load_dataset(output))
    _write_json(output.with_name(output.stem + "_diagnostics.json"), diagnostics)
    print(f"Saved CNS dataset: {output}", flush=True)
    print(f"Saved CNS diagnostics: {output.with_name(output.stem + '_diagnostics.json')}", flush=True)
    return output


def load_dataset(path: str | Path) -> CNSDataset:
    with np.load(path) as data:
        required = {"channel_scales", "normalization"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(
                f"CNS dataset predates channel normalization ({sorted(missing)} missing). "
                "Regenerate it with python -m tailrisk_al.cns_data before training."
            )
        return CNSDataset(
            x=data["x"].astype(np.float32),
            input_field_dim=int(data["input_field_dim"]),
            input_field_channels=int(data["input_field_channels"]),
            input_field_shape=tuple(int(v) for v in data["input_field_shape"].tolist()),
            output_channels=int(data["output_channels"]),
            channel_names=tuple(str(v) for v in data["channel_names"].tolist()),
            channel_scales=data["channel_scales"].astype(np.float32),
            normalization=str(data["normalization"].item()),
            train_a=data["train_a"].astype(np.float32),
            train_u=data["train_u"].astype(np.float32),
            train_regime=data["train_regime"].astype(np.int64),
            train_source_index=data["train_source_index"].astype(np.int64),
            val_a=data["val_a"].astype(np.float32),
            val_u=data["val_u"].astype(np.float32),
            val_regime=data["val_regime"].astype(np.int64),
            val_source_index=data["val_source_index"].astype(np.int64),
            test_a=data["test_a"].astype(np.float32),
            test_u=data["test_u"].astype(np.float32),
            test_regime=data["test_regime"].astype(np.int64),
            test_source_index=data["test_source_index"].astype(np.int64),
        )


def diagnose_dataset(data: CNSDataset) -> dict:
    splits = {}
    for name in ("train", "val", "test"):
        inputs = getattr(data, f"{name}_a")
        outputs = getattr(data, f"{name}_u")
        regimes = getattr(data, f"{name}_regime")
        splits[name] = {
            "samples": int(inputs.shape[0]),
            "input_shape": inputs.shape,
            "output_shape": outputs.shape,
            "regime_counts": np.bincount(regimes, minlength=5),
            "finite": bool(np.isfinite(inputs).all() and np.isfinite(outputs).all()),
            "input_channel_rms": np.sqrt(
                np.mean(
                    np.square(
                        inputs[:, : data.input_field_dim]
                        .reshape(inputs.shape[0], data.input_field_channels, -1)
                        .astype(np.float64)
                    ),
                    axis=(0, 2),
                )
            ),
            "output_channel_min": outputs.reshape(outputs.shape[0], 3, -1).min(axis=(0, 2)),
            "output_channel_max": outputs.reshape(outputs.shape[0], 3, -1).max(axis=(0, 2)),
        }
    train_keys = _split_key_pairs(data.train_regime, data.train_source_index)
    val_keys = _split_key_pairs(data.val_regime, data.val_source_index)
    test_keys = _split_key_pairs(data.test_regime, data.test_source_index)
    return {
        "passed": bool(
            all(item["finite"] for item in splits.values())
            and not (train_keys & val_keys)
            and not (train_keys & test_keys)
            and not (val_keys & test_keys)
            and np.all(np.diff(data.x[: data.x.shape[0] // 3, 0]) > 0.0)
            and np.allclose(splits["train"]["input_channel_rms"], 1.0, rtol=1.0e-5)
        ),
        "splits": splits,
        "disjoint_source_rows": {
            "train_val": not bool(train_keys & val_keys),
            "train_test": not bool(train_keys & test_keys),
            "val_test": not bool(val_keys & test_keys),
        },
        "output_coordinate_shape": data.x.shape,
        "input_field_dim": int(data.input_field_dim),
        "input_field_channels": int(data.input_field_channels),
        "channel_names": data.channel_names,
        "channel_scales": data.channel_scales,
        "normalization": data.normalization,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw_dir", default="tailrisk_al/data/pdebench_cns_raw")
    parser.add_argument("--output", default="tailrisk_al/data/cns_medium_seed42.npz")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--train_n", type=int, default=10_000)
    parser.add_argument("--val_n", type=int, default=1_000)
    parser.add_argument("--test_n", type=int, default=1_000)
    parser.add_argument("--spatial_stride", type=int, default=8)
    parser.add_argument("--target_time", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_md5", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.download:
        download_cns_sources(args.raw_dir)
    prepare_cns_dataset(
        raw_dir=args.raw_dir,
        output=args.output,
        train_n=args.train_n,
        val_n=args.val_n,
        test_n=args.test_n,
        spatial_stride=args.spatial_stride,
        target_time=args.target_time,
        seed=args.seed,
        verify_md5=not args.skip_md5,
    )


if __name__ == "__main__":
    main()
