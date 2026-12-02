"""Generate the pre-registered 2D long-tailed Darcy-flow benchmark.

The learned operator maps log-permeability ``m`` to pressure ``u`` for

    -div(exp(m) grad(u)) = 1  on (0, 1)^2,    u = 0 on the boundary.

Cell-centred harmonic finite volumes provide the high-fidelity labels. Regime
labels alter only input-field roughness/contrast and are never acquisition
features or model inputs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from tailrisk_al.burgers_data import balanced_counts, counts_from_probabilities


IMBALANCE_PROFILES = {
    "medium": np.asarray([0.50, 0.25, 0.12, 0.08, 0.05], dtype=np.float64),
}

REGIME_NAMES = [
    "smooth_low_contrast",
    "smooth_medium_contrast",
    "multiscale",
    "rough_high_contrast",
    "channelized_extreme",
]

# Frozen before the seed-42 gate. Correlation lengths are fractions of domain
# width and log_std controls the continuous log-permeability contrast.
REGIME_SPECS = [
    {"correlation": [0.20, 0.30], "log_std": [0.20, 0.40], "kind": "single_scale"},
    {"correlation": [0.13, 0.22], "log_std": [0.45, 0.70], "kind": "single_scale"},
    {"correlation": [0.08, 0.15], "log_std": [0.65, 0.95], "kind": "multiscale"},
    {"correlation": [0.045, 0.09], "log_std": [0.85, 1.15], "kind": "inclusions"},
    {"correlation": [0.025, 0.06], "log_std": [1.10, 1.45], "kind": "channel"},
]


def _standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return (values - values.mean()) / max(float(values.std()), 1.0e-8)


def _smooth_random_field(
    nx: int,
    correlation: float,
    rng: np.random.Generator,
) -> np.ndarray:
    white = rng.normal(size=(int(nx), int(nx)))
    smoothed = gaussian_filter(
        white,
        sigma=max(0.6, float(correlation) * float(nx)),
        mode="reflect",
    )
    return _standardize(smoothed)


def _add_elliptical_inclusions(
    values: np.ndarray,
    rng: np.random.Generator,
    count: int,
    amplitude_low: float,
    amplitude_high: float,
) -> None:
    nx = int(values.shape[0])
    coordinates = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    yy, xx = np.meshgrid(coordinates, coordinates, indexing="ij")
    for _ in range(int(count)):
        center_x, center_y = rng.uniform(0.1, 0.9, size=2)
        radius_x = rng.uniform(0.035, 0.14)
        radius_y = rng.uniform(0.035, 0.14)
        angle = rng.uniform(0.0, np.pi)
        dx = xx - center_x
        dy = yy - center_y
        rotated_x = np.cos(angle) * dx + np.sin(angle) * dy
        rotated_y = -np.sin(angle) * dx + np.cos(angle) * dy
        mask = (rotated_x / radius_x) ** 2 + (rotated_y / radius_y) ** 2 <= 1.0
        amplitude = rng.choice([-1.0, 1.0]) * rng.uniform(amplitude_low, amplitude_high)
        values[mask] += amplitude


def _add_channel(values: np.ndarray, rng: np.random.Generator) -> None:
    nx = int(values.shape[0])
    coordinates = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    yy, xx = np.meshgrid(coordinates, coordinates, indexing="ij")
    horizontal = bool(rng.integers(0, 2))
    along, across = (xx, yy) if horizontal else (yy, xx)
    center = rng.uniform(0.25, 0.75)
    centerline = center + rng.uniform(0.03, 0.12) * np.sin(
        2.0 * np.pi * rng.integers(1, 3) * along + rng.uniform(0.0, 2.0 * np.pi)
    )
    width = rng.uniform(0.025, 0.065)
    mask = np.abs(across - centerline) <= width
    amplitude = rng.choice([-1.0, 1.0]) * rng.uniform(1.25, 2.0)
    values[mask] += amplitude


def sample_log_permeability(
    regime: int,
    nx: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one continuous log-permeability field from a frozen regime."""
    if regime < 0 or regime >= len(REGIME_SPECS):
        raise ValueError(f"Unknown Darcy regime: {regime}")
    spec = REGIME_SPECS[int(regime)]
    correlation = rng.uniform(*spec["correlation"])
    log_std = rng.uniform(*spec["log_std"])
    base = _smooth_random_field(nx, correlation, rng)
    if spec["kind"] == "multiscale":
        fine = _smooth_random_field(nx, rng.uniform(0.025, 0.06), rng)
        base = _standardize(0.75 * base + 0.45 * fine)
    values = log_std * base
    if spec["kind"] == "inclusions":
        _add_elliptical_inclusions(
            values, rng, int(rng.integers(1, 4)), 0.55, 1.10
        )
    elif spec["kind"] == "channel":
        _add_channel(values, rng)
        _add_elliptical_inclusions(
            values, rng, int(rng.integers(1, 4)), 0.70, 1.30
        )
    values -= values.mean()
    return np.clip(values, -4.0, 4.0).astype(np.float32)


def sample_split(
    counts: np.ndarray,
    nx: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    fields: list[np.ndarray] = []
    labels: list[int] = []
    for regime, count in enumerate(np.asarray(counts, dtype=np.int64).tolist()):
        for _ in range(int(count)):
            fields.append(sample_log_permeability(regime, nx, rng).reshape(-1))
            labels.append(regime)
    order = rng.permutation(len(fields))
    return (
        np.asarray(fields, dtype=np.float32)[order],
        np.asarray(labels, dtype=np.int64)[order],
    )


def darcy_system(log_permeability: np.ndarray) -> tuple[object, np.ndarray]:
    """Assemble a symmetric cell-centred harmonic finite-volume system."""
    field = np.asarray(log_permeability, dtype=np.float64)
    if field.ndim != 2 or field.shape[0] != field.shape[1]:
        raise ValueError("Darcy log-permeability must be a square 2D field")
    nx = int(field.shape[0])
    if nx < 3:
        raise ValueError("Darcy grid requires nx >= 3")
    permeability = np.exp(np.clip(field, -4.0, 4.0))
    inverse_h2 = float(nx * nx)
    east_faces = (
        2.0
        * permeability[:, :-1]
        * permeability[:, 1:]
        / np.maximum(permeability[:, :-1] + permeability[:, 1:], 1.0e-12)
        * inverse_h2
    )
    north_faces = (
        2.0
        * permeability[:-1, :]
        * permeability[1:, :]
        / np.maximum(permeability[:-1, :] + permeability[1:, :], 1.0e-12)
        * inverse_h2
    )
    diagonal = np.zeros((nx, nx), dtype=np.float64)
    diagonal[:, :-1] += east_faces
    diagonal[:, 1:] += east_faces
    diagonal[:-1, :] += north_faces
    diagonal[1:, :] += north_faces
    # Boundary cell centres are h/2 from the zero-Dirichlet boundary.
    diagonal[:, 0] += 2.0 * permeability[:, 0] * inverse_h2
    diagonal[:, -1] += 2.0 * permeability[:, -1] * inverse_h2
    diagonal[0, :] += 2.0 * permeability[0, :] * inverse_h2
    diagonal[-1, :] += 2.0 * permeability[-1, :] * inverse_h2

    point_count = nx * nx
    east_diagonal = np.zeros(point_count - 1, dtype=np.float64)
    valid_east = np.arange(point_count - 1) % nx != nx - 1
    east_diagonal[valid_east] = -east_faces.reshape(-1)
    north_diagonal = -north_faces.reshape(-1)
    matrix = diags(
        [
            north_diagonal,
            east_diagonal,
            diagonal.reshape(-1),
            east_diagonal,
            north_diagonal,
        ],
        offsets=[-nx, -1, 0, 1, nx],
        shape=(point_count, point_count),
        format="csr",
    )
    forcing = np.ones(point_count, dtype=np.float64)
    return matrix, forcing


def solve_darcy(log_permeability: np.ndarray) -> np.ndarray:
    matrix, forcing = darcy_system(log_permeability)
    solution = np.asarray(spsolve(matrix, forcing), dtype=np.float64)
    if not np.isfinite(solution).all():
        raise FloatingPointError("Darcy solver produced non-finite values")
    return solution.astype(np.float32)


def solve_in_batches(
    flattened_fields: np.ndarray,
    nx: int,
    batch_size: int,
) -> np.ndarray:
    fields = np.asarray(flattened_fields, dtype=np.float32)
    output = np.empty_like(fields, dtype=np.float32)
    for start in range(0, int(fields.shape[0]), int(batch_size)):
        stop = min(start + int(batch_size), int(fields.shape[0]))
        print(f"Solving Darcy samples {start}:{stop}/{fields.shape[0]}", flush=True)
        for index in range(start, stop):
            output[index] = solve_darcy(fields[index].reshape(nx, nx))
    return output


def generate_dataset(args: argparse.Namespace) -> Path:
    started_at = time.time()
    output = Path(args.output)
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(f"Refusing to overwrite existing Darcy evidence: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    train_counts = counts_from_probabilities(
        int(args.train_n), IMBALANCE_PROFILES[args.imbalance]
    )
    val_counts = balanced_counts(int(args.val_n), len(REGIME_NAMES))
    test_counts = balanced_counts(int(args.test_n), len(REGIME_NAMES))
    train_a, train_regime = sample_split(train_counts, int(args.nx), int(args.seed))
    val_a, val_regime = sample_split(val_counts, int(args.nx), int(args.seed) + 1)
    test_a, test_regime = sample_split(test_counts, int(args.nx), int(args.seed) + 2)
    all_inputs = np.concatenate([train_a, val_a, test_a], axis=0)
    all_solutions = solve_in_batches(all_inputs, int(args.nx), int(args.solver_batch_size))
    train_end = int(train_a.shape[0])
    val_end = train_end + int(val_a.shape[0])
    coordinates = (np.arange(int(args.nx), dtype=np.float32) + 0.5) / float(args.nx)
    yy, xx = np.meshgrid(coordinates, coordinates, indexing="ij")
    model_coordinates = np.column_stack([xx.reshape(-1), yy.reshape(-1)]).astype(np.float32)
    np.savez_compressed(
        output,
        x=model_coordinates,
        input_field_dim=np.asarray(int(args.nx) ** 2, dtype=np.int64),
        input_field_shape=np.asarray([int(args.nx), int(args.nx)], dtype=np.int64),
        train_a=train_a,
        train_u=all_solutions[:train_end],
        train_regime=train_regime,
        val_a=val_a,
        val_u=all_solutions[train_end:val_end],
        val_regime=val_regime,
        test_a=test_a,
        test_u=all_solutions[val_end:],
        test_regime=test_regime,
    )
    metadata = {
        "version": "tailrisk_darcy_v1",
        "equation": "-div(exp(m) grad(u)) = 1; u=0 on boundary",
        "discretization": "cell-centered harmonic finite volume",
        "model_input": "log_permeability_m",
        "seed": int(args.seed),
        "imbalance": args.imbalance,
        "train_counts": train_counts.tolist(),
        "val_counts": val_counts.tolist(),
        "test_counts": test_counts.tolist(),
        "regime_names": REGIME_NAMES,
        "regime_specs": REGIME_SPECS,
        "log_permeability_clip": [-4.0, 4.0],
        "nx": int(args.nx),
        "forcing": 1.0,
        "boundary_condition": "homogeneous_dirichlet",
        "elapsed_seconds": float(time.time() - started_at),
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved Darcy dataset: {output}", flush=True)
    print(f"Elapsed: {metadata['elapsed_seconds'] / 60.0:.2f} min", flush=True)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="tailrisk_al/data/darcy_medium_seed42.npz")
    parser.add_argument("--imbalance", choices=sorted(IMBALANCE_PROFILES), default="medium")
    parser.add_argument("--train_n", type=int, default=10000)
    parser.add_argument("--val_n", type=int, default=1000)
    parser.add_argument("--test_n", type=int, default=1000)
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--solver_batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    generate_dataset(parse_args())
