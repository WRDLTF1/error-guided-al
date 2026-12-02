"""Generate a long-tailed parametric Combined Equation benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tailrisk_al.burgers_data import (
    IMBALANCE_PROFILES,
    balanced_counts,
    counts_from_probabilities,
)


REGIME_NAMES = [
    "diffusion_dominant",
    "advection_diffusion",
    "nonlinear_burgers",
    "dispersive_kdv",
    "mixed_transition",
]

# Ranges follow the overall AL4PDE CE parameter box:
# alpha in [0, 3], beta in [0, 0.4], gamma in [0, 1].
PARAMETER_RANGES = np.asarray(
    [
        [[0.00, 0.40], [0.25, 0.40], [0.00, 0.05]],
        [[0.50, 1.50], [0.15, 0.35], [0.00, 0.10]],
        [[1.50, 3.00], [0.02, 0.12], [0.00, 0.08]],
        [[1.50, 3.00], [0.00, 0.03], [0.45, 1.00]],
        [[1.50, 3.00], [0.03, 0.15], [0.15, 0.60]],
    ],
    dtype=np.float64,
)


def sample_initial_condition(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    values = np.zeros_like(x, dtype=np.float64)
    length = float(x[-1] + (x[1] - x[0]))
    for _ in range(5):
        frequency = int(rng.integers(1, 4))
        amplitude = float(rng.uniform(-0.40, 0.40))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        values += amplitude * np.sin(2.0 * np.pi * frequency * x / length + phase)
    values -= values.mean()
    return values.astype(np.float32)


def sample_split(
    counts: np.ndarray,
    x: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    initial_conditions = []
    parameters = []
    labels = []
    for regime, count in enumerate(np.asarray(counts, dtype=np.int64).tolist()):
        ranges = PARAMETER_RANGES[regime]
        for _ in range(int(count)):
            initial_conditions.append(sample_initial_condition(x, rng))
            parameters.append(rng.uniform(ranges[:, 0], ranges[:, 1]))
            labels.append(regime)
    order = rng.permutation(len(labels))
    return (
        np.asarray(initial_conditions, dtype=np.float32)[order],
        np.asarray(parameters, dtype=np.float32)[order],
        np.asarray(labels, dtype=np.int64)[order],
    )


def etd_coefficients(linear: np.ndarray, dt: float) -> tuple[np.ndarray, ...]:
    linear = np.asarray(linear, dtype=np.complex128)
    exp_full = np.exp(float(dt) * linear)
    exp_half = np.exp(0.5 * float(dt) * linear)
    roots = np.exp(1j * np.pi * (np.arange(1, 17, dtype=np.float64) - 0.5) / 16.0)
    lr = float(dt) * linear[..., None] + roots[None, None, :]
    q = float(dt) * np.mean((np.exp(lr / 2.0) - 1.0) / lr, axis=-1)
    f1 = float(dt) * np.mean(
        (-4.0 - lr + np.exp(lr) * (4.0 - 3.0 * lr + lr**2)) / lr**3,
        axis=-1,
    )
    f2 = float(dt) * np.mean(
        (2.0 + lr + np.exp(lr) * (-2.0 + lr)) / lr**3,
        axis=-1,
    )
    f3 = float(dt) * np.mean(
        (-4.0 - 3.0 * lr - lr**2 + np.exp(lr) * (4.0 - lr)) / lr**3,
        axis=-1,
    )
    return exp_full, exp_half, q, f1, f2, f3


def solve_ce_batch(
    initial: np.ndarray,
    parameters: np.ndarray,
    length: float,
    final_time: float,
    dt: float,
) -> np.ndarray:
    """Solve u_t + d_x(alpha*u^2 - beta*u_x + gamma*u_xx) = 0."""
    initial = np.asarray(initial, dtype=np.float64)
    parameters = np.asarray(parameters, dtype=np.float64)
    if initial.ndim != 2 or parameters.shape != (initial.shape[0], 3):
        raise ValueError("Expected initial [batch,nx] and parameters [batch,3]")
    nx = int(initial.shape[1])
    steps = max(1, int(np.ceil(float(final_time) / float(dt))))
    dt = float(final_time) / steps
    wave_numbers = 2.0 * np.pi * np.fft.fftfreq(nx, d=float(length) / nx)
    modes = np.fft.fftfreq(nx) * nx
    dealias = (np.abs(modes) <= nx / 3.0).astype(np.float64)
    alpha = parameters[:, 0:1]
    beta = parameters[:, 1:2]
    gamma = parameters[:, 2:3]
    linear = -beta * wave_numbers[None, :] ** 2 + 1j * gamma * wave_numbers[None, :] ** 3
    exp_full, exp_half, q, f1, f2, f3 = etd_coefficients(linear, dt)
    spectrum = np.fft.fft(initial, axis=1)

    def nonlinear(value: np.ndarray) -> np.ndarray:
        physical = np.fft.ifft(value, axis=1).real
        result = -1j * alpha * wave_numbers[None, :] * np.fft.fft(physical**2, axis=1)
        return result * dealias[None, :]

    for _ in range(steps):
        nv = nonlinear(spectrum)
        a = exp_half * spectrum + q * nv
        na = nonlinear(a)
        b = exp_half * spectrum + q * na
        nb = nonlinear(b)
        c = exp_half * a + q * (2.0 * nb - nv)
        nc = nonlinear(c)
        spectrum = exp_full * spectrum + f1 * nv + 2.0 * f2 * (na + nb) + f3 * nc

    solution = np.fft.ifft(spectrum, axis=1).real
    if not np.isfinite(solution).all():
        raise FloatingPointError("CE solver produced non-finite values")
    return solution.astype(np.float32)


def solve_in_batches(
    initial: np.ndarray,
    parameters: np.ndarray,
    length: float,
    final_time: float,
    dt: float,
    batch_size: int,
) -> np.ndarray:
    result = np.empty_like(initial, dtype=np.float32)
    for start in range(0, int(initial.shape[0]), int(batch_size)):
        stop = min(start + int(batch_size), int(initial.shape[0]))
        result[start:stop] = solve_ce_batch(
            initial[start:stop],
            parameters[start:stop],
            length,
            final_time,
            dt,
        )
        print(f"  solved {stop}/{initial.shape[0]}", flush=True)
    return result


def generate_dataset(args: argparse.Namespace) -> Path:
    start_time = time.time()
    physical_x = np.linspace(
        0.0, float(args.length), int(args.nx), endpoint=False, dtype=np.float32
    )
    model_x = (physical_x / float(args.length)).astype(np.float32)
    train_counts = counts_from_probabilities(args.train_n, IMBALANCE_PROFILES[args.imbalance])
    val_counts = balanced_counts(args.val_n)
    test_counts = balanced_counts(args.test_n)
    print(f"train counts: {train_counts.tolist()}", flush=True)
    print(f"val counts:   {val_counts.tolist()}", flush=True)
    print(f"test counts:  {test_counts.tolist()}", flush=True)

    train_ic, train_params, train_regime = sample_split(train_counts, physical_x, args.seed)
    val_ic, val_params, val_regime = sample_split(val_counts, physical_x, args.seed + 1)
    test_ic, test_params, test_regime = sample_split(test_counts, physical_x, args.seed + 2)
    all_ic = np.concatenate([train_ic, val_ic, test_ic], axis=0)
    all_params = np.concatenate([train_params, val_params, test_params], axis=0)
    all_solutions = solve_in_batches(
        all_ic,
        all_params,
        args.length,
        args.final_time,
        args.dt,
        args.solver_batch_size,
    )
    train_end = int(args.train_n)
    val_end = train_end + int(args.val_n)
    train_a = np.concatenate([train_ic, train_params], axis=1).astype(np.float32)
    val_a = np.concatenate([val_ic, val_params], axis=1).astype(np.float32)
    test_a = np.concatenate([test_ic, test_params], axis=1).astype(np.float32)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        x=model_x,
        physical_x=physical_x,
        input_field_dim=np.asarray(args.nx, dtype=np.int64),
        train_a=train_a,
        train_ic=train_ic,
        train_params=train_params,
        train_u=all_solutions[:train_end],
        train_regime=train_regime,
        val_a=val_a,
        val_ic=val_ic,
        val_params=val_params,
        val_u=all_solutions[train_end:val_end],
        val_regime=val_regime,
        test_a=test_a,
        test_ic=test_ic,
        test_params=test_params,
        test_u=all_solutions[val_end:],
        test_regime=test_regime,
    )
    metadata = {
        "version": "tailrisk_ce_v1",
        "equation": "u_t + d_x(alpha*u^2 - beta*u_x + gamma*u_xx) = 0",
        "seed": int(args.seed),
        "imbalance": args.imbalance,
        "train_counts": train_counts.tolist(),
        "val_counts": val_counts.tolist(),
        "test_counts": test_counts.tolist(),
        "regime_names": REGIME_NAMES,
        "parameter_ranges": PARAMETER_RANGES.tolist(),
        "nx": int(args.nx),
        "length": float(args.length),
        "final_time": float(args.final_time),
        "dt": float(args.dt),
        "elapsed_seconds": float(time.time() - start_time),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved dataset: {output}", flush=True)
    print(f"Elapsed: {metadata['elapsed_seconds'] / 60.0:.2f} min", flush=True)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="tailrisk_al/data/ce_pilot_seed42.npz")
    parser.add_argument("--imbalance", choices=sorted(IMBALANCE_PROFILES), default="medium")
    parser.add_argument("--train_n", type=int, default=1600)
    parser.add_argument("--val_n", type=int, default=250)
    parser.add_argument("--test_n", type=int, default=250)
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--length", type=float, default=16.0)
    parser.add_argument("--final_time", type=float, default=4.0)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--solver_batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    generate_dataset(parse_args())
