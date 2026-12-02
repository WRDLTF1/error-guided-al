"""Generate a standalone long-tailed viscous Burgers benchmark."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


IMBALANCE_PROFILES = {
    "mild": np.asarray([0.35, 0.25, 0.18, 0.13, 0.09], dtype=np.float64),
    "medium": np.asarray([0.50, 0.25, 0.12, 0.08, 0.05], dtype=np.float64),
    "severe": np.asarray([0.70, 0.15, 0.07, 0.05, 0.03], dtype=np.float64),
}

REGIME_NAMES = [
    "smooth_low_gradient",
    "smooth_high_amplitude",
    "persistent_multiscale",
    "localized_steep",
    "mixed_near_shock",
]


@dataclass(frozen=True)
class BurgersDataset:
    x: np.ndarray
    input_field_dim: int
    train_a: np.ndarray
    train_u: np.ndarray
    train_regime: np.ndarray
    val_a: np.ndarray
    val_u: np.ndarray
    val_regime: np.ndarray
    test_a: np.ndarray
    test_u: np.ndarray
    test_regime: np.ndarray
    input_field_shape: tuple[int, ...] = ()


def counts_from_probabilities(total: int, probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities = probabilities / probabilities.sum()
    raw = probabilities * int(total)
    counts = np.floor(raw).astype(np.int64)
    order = np.argsort(raw - counts)[::-1]
    for index in order[: int(total) - int(counts.sum())]:
        counts[index] += 1
    return counts


def balanced_counts(total: int, groups: int = 5) -> np.ndarray:
    counts = np.full(int(groups), int(total) // int(groups), dtype=np.int64)
    counts[: int(total) - int(counts.sum())] += 1
    return counts


def periodic_gaussian(x: np.ndarray, center: float, width: float) -> np.ndarray:
    distance = np.abs(x - float(center))
    distance = np.minimum(distance, 1.0 - distance)
    return np.exp(-0.5 * (distance / float(width)) ** 2)


def add_sines(
    values: np.ndarray,
    x: np.ndarray,
    rng: np.random.Generator,
    count: int,
    frequency_low: int,
    frequency_high: int,
    amplitude_low: float,
    amplitude_high: float,
) -> None:
    for _ in range(int(count)):
        frequency = int(rng.integers(int(frequency_low), int(frequency_high) + 1))
        amplitude = float(rng.uniform(float(amplitude_low), float(amplitude_high)))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        values += amplitude * np.sin(2.0 * np.pi * frequency * x + phase)


def sample_initial_condition(regime: int, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    values = np.zeros_like(x, dtype=np.float64)
    if regime == 0:
        add_sines(values, x, rng, rng.integers(1, 3), 1, 2, 0.20, 0.50)
        target = rng.uniform(0.60, 1.00)
        offset = rng.uniform(-0.03, 0.03)
    elif regime == 1:
        add_sines(values, x, rng, rng.integers(1, 4), 1, 4, 0.35, 0.95)
        target = rng.uniform(1.30, 2.30)
        offset = rng.uniform(-0.05, 0.05)
    elif regime == 2:
        add_sines(values, x, rng, 1, 1, 2, 0.45, 0.90)
        add_sines(values, x, rng, rng.integers(2, 6), 3, 10, 0.10, 0.40)
        target = rng.uniform(1.20, 2.10)
        offset = rng.uniform(-0.05, 0.05)
    elif regime == 3:
        add_sines(values, x, rng, rng.integers(1, 4), 1, 5, 0.15, 0.50)
        for _ in range(int(rng.integers(2, 5))):
            values += rng.uniform(-1.4, 1.4) * periodic_gaussian(
                x, rng.uniform(0.0, 1.0), rng.uniform(0.018, 0.055)
            )
        target = rng.uniform(1.50, 2.60)
        offset = rng.uniform(-0.08, 0.08)
    elif regime == 4:
        add_sines(values, x, rng, 1, 1, 2, 0.65, 1.10)
        add_sines(values, x, rng, rng.integers(3, 7), 4, 12, 0.12, 0.45)
        for _ in range(int(rng.integers(2, 5))):
            values += rng.uniform(-1.5, 1.5) * periodic_gaussian(
                x, rng.uniform(0.0, 1.0), rng.uniform(0.015, 0.050)
            )
        target = rng.uniform(2.00, 3.20)
        offset = rng.uniform(-0.12, 0.12)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    values -= values.mean()
    maximum = max(float(np.max(np.abs(values))), 1.0e-8)
    return (values * (float(target) / maximum) + float(offset)).astype(np.float32)


def sample_split(counts: np.ndarray, x: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    inputs = []
    labels = []
    for regime, count in enumerate(np.asarray(counts, dtype=np.int64).tolist()):
        for _ in range(int(count)):
            inputs.append(sample_initial_condition(regime, x, rng))
            labels.append(regime)
    order = rng.permutation(len(inputs))
    return np.asarray(inputs, dtype=np.float32)[order], np.asarray(labels, dtype=np.int64)[order]


def sample_regime_bank(
    regime: int,
    count: int,
    x: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Generate a deterministic, profile-independent extension bank for one regime."""
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), 104729, int(regime)])
    )
    return np.stack(
        [sample_initial_condition(regime, x, rng) for _ in range(int(count))],
        axis=0,
    ).astype(np.float32)


def assemble_nested_training_pool(
    anchor_a: np.ndarray,
    anchor_u: np.ndarray,
    anchor_regime: np.ndarray,
    target_counts: np.ndarray,
    extra_inputs: dict[int, np.ndarray],
    extra_solutions: dict[int, np.ndarray],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice an anchored per-regime bank so profile sample sets are nested."""
    target_counts = np.asarray(target_counts, dtype=np.int64)
    if target_counts.shape != (len(REGIME_NAMES),) or np.any(target_counts < 0):
        raise ValueError(f"Invalid target counts: {target_counts}")
    anchor_a = np.asarray(anchor_a, dtype=np.float32)
    anchor_u = np.asarray(anchor_u, dtype=np.float32)
    anchor_regime = np.asarray(anchor_regime, dtype=np.int64)
    if anchor_a.shape != anchor_u.shape or anchor_a.shape[0] != anchor_regime.size:
        raise ValueError("Anchor inputs, solutions, and regimes are inconsistent")

    selected_a = []
    selected_u = []
    selected_regime = []
    for regime, desired in enumerate(target_counts.tolist()):
        anchor_indices = np.flatnonzero(anchor_regime == regime)
        order_rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), 8731, int(regime)])
        )
        anchor_indices = anchor_indices[order_rng.permutation(anchor_indices.size)]
        anchor_n = min(int(desired), int(anchor_indices.size))
        if anchor_n:
            chosen = anchor_indices[:anchor_n]
            selected_a.append(anchor_a[chosen])
            selected_u.append(anchor_u[chosen])
            selected_regime.append(np.full(anchor_n, regime, dtype=np.int64))

        extra_n = int(desired) - anchor_n
        if extra_n:
            regime_inputs = np.asarray(extra_inputs.get(regime, []), dtype=np.float32)
            regime_solutions = np.asarray(extra_solutions.get(regime, []), dtype=np.float32)
            if (
                regime_inputs.ndim != 2
                or regime_solutions.shape != regime_inputs.shape
                or regime_inputs.shape[0] < extra_n
                or regime_inputs.shape[1:] != anchor_a.shape[1:]
            ):
                raise ValueError(
                    f"Regime {regime} needs {extra_n} consistent extension samples"
                )
            selected_a.append(regime_inputs[:extra_n])
            selected_u.append(regime_solutions[:extra_n])
            selected_regime.append(np.full(extra_n, regime, dtype=np.int64))

    train_a = np.concatenate(selected_a, axis=0).astype(np.float32)
    train_u = np.concatenate(selected_u, axis=0).astype(np.float32)
    train_regime = np.concatenate(selected_regime, axis=0)
    shuffle_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 16127]))
    order = shuffle_rng.permutation(train_a.shape[0])
    return train_a[order], train_u[order], train_regime[order]


def etd_coefficients(k: np.ndarray, viscosity: float, dt: float) -> tuple[np.ndarray, ...]:
    linear = -float(viscosity) * k**2
    exp_full = np.exp(float(dt) * linear)
    exp_half = np.exp(0.5 * float(dt) * linear)
    roots = np.exp(1j * np.pi * (np.arange(1, 17, dtype=np.float64) - 0.5) / 16.0)
    lr = float(dt) * linear[:, None] + roots[None, :]
    q = float(dt) * np.real(np.mean((np.exp(lr / 2.0) - 1.0) / lr, axis=1))
    f1 = float(dt) * np.real(
        np.mean((-4.0 - lr + np.exp(lr) * (4.0 - 3.0 * lr + lr**2)) / lr**3, axis=1)
    )
    f2 = float(dt) * np.real(
        np.mean((2.0 + lr + np.exp(lr) * (-2.0 + lr)) / lr**3, axis=1)
    )
    f3 = float(dt) * np.real(
        np.mean((-4.0 - 3.0 * lr - lr**2 + np.exp(lr) * (4.0 - lr)) / lr**3, axis=1)
    )
    return exp_full, exp_half, q, f1, f2, f3


def solve_burgers_batch(
    initial: np.ndarray,
    viscosity: float,
    final_time: float,
    dt: float,
) -> np.ndarray:
    initial = np.asarray(initial, dtype=np.float64)
    nx = int(initial.shape[1])
    steps = max(1, int(np.ceil(float(final_time) / float(dt))))
    dt = float(final_time) / steps
    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=1.0 / nx)
    modes = np.fft.fftfreq(nx) * nx
    dealias = (np.abs(modes) <= nx / 3.0).astype(np.float64)
    exp_full, exp_half, q, f1, f2, f3 = etd_coefficients(k, viscosity, dt)
    spectrum = np.fft.fft(initial, axis=1)

    def nonlinear(value: np.ndarray) -> np.ndarray:
        physical = np.fft.ifft(value, axis=1).real
        result = -0.5j * k[None, :] * np.fft.fft(physical**2, axis=1)
        return result * dealias[None, :]

    for _ in range(steps):
        nv = nonlinear(spectrum)
        a = exp_half[None, :] * spectrum + q[None, :] * nv
        na = nonlinear(a)
        b = exp_half[None, :] * spectrum + q[None, :] * na
        nb = nonlinear(b)
        c = exp_half[None, :] * a + q[None, :] * (2.0 * nb - nv)
        nc = nonlinear(c)
        spectrum = (
            exp_full[None, :] * spectrum
            + f1[None, :] * nv
            + 2.0 * f2[None, :] * (na + nb)
            + f3[None, :] * nc
        )
    solution = np.fft.ifft(spectrum, axis=1).real
    if not np.isfinite(solution).all():
        raise FloatingPointError("Burgers solver produced non-finite values")
    return solution.astype(np.float32)


def solve_in_batches(
    initial: np.ndarray,
    viscosity: float,
    final_time: float,
    dt: float,
    batch_size: int,
) -> np.ndarray:
    result = np.empty_like(initial, dtype=np.float32)
    for start in range(0, int(initial.shape[0]), int(batch_size)):
        stop = min(start + int(batch_size), int(initial.shape[0]))
        result[start:stop] = solve_burgers_batch(initial[start:stop], viscosity, final_time, dt)
        print(f"  solved {stop}/{initial.shape[0]}", flush=True)
    return result


def generate_dataset(args: argparse.Namespace) -> Path:
    start_time = time.time()
    x = np.linspace(0.0, 1.0, int(args.nx), endpoint=False, dtype=np.float32)
    train_counts = counts_from_probabilities(args.train_n, IMBALANCE_PROFILES[args.imbalance])
    val_counts = balanced_counts(args.val_n)
    test_counts = balanced_counts(args.test_n)
    print(f"train counts: {train_counts.tolist()}")
    print(f"val counts:   {val_counts.tolist()}")
    print(f"test counts:  {test_counts.tolist()}")

    train_a, train_regime = sample_split(train_counts, x, args.seed)
    val_a, val_regime = sample_split(val_counts, x, args.seed + 1)
    test_a, test_regime = sample_split(test_counts, x, args.seed + 2)
    all_inputs = np.concatenate([train_a, val_a, test_a], axis=0)
    all_solutions = solve_in_batches(
        all_inputs,
        args.viscosity,
        args.final_time,
        args.dt,
        args.solver_batch_size,
    )
    train_end = int(args.train_n)
    val_end = train_end + int(args.val_n)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        x=x,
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
        "version": "tailrisk_burgers_v2",
        "seed": int(args.seed),
        "imbalance": args.imbalance,
        "train_counts": train_counts.tolist(),
        "val_counts": val_counts.tolist(),
        "test_counts": test_counts.tolist(),
        "regime_names": REGIME_NAMES,
        "nx": int(args.nx),
        "viscosity": float(args.viscosity),
        "final_time": float(args.final_time),
        "dt": float(args.dt),
        "elapsed_seconds": float(time.time() - start_time),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved dataset: {output}")
    print(f"Elapsed: {metadata['elapsed_seconds'] / 60.0:.2f} min")
    return output


def load_dataset(path: str | Path) -> BurgersDataset:
    data = np.load(path)
    input_field_dim = (
        int(np.asarray(data["input_field_dim"]).item())
        if "input_field_dim" in data.files
        else int(data["x"].size)
    )
    input_field_shape = (
        tuple(int(value) for value in np.asarray(data["input_field_shape"]).reshape(-1))
        if "input_field_shape" in data.files
        else (input_field_dim,)
    )
    if int(np.prod(input_field_shape)) != input_field_dim:
        raise ValueError(
            f"input_field_shape={input_field_shape} does not match input_field_dim={input_field_dim}"
        )
    return BurgersDataset(
        x=data["x"].astype(np.float32),
        input_field_dim=input_field_dim,
        train_a=data["train_a"].astype(np.float32),
        train_u=data["train_u"].astype(np.float32),
        train_regime=data["train_regime"].astype(np.int64),
        val_a=data["val_a"].astype(np.float32),
        val_u=data["val_u"].astype(np.float32),
        val_regime=data["val_regime"].astype(np.int64),
        test_a=data["test_a"].astype(np.float32),
        test_u=data["test_u"].astype(np.float32),
        test_regime=data["test_regime"].astype(np.int64),
        input_field_shape=input_field_shape,
    )


def generate_nested_profile_dataset(args: argparse.Namespace) -> Path:
    """Build mild/severe data around an existing medium anchor without relabeling it."""
    start_time = time.time()
    anchor_path = Path(args.anchor_dataset)
    output = Path(args.output)
    if output.resolve() == anchor_path.resolve():
        raise ValueError("Nested profile output must not overwrite its anchor dataset")
    if args.imbalance == "medium":
        raise ValueError("The completed medium anchor must be reused, not regenerated")
    metadata_path = anchor_path.with_suffix(".json")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing anchor metadata: {metadata_path}")
    anchor_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if anchor_metadata.get("version") != "tailrisk_burgers_v2":
        raise ValueError("Nested profiles require a version-2 Burgers medium anchor")
    if anchor_metadata.get("imbalance") != "medium":
        raise ValueError("Nested profiles must use a completed medium dataset as the anchor")
    if int(anchor_metadata.get("seed", -1)) != int(args.seed):
        raise ValueError("--seed must match the anchor dataset seed")

    anchor = load_dataset(anchor_path)
    expected_parameters = {
        "nx": int(args.nx),
        "viscosity": float(args.viscosity),
        "final_time": float(args.final_time),
        "dt": float(args.dt),
    }
    for key, requested in expected_parameters.items():
        anchored = anchor_metadata.get(key)
        if anchored is None or not np.isclose(float(anchored), float(requested)):
            raise ValueError(
                f"Nested profile parameter {key}={requested} does not match anchor {anchored}"
            )
    if int(anchor.train_a.shape[0]) != int(args.train_n):
        raise ValueError("Nested profile train_n must match the anchor pool size")
    if int(anchor.val_a.shape[0]) != int(args.val_n) or int(anchor.test_a.shape[0]) != int(
        args.test_n
    ):
        raise ValueError("Nested profile validation/test sizes must match the anchor")

    target_counts = counts_from_probabilities(
        int(args.train_n), IMBALANCE_PROFILES[args.imbalance]
    )
    anchor_counts = np.bincount(anchor.train_regime, minlength=len(REGIME_NAMES)).astype(
        np.int64
    )
    print(f"anchor counts: {anchor_counts.tolist()}")
    print(f"target counts: {target_counts.tolist()}")
    extra_inputs: dict[int, np.ndarray] = {}
    extra_solutions: dict[int, np.ndarray] = {}
    for regime, extra_n in enumerate(np.maximum(target_counts - anchor_counts, 0).tolist()):
        if not extra_n:
            continue
        print(f"Generating {extra_n} anchored extension samples for R{regime}", flush=True)
        regime_inputs = sample_regime_bank(regime, extra_n, anchor.x, int(args.seed))
        regime_solutions = solve_in_batches(
            regime_inputs,
            float(args.viscosity),
            float(args.final_time),
            float(args.dt),
            int(args.solver_batch_size),
        )
        extra_inputs[regime] = regime_inputs
        extra_solutions[regime] = regime_solutions

    train_a, train_u, train_regime = assemble_nested_training_pool(
        anchor.train_a,
        anchor.train_u,
        anchor.train_regime,
        target_counts,
        extra_inputs,
        extra_solutions,
        int(args.seed),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        x=anchor.x,
        train_a=train_a,
        train_u=train_u,
        train_regime=train_regime,
        val_a=anchor.val_a,
        val_u=anchor.val_u,
        val_regime=anchor.val_regime,
        test_a=anchor.test_a,
        test_u=anchor.test_u,
        test_regime=anchor.test_regime,
    )
    metadata = {
        "version": "tailrisk_burgers_v3_nested_profile",
        "seed": int(args.seed),
        "imbalance": args.imbalance,
        "anchor_dataset": anchor_path.as_posix(),
        "anchor_counts": anchor_counts.tolist(),
        "train_counts": target_counts.tolist(),
        "val_counts": np.bincount(
            anchor.val_regime, minlength=len(REGIME_NAMES)
        ).astype(int).tolist(),
        "test_counts": np.bincount(
            anchor.test_regime, minlength=len(REGIME_NAMES)
        ).astype(int).tolist(),
        "shared_anchor_validation_test": True,
        "nested_per_regime": True,
        "regime_names": REGIME_NAMES,
        **expected_parameters,
        "elapsed_seconds": float(time.time() - start_time),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved nested profile dataset: {output}")
    print(f"Elapsed: {metadata['elapsed_seconds'] / 60.0:.2f} min", flush=True)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="tailrisk_al/data/burgers_medium_seed42.npz")
    parser.add_argument("--imbalance", choices=sorted(IMBALANCE_PROFILES), default="medium")
    parser.add_argument("--train_n", type=int, default=10000)
    parser.add_argument("--val_n", type=int, default=1000)
    parser.add_argument("--test_n", type=int, default=1000)
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--viscosity", type=float, default=0.01)
    parser.add_argument("--final_time", type=float, default=0.5)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--solver_batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--anchor_dataset",
        help=(
            "Completed medium dataset used to create nested mild/severe pools. "
            "Its validation/test split and existing solved samples are reused."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.anchor_dataset:
        generate_nested_profile_dataset(arguments)
    else:
        generate_dataset(arguments)
