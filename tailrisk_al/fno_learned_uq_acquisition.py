"""FNO Learned-UQ probe training and input-only uncertainty acquisition."""
from __future__ import annotations

import time

import numpy as np
import torch

from tailrisk_al.fno_model import seed_everything
from tailrisk_al.fno_predictive_uq import PredictiveUQFNO, gaussian_function_nll, predict_uq


def top_uncertainty(candidate_ids: np.ndarray, log_sigma: np.ndarray, total: int) -> np.ndarray:
    candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
    log_sigma = np.asarray(log_sigma)
    if candidate_ids.ndim != 1 or log_sigma.shape != candidate_ids.shape:
        raise ValueError("Candidate IDs and UQ scores must be aligned vectors")
    if len(np.unique(candidate_ids)) != len(candidate_ids):
        raise ValueError("Duplicate candidate IDs")
    if not np.isfinite(log_sigma).all() or total < 0 or total > len(candidate_ids):
        raise ValueError("Invalid UQ values or query size")
    chosen = np.lexsort((candidate_ids, -log_sigma))[:int(total)]
    return np.sort(candidate_ids[chosen])


def train_probe(model: PredictiveUQFNO, train_a: np.ndarray, train_u: np.ndarray,
                selected: np.ndarray, input_mean: np.ndarray, input_std: np.ndarray,
                config, seed: int, device: torch.device) -> dict:
    """Train a fresh, last-epoch FNO-UQ probe on queried labels only."""
    selected = np.asarray(selected, dtype=np.int64)
    if selected.ndim != 1 or not len(selected) or len(np.unique(selected)) != len(selected):
        raise ValueError("Invalid queried training indices")
    seed_everything(seed)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.learning_rate),
                                  weight_decay=float(config.weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(config.epochs)))
    rng = np.random.default_rng(int(seed))
    history = []
    started = time.perf_counter()

    for epoch in range(1, int(config.epochs) + 1):
        model.train()
        order = rng.permutation(len(selected))
        losses = []
        for offset in range(0, len(order), int(config.batch_size)):
            local = order[offset:offset + int(config.batch_size)]
            ids = selected[local]
            a = ((train_a[ids] - input_mean) / input_std).astype(np.float32)
            u = train_u[ids].astype(np.float32)
            optimizer.zero_grad(set_to_none=True)
            mean, log_sigma = model(torch.from_numpy(a).to(device))
            loss = gaussian_function_nll(mean, log_sigma, torch.from_numpy(u).to(device))
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if not torch.isfinite(norm):
                raise FloatingPointError(f"Nonfinite FNO-UQ gradient at epoch {epoch}")
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        row = {"epoch": epoch, "train_nll": float(np.mean(losses))}
        history.append(row)

    return {
        "seed": int(seed), "n": int(len(selected)), "config": config.to_dict(),
        "history": history, "checkpoint_rule": "last_epoch; no validation checkpoint selection",
        "optimizer": "fresh AdamW; cosine schedule; moments reset each query round",
        "gradient_updates": int(config.epochs) * int(np.ceil(len(selected) / int(config.batch_size))),
        "elapsed_seconds": time.perf_counter() - started,
    }


def query(model: PredictiveUQFNO, train_a: np.ndarray, candidate_ids: np.ndarray,
          input_mean: np.ndarray, input_std: np.ndarray, batch_size: int,
          total: int, device: torch.device):
    """Select solely by predicted function-level log sigma; candidate labels are absent."""
    candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
    _, scores = predict_uq(model, train_a[candidate_ids], input_mean, input_std,
                           batch_size, device)
    return top_uncertainty(candidate_ids, scores, total), scores
