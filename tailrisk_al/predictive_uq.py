"""Isolated NLL probe for the predictive-UQ comparator, not Error-Guided AL."""
from __future__ import annotations

import time
import numpy as np
import torch
from torch import nn

from tailrisk_al.model import DeepONet1D, MLP, TrainConfig, seed_everything

METHODS = ("predictive_uq_topk", "predictive_uq_relative_topk")
LOG_SIGMA_MIN, LOG_SIGMA_MAX = -12.0, 6.0
PREDICTED_RMS_FLOOR = 1e-8


class PredictiveUQ(nn.Module):
    """Original mean architecture plus a scalar log-sigma head on branch features."""
    def __init__(self, branch_dim, trunk_dim, config):
        super().__init__()
        self.mean = DeepONet1D(branch_dim, config.width, config.depth, config.latent_dim, trunk_dim)
        self.scale = MLP(config.latent_dim, 1, config.width, 2)
        # Same finite starting scale for every task; no data-dependent tuning.
        nn.init.zeros_(self.scale.net[-1].weight)
        nn.init.zeros_(self.scale.net[-1].bias)

    def forward(self, inputs, x):
        if x.ndim == 1:
            x = x[:, None]
        branch = self.mean.branch(inputs)
        trunk = self.mean.trunk(x)
        mu = torch.einsum("bd,nd->bn", branch, trunk)/np.sqrt(branch.shape[-1])+self.mean.bias
        raw = self.scale(branch).squeeze(-1)
        return mu, raw.clamp(LOG_SIGMA_MIN, LOG_SIGMA_MAX), raw


def gaussian_nll(mu, target, log_sigma):
    """Mean pointwise Gaussian NLL, omitting log(sqrt(2*pi)); scalar sigma/field."""
    if mu.shape != target.shape or log_sigma.shape != (len(mu),):
        raise ValueError("NLL shape mismatch")
    mse = (mu-target).square().mean(dim=1)
    return (0.5*mse*torch.exp(-2*log_sigma)+log_sigma).mean()


def score_candidates(sigma, predicted_rms, method):
    sigma, rms = np.asarray(sigma, dtype=float), np.asarray(predicted_rms, dtype=float)
    if sigma.ndim != 1 or rms.shape != sigma.shape:
        raise ValueError("Expected one scale and one predicted RMS per candidate")
    if not np.isfinite(sigma).all() or not np.isfinite(rms).all() or (sigma <= 0).any() or (rms < 0).any():
        raise ValueError("Invalid predictive scale or RMS")
    if method not in METHODS:
        raise ValueError(method)
    return sigma if method == METHODS[0] else sigma/np.maximum(rms, PREDICTED_RMS_FLOOR)


def select_topk(candidates, sigma, predicted_rms, method, count=256):
    candidates = np.asarray(candidates, dtype=np.int64)
    scores = score_candidates(sigma, predicted_rms, method)
    if len(candidates) != len(scores) or len(np.unique(candidates)) != len(candidates) or not 0 < count <= len(candidates):
        raise ValueError("Invalid candidate set or query count")
    order = np.lexsort((candidates, -scores))
    return np.sort(candidates[order[:count]]), scores


def train_probe(labeled_a, labeled_u, x, input_mean, input_std, config: TrainConfig, seed, device):
    """Accept ONLY queried labels; no pool truth, validation or test argument."""
    a, u = np.asarray(labeled_a), np.asarray(labeled_u)
    if a.ndim != 2 or u.ndim != 2 or len(a) != len(u) or not len(a):
        raise ValueError("Invalid labeled arrays")
    if not np.isfinite(a).all() or not np.isfinite(u).all():
        raise ValueError("Nonfinite queried training data")
    seed_everything(seed)
    started = time.perf_counter()
    model = PredictiveUQ(a.shape[1], 1 if np.asarray(x).ndim == 1 else x.shape[1], config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    coords = torch.as_tensor(x, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(1, config.epochs+1):
        model.train()
        losses, hits, examples = [], 0, 0
        order = rng.permutation(len(a))
        for start in range(0, len(a), config.batch_size):
            ids = order[start:start+config.batch_size]
            inputs = torch.as_tensor(((a[ids]-input_mean)/input_std).astype(np.float32), device=device)
            target = torch.as_tensor(u[ids], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            mu, log_sigma, raw = model(inputs, coords)
            loss = gaussian_nll(mu, target, log_sigma)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite UQ NLL; preserve failure, do not retune")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError("Nonfinite UQ parameters")
            losses.append(float(loss.detach().cpu())*len(ids))
            hits += int(((raw <= LOG_SIGMA_MIN) | (raw >= LOG_SIGMA_MAX)).sum().item())
            examples += len(ids)
        scheduler.step()
        record = dict(epoch=epoch, nll=sum(losses)/examples, log_sigma_clamp_fraction=hits/examples)
        history.append(record)
        if epoch == 1 or epoch == config.epochs or epoch % config.log_every == 0:
            print(record, flush=True)
    return model, dict(config=config.to_dict(), seed=seed, epochs=config.epochs,
                       checkpoint_rule="last_epoch_no_validation", history=history,
                       train_count=len(a), parameter_count=sum(p.numel() for p in model.parameters()),
                       elapsed_seconds=time.perf_counter()-started)


@torch.no_grad()
def predict_uq(model, inputs, x, input_mean, input_std, batch_size, device):
    model.eval()
    coords = torch.as_tensor(x, dtype=torch.float32, device=device)
    means, logs, raw_logs = [], [], []
    for start in range(0, len(inputs), batch_size):
        a = ((inputs[start:start+batch_size]-input_mean)/input_std).astype(np.float32)
        mu, log_sigma, raw = model(torch.as_tensor(a, device=device), coords)
        means.append(mu.cpu().numpy()); logs.append(log_sigma.cpu().numpy()); raw_logs.append(raw.cpu().numpy())
    mu, logs, raw = np.concatenate(means), np.concatenate(logs), np.concatenate(raw_logs)
    if not all(np.isfinite(v).all() for v in (mu, logs, raw)):
        raise FloatingPointError("Nonfinite UQ prediction")
    rms = np.sqrt(np.mean(mu.astype(float)**2, axis=1))
    return mu, np.exp(logs.astype(float)), rms, raw


def validation_diagnostics(mu, target, sigma):
    """Post-selection only. Never used by fitting, checkpoint choice or selection."""
    from scipy.stats import spearmanr
    error = mu.astype(float)-target.astype(float)
    rmse = np.sqrt(np.mean(error**2, axis=1))
    reference_rms = np.sqrt(np.mean(target.astype(float)**2, axis=1))
    predicted_rms = np.sqrt(np.mean(mu.astype(float)**2, axis=1))
    relative_score = score_candidates(sigma, predicted_rms, METHODS[1])
    true_relative = np.linalg.norm(error, axis=1)/np.maximum(np.linalg.norm(target.astype(float), axis=1), 1e-8)
    def correlation(a, b):
        return float(spearmanr(a, b).statistic) if np.ptp(a) > 0 and np.ptp(b) > 0 else None
    return dict(absolute_score_rmse_spearman=correlation(sigma, rmse),
                relative_score_error_spearman=correlation(relative_score, true_relative),
                standardized_mse=float(np.mean((error/sigma[:,None])**2)),
                **{f"pointwise_coverage_{k}sigma": float(np.mean(abs(error) <= k*sigma[:,None])) for k in (1,2,3)},
                predicted_rms_floor_fraction=float(np.mean(predicted_rms <= PREDICTED_RMS_FLOOR)),
                reference_rms_min=float(reference_rms.min()),
                scope="Fixed validation set, after selection; descriptive, not independent recalibration.")
