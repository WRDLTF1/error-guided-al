"""Function-level predictive UQ, adapted from Winovich et al. Appendix D.2.

The original mean-model code remains untouched. Fixed terminal outputs use
one log standard deviation per function, broadcast over the output vector.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from tailrisk_al.model import DeepONet1D, seed_everything


@dataclass(frozen=True)
class UQConfig:
    epochs: int = 1500
    batch_size: int = 32
    learning_rate: float = 2.5e-4
    learning_rate_decay: float = .99
    minimum_learning_rate: float = 5e-5
    weight_decay: float = 0.
    gradient_clip_norm: float = 5.
    eval_every: int = 50
    head_width: int = 128

    def to_dict(self):
        return asdict(self)


class PredictiveUQDeepONet(nn.Module):
    """Original mean plus a shared-early-branch SiLU scalar uncertainty head."""
    def __init__(self, mean_model: DeepONet1D, hidden_width: int = 128):
        super().__init__()
        self.mean_model = mean_model
        width = mean_model.branch.net[0].out_features
        self.uncertainty = nn.Sequential(nn.Linear(width, hidden_width), nn.SiLU(),
            nn.Linear(hidden_width, hidden_width), nn.SiLU(), nn.Linear(hidden_width, 1))
        # Explicit initialization, not fitted using candidate/validation labels.
        # mu starts exactly as the original mean; initial sigma is one.
        nn.init.zeros_(self.uncertainty[-1].weight)
        nn.init.zeros_(self.uncertainty[-1].bias)

    def forward(self, inputs, x):
        if x.ndim == 1:
            x = x[:, None]
        layers = self.mean_model.branch.net
        shared = layers[1](layers[0](inputs))
        branch = shared
        for layer in list(layers.children())[2:]:
            branch = layer(branch)
        trunk = self.mean_model.trunk(x)
        mu = torch.einsum("bd,nd->bn", branch, trunk)/math.sqrt(branch.shape[-1]) + self.mean_model.bias
        return mu, self.uncertainty(shared).squeeze(-1)


def create_model(branch_dim, trunk_dim, mean_config, seed, uq_config):
    seed_everything(seed)
    mean = DeepONet1D(branch_dim, mean_config["width"], mean_config["depth"], mean_config["latent_dim"], trunk_dim)
    # Separate head initialization does not alter the mean's initial weights.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + 32452843)
        model = PredictiveUQDeepONet(mean, uq_config.head_width)
    return model


def gaussian_nll(mu, log_sigma, target):
    """Gaussian NLL averaged over samples/locations, including the constant.

No energy normalization, detachment, variance clipping or importance weights.
The small loss reduction is evaluated in float64 to reduce exp overflow.
"""
    if mu.shape != target.shape or mu.ndim != 2 or log_sigma.shape != (mu.shape[0],):
        raise ValueError("Expected mu/target=(batch,coordinates), log_sigma=(batch,)")
    if not torch.isfinite(mu).all() or not torch.isfinite(target).all() or not torch.isfinite(log_sigma).all():
        raise FloatingPointError("Nonfinite Gaussian inputs")
    if (log_sigma.detach().abs() > 300.).any():
        raise FloatingPointError("Unsafe log sigma; stop without clipping/masking")
    s = log_sigma.double()
    mse = (mu.double()-target.double()).square().mean(dim=1)
    loss = (.5*mse*torch.exp(-2*s)+s+.5*math.log(2*math.pi)).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite Gaussian NLL")
    return loss


@torch.no_grad()
def predict_distribution(model, inputs, x, input_mean, input_std, batch_size, device):
    model.eval()
    x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
    means, scales = [], []
    for start in range(0, len(inputs), batch_size):
        a = torch.from_numpy(((inputs[start:start+batch_size]-input_mean)/input_std).astype(np.float32)).to(device)
        mu, s = model(a, x_tensor)
        means.append(mu.cpu().numpy()); scales.append(s.cpu().numpy())
    mu, s = np.concatenate(means), np.concatenate(scales)
    if not np.isfinite(mu).all() or not np.isfinite(s).all() or (np.abs(s)>300).any():
        raise FloatingPointError("Invalid predictive distribution")
    return mu.astype(np.float32), s.astype(np.float32)


def distribution_diagnostics(mu, log_sigma, target):
    """Pure diagnostics; no fitting, selection or threshold-based tuning."""
    from tailrisk_al.model import metric_summary
    nll = float(gaussian_nll(torch.from_numpy(mu), torch.from_numpy(log_sigma), torch.from_numpy(target)))
    delta = np.abs(mu.astype(np.float64)-target.astype(np.float64))
    sigma = np.exp(log_sigma.astype(np.float64))
    z = delta/sigma[:, None]
    return dict(mean_metrics=metric_summary(mu,target), nll=nll,
        log_sigma_min=float(log_sigma.min()), log_sigma_max=float(log_sigma.max()),
        log_sigma_std=float(log_sigma.std()), sigma_q05=float(np.quantile(sigma,.05)),
        sigma_median=float(np.median(sigma)), sigma_q95=float(np.quantile(sigma,.95)),
        coverage_1sigma=float(np.mean(z<=1)),coverage_2sigma=float(np.mean(z<=2)),coverage_3sigma=float(np.mean(z<=3)))
