"""Function-level Gaussian-UQ head on the frozen FNO acquisition backbone."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tailrisk_al.fno_acquisition_model import FNOALConfig, FlatInputFNO


class PredictiveUQFNO(nn.Module):
    """FNO mean field plus one learned log standard deviation per input.

    The scalar uncertainty head reads spatially pooled last-Fourier-block
    features.  The mean branch retains the original FNO output projection and
    channel-major flattening.  Initializing the head's last layer to zero
    makes its initial log sigma exactly zero (sigma=1) without changing the
    mean model's initialization.
    """

    def __init__(self, input_dim: int, x: np.ndarray, config: FNOALConfig,
                 uncertainty_width: int = 128):
        super().__init__()
        self.mean_model = FlatInputFNO(input_dim, x, config)
        width = int(config.width)
        self.uncertainty = nn.Sequential(
            nn.Linear(width, int(uncertainty_width)), nn.SiLU(),
            nn.Linear(int(uncertainty_width), int(uncertainty_width)), nn.SiLU(),
            nn.Linear(int(uncertainty_width), 1),
        )
        nn.init.zeros_(self.uncertainty[-1].weight)
        nn.init.zeros_(self.uncertainty[-1].bias)

    def forward(self, normalized_inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grid = self.mean_model.grid_inputs(normalized_inputs)
        operator = self.mean_model.operator
        features = operator.spatial_features(grid)
        spatial_axes = tuple(range(1, features.ndim - 1))
        pooled = features.mean(dim=spatial_axes)
        mean_field = operator.project2(F.gelu(operator.project1(features)))
        if operator.output_channels > 1:
            mean_field = mean_field.movedim(-1, 1)
        mean = mean_field.reshape(mean_field.shape[0], -1)
        log_sigma = self.uncertainty(pooled).squeeze(-1)
        return mean, log_sigma


def gaussian_function_nll(mean: torch.Tensor, log_sigma: torch.Tensor,
                          target: torch.Tensor) -> torch.Tensor:
    """Absolute Gaussian NLL with one isotropic scale per flattened function."""
    if mean.ndim != 2 or target.shape != mean.shape or log_sigma.shape != (mean.shape[0],):
        raise ValueError("Expected mean/target=(batch, flattened field), log_sigma=(batch,)")
    if not torch.isfinite(mean).all() or not torch.isfinite(target).all() or not torch.isfinite(log_sigma).all():
        raise FloatingPointError("Nonfinite Gaussian inputs")
    if (log_sigma.detach().abs() > 300.).any():
        raise FloatingPointError("Unsafe log sigma; stop without clipping or masking")
    m, y, s = mean.double(), target.double(), log_sigma.double()
    mse = (m - y).square().mean(dim=1)
    loss = (.5 * mse * torch.exp(-2. * s) + s + .5 * math.log(2. * math.pi)).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite Gaussian NLL")
    return loss


@torch.no_grad()
def predict_uq(model: PredictiveUQFNO, inputs: np.ndarray, input_mean: np.ndarray,
               input_std: np.ndarray, batch_size: int, device: torch.device):
    model.eval()
    means, scales = [], []
    for start in range(0, len(inputs), int(batch_size)):
        raw = np.asarray(inputs[start:start + int(batch_size)], dtype=np.float32)
        normalized = ((raw - input_mean) / input_std).astype(np.float32)
        mean, log_sigma = model(torch.from_numpy(normalized).to(device))
        means.append(mean.cpu().numpy())
        scales.append(log_sigma.cpu().numpy())
    mean = np.concatenate(means, axis=0).astype(np.float32)
    log_sigma = np.concatenate(scales, axis=0).astype(np.float32)
    if not np.isfinite(mean).all() or not np.isfinite(log_sigma).all() or (np.abs(log_sigma) > 300.).any():
        raise FloatingPointError("Invalid FNO predictive distribution")
    return mean, log_sigma
