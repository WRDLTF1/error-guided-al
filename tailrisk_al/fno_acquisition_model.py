"""FNO adapter for the shared sequential AL training/selection interfaces.

Only the surrogate changes: flat normalized operator inputs become physical
field/coordinate/parameter channels. Existing selectors keep their equations.
Core-set and LCMD share spatial-mean last-Fourier-block features; the shared
selector applies sample-wise L2 normalization afterward.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from tailrisk_al.fno_model import FNOConfig, FNOOperator, _normalized_coordinates


@dataclass(frozen=True)
class FNOALConfig(FNOConfig):
    architecture: str = "fno"
    field_shape: tuple[int, ...] = (128,)
    field_channels: int = 1
    output_channels: int = 1
    feature_rule: str = "spatial_mean_last_fourier_block_then_sample_l2"
    # Diagnostics only. Validation does not select a probe checkpoint or score.
    monitor_data: str = ""
    audit_dir: str = ""


class FlatInputFNO(nn.Module):
    def __init__(self, input_dim: int, x: np.ndarray, config: FNOALConfig):
        super().__init__()
        self.config = config
        self.field_shape = tuple(config.field_shape)
        self.field_dim = int(np.prod(self.field_shape)) * config.field_channels
        self.parameter_count = input_dim - self.field_dim
        if self.parameter_count < 0:
            raise ValueError("FNO input is smaller than its declared physical field")
        coordinates = np.asarray(x)
        self.trunk_dim = 1 if coordinates.ndim == 1 else coordinates.shape[1]
        if len(self.field_shape) == 1 and config.output_channels > 1:
            # CNS DeepONet coordinates repeat the grid with channel one-hots.
            coordinates = coordinates[:self.field_shape[0], 0]
        self.register_buffer("coordinates", torch.from_numpy(
            _normalized_coordinates(coordinates, self.field_shape)))
        self.operator = FNOOperator(
            len(self.field_shape), config.field_channels + len(self.field_shape)
            + self.parameter_count, config, config.output_channels,
        )

    def grid_inputs(self, normalized_inputs: torch.Tensor) -> torch.Tensor:
        """Inputs have already been standardized once by the shared trainer."""
        batch = normalized_inputs.shape[0]
        fields = normalized_inputs[:, :self.field_dim].reshape(
            batch, self.config.field_channels, *self.field_shape).movedim(1, -1)
        channels = [fields, self.coordinates.expand(batch, *self.coordinates.shape)]
        if self.parameter_count:
            parameters = normalized_inputs[:, self.field_dim:].reshape(
                batch, *([1] * len(self.field_shape)), self.parameter_count)
            channels.append(parameters.expand(batch, *self.field_shape, self.parameter_count))
        return torch.cat(channels, dim=-1)

    def forward(self, normalized_inputs: torch.Tensor, x=None) -> torch.Tensor:
        return self.operator(self.grid_inputs(normalized_inputs))

    def branch_features(self, normalized_inputs: torch.Tensor) -> torch.Tensor:
        # Interface compatibility only: FNO has no DeepONet branch network.
        features = self.operator.spatial_features(self.grid_inputs(normalized_inputs))
        return features.mean(dim=tuple(range(1, features.ndim - 1)))
