"""Fourier Neural Operator utilities for frozen-selection transfer tests."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tailrisk_al.model import metric_summary, relative_training_loss, seed_everything


@dataclass(frozen=True)
class FNOConfig:
    epochs: int = 400
    batch_size: int = 64
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-6
    width: int = 32
    layers: int = 4
    modes1: int = 16
    modes2: int = 0
    padding: int = 0
    projection_width: int = 128
    eval_every: int = 20
    log_every: int = 20

    def to_dict(self) -> dict:
        return asdict(self)


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes = int(modes)
        scale = 1.0 / max(1, self.in_channels * self.out_channels)
        self.weight = nn.Parameter(
            scale
            * torch.rand(
                self.in_channels,
                self.out_channels,
                self.modes,
                dtype=torch.cfloat,
            )
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        transformed = torch.fft.rfft(values, dim=-1)
        output = torch.zeros(
            values.shape[0],
            self.out_channels,
            transformed.shape[-1],
            dtype=transformed.dtype,
            device=values.device,
        )
        modes = min(self.modes, transformed.shape[-1])
        output[..., :modes] = torch.einsum(
            "bix,iox->box",
            transformed[..., :modes],
            self.weight[..., :modes],
        )
        return torch.fft.irfft(output, n=values.shape[-1], dim=-1)


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        scale = 1.0 / max(1, self.in_channels * self.out_channels)
        shape = (self.in_channels, self.out_channels, self.modes1, self.modes2)
        self.weight_positive = nn.Parameter(scale * torch.rand(*shape, dtype=torch.cfloat))
        self.weight_negative = nn.Parameter(scale * torch.rand(*shape, dtype=torch.cfloat))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        transformed = torch.fft.rfft2(values, dim=(-2, -1))
        output = torch.zeros(
            values.shape[0],
            self.out_channels,
            transformed.shape[-2],
            transformed.shape[-1],
            dtype=transformed.dtype,
            device=values.device,
        )
        modes1 = min(self.modes1, transformed.shape[-2] // 2)
        modes2 = min(self.modes2, transformed.shape[-1])
        if modes1 > 0 and modes2 > 0:
            output[:, :, :modes1, :modes2] = torch.einsum(
                "bixy,ioxy->boxy",
                transformed[:, :, :modes1, :modes2],
                self.weight_positive[:, :, :modes1, :modes2],
            )
            output[:, :, -modes1:, :modes2] = torch.einsum(
                "bixy,ioxy->boxy",
                transformed[:, :, -modes1:, :modes2],
                self.weight_negative[:, :, :modes1, :modes2],
            )
        return torch.fft.irfft2(output, s=values.shape[-2:], dim=(-2, -1))


class FNOOperator(nn.Module):
    """A compact 1D/2D FNO with coordinate and broadcast parameter channels."""

    def __init__(self, spatial_dim: int, input_channels: int, config: FNOConfig, output_channels: int = 1):
        super().__init__()
        if int(spatial_dim) not in (1, 2):
            raise ValueError(f"FNO supports one or two spatial dimensions, found {spatial_dim}")
        self.spatial_dim = int(spatial_dim)
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        if self.output_channels < 1:
            raise ValueError("output_channels must be positive")
        self.config = config
        self.lift = nn.Linear(self.input_channels, int(config.width))
        if self.spatial_dim == 1:
            self.spectral = nn.ModuleList(
                [
                    SpectralConv1d(config.width, config.width, config.modes1)
                    for _ in range(int(config.layers))
                ]
            )
            self.local = nn.ModuleList(
                [nn.Conv1d(config.width, config.width, 1) for _ in range(int(config.layers))]
            )
        else:
            if int(config.modes2) <= 0:
                raise ValueError("A positive modes2 is required for a 2D FNO")
            self.spectral = nn.ModuleList(
                [
                    SpectralConv2d(
                        config.width,
                        config.width,
                        config.modes1,
                        config.modes2,
                    )
                    for _ in range(int(config.layers))
                ]
            )
            self.local = nn.ModuleList(
                [nn.Conv2d(config.width, config.width, 1) for _ in range(int(config.layers))]
            )
        self.project1 = nn.Linear(int(config.width), int(config.projection_width))
        self.project2 = nn.Linear(int(config.projection_width), self.output_channels)

    def spatial_features(self, values: torch.Tensor) -> torch.Tensor:
        """Last Fourier-block features, before pointwise output projection."""
        values = self.lift(values)
        if self.spatial_dim == 1:
            values = values.permute(0, 2, 1)
            if int(self.config.padding) > 0:
                values = F.pad(values, (0, int(self.config.padding)))
            for layer, (spectral, local) in enumerate(zip(self.spectral, self.local)):
                values = spectral(values) + local(values)
                if layer + 1 < len(self.spectral):
                    values = F.gelu(values)
            if int(self.config.padding) > 0:
                values = values[..., : -int(self.config.padding)]
            values = values.permute(0, 2, 1)
        else:
            values = values.permute(0, 3, 1, 2)
            if int(self.config.padding) > 0:
                pad = int(self.config.padding)
                values = F.pad(values, (0, pad, 0, pad))
            for layer, (spectral, local) in enumerate(zip(self.spectral, self.local)):
                values = spectral(values) + local(values)
                if layer + 1 < len(self.spectral):
                    values = F.gelu(values)
            if int(self.config.padding) > 0:
                pad = int(self.config.padding)
                values = values[..., :-pad, :-pad]
            values = values.permute(0, 2, 3, 1)
        return values

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = self.project2(F.gelu(self.project1(self.spatial_features(values))))
        if self.output_channels > 1:
            # Saved CNS targets are channel-major: rho grid, p grid, vx grid.
            values = values.movedim(-1, 1)
        return values.reshape(values.shape[0], -1)


def _normalized_coordinates(x: np.ndarray, field_shape: tuple[int, ...]) -> np.ndarray:
    coordinates = np.asarray(x, dtype=np.float32)
    spatial_dim = len(field_shape)
    if spatial_dim == 1:
        coordinates = coordinates.reshape(field_shape[0], 1)
    else:
        if coordinates.shape != (int(np.prod(field_shape)), spatial_dim):
            raise ValueError(
                f"Coordinates {coordinates.shape} do not match field shape {field_shape}"
            )
        coordinates = coordinates.reshape(*field_shape, spatial_dim)
    flat = coordinates.reshape(-1, spatial_dim)
    minimum = flat.min(axis=0, keepdims=True)
    span = np.maximum(flat.max(axis=0, keepdims=True) - minimum, 1.0e-6)
    return ((flat - minimum) / span).reshape(*field_shape, spatial_dim).astype(np.float32)


def prepare_fno_inputs(
    inputs: np.ndarray,
    x: np.ndarray,
    field_dim: int,
    field_shape: tuple[int, ...],
    input_mean: np.ndarray,
    input_std: np.ndarray,
    field_channels: int = 1,
) -> np.ndarray:
    inputs = np.asarray(inputs, dtype=np.float32)
    field_shape = tuple(int(value) for value in field_shape)
    if field_channels < 1 or len(field_shape) not in (1, 2) or int(np.prod(field_shape)) * field_channels != int(field_dim):
        raise ValueError(f"Invalid FNO field shape {field_shape} for field_dim={field_dim}")
    if inputs.ndim != 2 or inputs.shape[1] < int(field_dim):
        raise ValueError(f"Invalid operator inputs: {inputs.shape}")
    normalized = (inputs - np.asarray(input_mean, dtype=np.float32)) / np.asarray(
        input_std, dtype=np.float32
    )
    field = normalized[:, : int(field_dim)].reshape(inputs.shape[0], field_channels, *field_shape)
    field = np.moveaxis(field, 1, -1)
    coordinates = _normalized_coordinates(x, field_shape)
    coordinates = np.broadcast_to(coordinates, (inputs.shape[0], *coordinates.shape))
    channels = [field, coordinates]
    parameters = normalized[:, int(field_dim) :]
    if parameters.shape[1] > 0:
        expanded = parameters.reshape(
            inputs.shape[0], *([1] * len(field_shape)), parameters.shape[1]
        )
        expanded = np.broadcast_to(expanded, (inputs.shape[0], *field_shape, parameters.shape[1]))
        channels.append(expanded)
    return np.concatenate(channels, axis=-1).astype(np.float32)


@torch.no_grad()
def predict_fno(
    model: FNOOperator,
    inputs: np.ndarray,
    x: np.ndarray,
    field_dim: int,
    field_shape: tuple[int, ...],
    input_mean: np.ndarray,
    input_std: np.ndarray,
    batch_size: int,
    device: torch.device,
    field_channels: int = 1,
) -> np.ndarray:
    model.eval()
    output = []
    for start in range(0, int(inputs.shape[0]), int(batch_size)):
        batch = prepare_fno_inputs(
            inputs[start : start + int(batch_size)],
            x,
            field_dim,
            field_shape,
            input_mean,
            input_std,
            field_channels,
        )
        output.append(model(torch.from_numpy(batch).to(device)).cpu().numpy())
    return np.concatenate(output, axis=0).astype(np.float32)


def train_fno(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    field_dim: int,
    field_shape: tuple[int, ...],
    indices: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    config: FNOConfig,
    seed: int,
    device: torch.device,
    val_a: np.ndarray,
    val_u: np.ndarray,
    field_channels: int = 1,
) -> tuple[FNOOperator, dict]:
    seed_everything(seed)
    field_shape = tuple(int(value) for value in field_shape)
    spatial_dim = len(field_shape)
    parameter_count = int(train_a.shape[1]) - int(field_dim)
    grid_size = int(np.prod(field_shape))
    if train_u.ndim != 2 or train_u.shape[1] % grid_size:
        raise ValueError("FNO targets must contain complete channel-major spatial grids")
    output_channels = int(train_u.shape[1]) // grid_size
    model = FNOOperator(
        spatial_dim=spatial_dim,
        input_channels=field_channels + spatial_dim + parameter_count,
        config=config,
        output_channels=output_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(config.epochs))
    )
    indices = np.asarray(indices, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_value = float("inf")
    history = []

    for epoch in range(1, int(config.epochs) + 1):
        model.train()
        losses = []
        shuffled = rng.permutation(indices)
        for start in range(0, indices.size, int(config.batch_size)):
            current = shuffled[start : start + int(config.batch_size)]
            model_input = prepare_fno_inputs(
                train_a[current], x, field_dim, field_shape, input_mean, input_std, field_channels
            )
            target = torch.from_numpy(train_u[current].astype(np.float32)).to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(torch.from_numpy(model_input).to(device))
            loss = relative_training_loss(prediction, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()

        record = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        should_evaluate = (
            epoch == 1 or epoch == int(config.epochs) or epoch % int(config.eval_every) == 0
        )
        if should_evaluate:
            validation_prediction = predict_fno(
                model,
                val_a,
                x,
                field_dim,
                field_shape,
                input_mean,
                input_std,
                config.batch_size,
                device,
                field_channels,
            )
            validation_metrics = metric_summary(validation_prediction, val_u)
            record["val_relative_l2"] = validation_metrics["relative_l2"]
            if validation_metrics["relative_l2"] < best_value:
                best_value = validation_metrics["relative_l2"]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
        history.append(record)
        if epoch == 1 or epoch == int(config.epochs) or epoch % int(config.log_every) == 0:
            print(record, flush=True)

    model.load_state_dict(best_state)
    return model, {
        "best_epoch": int(best_epoch),
        "best_value": float(best_value),
        "history": history,
        "config": config.to_dict(),
        "spatial_dim": spatial_dim,
        "input_channels": int(model.input_channels),
        "output_channels": int(model.output_channels),
        "field_channels": int(field_channels),
    }
