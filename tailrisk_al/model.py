"""DeepONet 结构、训练、预测和误差指标。

本文件只负责“给定一个已选索引集合后如何训练/评价网络”。主动学习决定
选择哪些索引，位于 ``acquisition.py``；二者分开可保证所有 selector 使用
完全相同的最终训练过程。
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from pathlib import Path
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class TrainConfig:
    """一个 probe 或最终 DeepONet 共用的训练配置。"""
    epochs: int = 150
    batch_size: int = 64
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-6
    width: int = 128
    depth: int = 3
    latent_dim: int = 64
    eval_every: int = 25
    log_every: int = 25

    def to_dict(self) -> dict:
        return asdict(self)


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, width: int, depth: int):
        super().__init__()
        layers: list[nn.Module] = []
        current = int(input_dim)
        for _ in range(int(depth)):
            layers.extend([nn.Linear(current, int(width)), nn.GELU()])
            current = int(width)
        layers.append(nn.Linear(current, int(output_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)

    def penultimate_features(self, values: torch.Tensor) -> torch.Tensor:
        for layer in self.net[:-1]:
            values = layer(values)
        return values


class DeepONet1D(nn.Module):
    """DeepONet with a coordinate trunk supporting both 1D and 2D domains.

    The historical name is retained so completed 1D experiments and imports
    remain untouched. ``trunk_dim`` defaults to one for exact compatibility.
    """

    def __init__(
        self,
        branch_dim: int,
        width: int,
        depth: int,
        latent_dim: int,
        trunk_dim: int = 1,
    ):
        super().__init__()
        self.trunk_dim = int(trunk_dim)
        self.branch = MLP(branch_dim, latent_dim, width, depth)
        self.trunk = MLP(self.trunk_dim, latent_dim, width, depth)
        self.bias = nn.Parameter(torch.zeros(()))

    def branch_features(self, branch_input: torch.Tensor) -> torch.Tensor:
        return self.branch(branch_input)

    def branch_penultimate_features(self, branch_input: torch.Tensor) -> torch.Tensor:
        return self.branch.penultimate_features(branch_input)

    def forward(self, branch_input: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x[:, None]
        # branch 编码整条输入函数/PDE 参数，trunk 编码一个输出坐标。
        branch = self.branch(branch_input)
        trunk = self.trunk(x)
        # 对两个 latent 向量做内积，得到每个样本在每个坐标的函数值。
        return torch.einsum("bd,nd->bn", branch, trunk) / np.sqrt(branch.shape[-1]) + self.bias


def per_sample_relative_l2(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """逐样本计算 ||u_hat-u||_2 / max(||u||_2, 1e-8)。"""
    numerator = np.linalg.norm(prediction - target, axis=1)
    denominator = np.maximum(np.linalg.norm(target, axis=1), 1.0e-8)
    return numerator / denominator


def per_sample_rmse(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((prediction - target) ** 2, axis=1))


def metric_summary(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """汇总平均误差、Q95、最差 10% 均值(CVaR90)及绝对 RMSE 指标。"""
    relative = per_sample_relative_l2(prediction, target)
    rmse = per_sample_rmse(prediction, target)
    tail_n = max(1, int(np.ceil(0.10 * relative.size)))
    return {
        "relative_l2": float(relative.mean()),
        "relative_l2_q95": float(np.quantile(relative, 0.95)),
        "relative_l2_cvar90": float(np.sort(relative)[-tail_n:].mean()),
        "rmse": float(np.sqrt(np.mean((prediction - target) ** 2))),
        "sample_rmse_q95": float(np.quantile(rmse, 0.95)),
    }


def relative_training_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """训练损失：先对每个样本做相对 MSE，再对 batch 求平均。

    这不是 CVaR 损失。Residual-Tail 通过改变训练样本构成间接降低尾部误差，
    最终模型与所有基线仍共享这一个普通相对误差损失。
    """
    numerator = torch.mean((prediction - target) ** 2, dim=1)
    denominator = torch.mean(target**2, dim=1).clamp_min(1.0e-8)
    return torch.mean(numerator / denominator)


@torch.no_grad()
def predict(
    model: DeepONet1D,
    inputs: np.ndarray,
    x: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
    output = []
    for start in range(0, int(inputs.shape[0]), int(batch_size)):
        batch = (inputs[start : start + int(batch_size)] - input_mean) / input_std
        batch_tensor = torch.from_numpy(batch.astype(np.float32)).to(device)
        output.append(model(batch_tensor, x_tensor).cpu().numpy())
    return np.concatenate(output, axis=0).astype(np.float32)


def train_model(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    indices: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    config: TrainConfig,
    seed: int,
    device: torch.device,
    val_a: np.ndarray | None = None,
    val_u: np.ndarray | None = None,
) -> tuple[DeepONet1D, dict]:
    """在给定索引上训练 DeepONet，并保留验证集平均 Relative-L2 最优权重。"""
    seed_everything(seed)
    started = time.perf_counter()
    is_fno = getattr(config, "architecture", "deeponet") == "fno"
    if is_fno:
        from tailrisk_al.fno_acquisition_model import FlatInputFNO
        model = FlatInputFNO(int(train_a.shape[1]), x, config).to(device)
    else:
        model = DeepONet1D(
            branch_dim=int(train_a.shape[1]),
            width=int(config.width),
            depth=int(config.depth),
            latent_dim=int(config.latent_dim),
            trunk_dim=(1 if np.asarray(x).ndim == 1 else int(np.asarray(x).shape[1])),
        ).to(device)
    monitor_a, monitor_u = val_a, val_u
    if is_fno and val_a is None and config.monitor_data:
        # Read only validation arrays, never test data. This monitor cannot
        # change probe weights, stop epochs, or enter the acquisition scores.
        with np.load(config.monitor_data) as monitoring:
            monitor_a = monitoring["val_a"].astype(np.float32)
            monitor_u = monitoring["val_u"].astype(np.float32)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(config.epochs)))
    x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
    rng = np.random.default_rng(int(seed))
    indices = np.asarray(indices, dtype=np.int64)
    # final epoch 不一定最好；所有方法都按同一验证规则保存最佳 checkpoint。
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_value = float("inf")
    history = []

    for epoch in range(1, int(config.epochs) + 1):
        model.train()
        # 每个 epoch 只打乱已选索引，未标注池绝不会进入梯度更新。
        shuffled = rng.permutation(indices)
        losses = []
        for start in range(0, shuffled.size, int(config.batch_size)):
            batch_indices = shuffled[start : start + int(config.batch_size)]
            branch = (train_a[batch_indices] - input_mean) / input_std
            branch_tensor = torch.from_numpy(branch.astype(np.float32)).to(device)
            target_tensor = torch.from_numpy(train_u[batch_indices].astype(np.float32)).to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(branch_tensor, x_tensor)
            loss = relative_training_loss(prediction, target_tensor)
            if is_fno and not torch.isfinite(loss):
                raise FloatingPointError("Non-finite FNO loss; stop instead of saving an invalid run")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()

        record = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        should_evaluate = monitor_a is not None and (
            epoch == 1 or epoch == int(config.epochs) or epoch % int(config.eval_every) == 0
        )
        if should_evaluate:
            val_prediction = predict(
                model, monitor_a, x, input_mean, input_std, config.batch_size, device
            )
            val_metrics = metric_summary(val_prediction, monitor_u)
            if is_fno and not np.isfinite(val_metrics["relative_l2"]):
                raise FloatingPointError("Non-finite FNO validation error")
            record["val_relative_l2"] = val_metrics["relative_l2"]
            if val_a is not None and val_metrics["relative_l2"] < best_value:
                best_value = val_metrics["relative_l2"]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
        history.append(record)
        if epoch == 1 or epoch == int(config.epochs) or epoch % int(config.log_every) == 0:
            print(record, flush=True)

    if val_a is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = int(config.epochs)
        best_value = float(history[-1]["train_loss"])
    training = {
        "best_epoch": int(best_epoch),
        "best_value": float(best_value),
        "history": history,
        "config": config.to_dict(),
    }
    if is_fno:
        training.update(architecture="fno", seed=int(seed),
                        checkpoint_rule="best_validation" if val_a is not None else "last_epoch",
                        elapsed_seconds=float(time.perf_counter() - started))
        if config.audit_dir:
            audit_path = Path(config.audit_dir)
            audit_path.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
            payload = {**training, "train_indices": indices.tolist(), "indices_sha256": digest}
            (audit_path / f"seed{seed}_{digest[:16]}.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8")
    return model, training


def per_regime_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    regime: np.ndarray,
) -> dict[str, dict[str, float]]:
    result = {}
    for regime_id in np.unique(regime).tolist():
        mask = regime == regime_id
        result[str(int(regime_id))] = metric_summary(prediction[mask], target[mask])
    return result
