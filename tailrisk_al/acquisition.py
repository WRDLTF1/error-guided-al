"""Active-learning selectors, including the proposed Residual-Tail method.

阅读主线（Residual-Tail）::

    stable_input_features -> fit_region_partition
        -> cross_fitted_residuals -> fit_risk_predictor
        -> allocate_tail_budget -> clipped_risk_weighted_coverage
        -> residual_tail_batch

方法分成两层：先用区域 CVaR 决定每个 K-means 区域应选多少样本，再在
每个区域中用“预测残差风险 × 覆盖距离”挑具体样本。这里的 oracle 输出
只用于选择完成后的诊断，不会参与正式选点。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.cluster import KMeans, MiniBatchKMeans, kmeans_plusplus
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from tailrisk_al.model import (
    DeepONet1D,
    TrainConfig,
    per_sample_relative_l2,
    predict,
    train_model,
)


@dataclass(frozen=True)
class AcquisitionConfig:
    """Residual-Tail 的冻结超参数；正式结果中不得按 seed 单独调节。"""

    # 交叉拟合 probe 数；每个已标注样本恰好由没有训练过它的 probe 预测。
    folds: int = 3
    # 输入特征空间中的固定 K-means 区域数，不等于数据生成器的 5 个 regime。
    clusters: int = 10
    # 风险回归器预测条件残差的 90% 分位数。
    risk_quantile: float = 0.90
    # 用每个区域内预测风险的 80% 分位数代表该区域风险。
    cluster_quantile: float = 0.80
    # 配额目标关注部署区域质量中最差的 20% 概率质量。
    cvar_alpha: float = 0.80
    # 查询后风险衰减 R(n+q) 中的幂指数与小样本平滑项。
    learning_exponent: float = 0.50
    count_smoothing: float = 16.0
    # 单个区域最多占一个查询 batch 的 30%，避免配额塌缩。
    max_cluster_fraction: float = 0.30
    # 稳定输入表征中保留的低频 Fourier 幅值数量。
    spectral_modes: int = 24
    # Internal switch used only by the no-cross-fitting component ablation.
    residual_target_mode: str = "cross_fitted"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RegionPartition:
    """一次拟合后全程冻结的输入空间分区及其部署目标质量。"""

    scaler: StandardScaler
    kmeans: KMeans
    train_features: np.ndarray
    val_features: np.ndarray
    train_clusters: np.ndarray
    target_mass: np.ndarray


def balance_parameter_feature_block(
    features: np.ndarray,
    parameter_count: int,
) -> np.ndarray:
    """使场特征块和 PDE 参数特征块具有可比较的总方差。

    CE 的参数只有 3 个，而场特征有几十维。标准化后若直接拼接，欧氏距离
    会天然被高维场特征支配，因此将参数块乘以 sqrt(d_field / d_parameter)。
    """
    features = np.asarray(features, dtype=np.float32).copy()
    parameter_feature_count = 2 * int(parameter_count)
    if parameter_feature_count <= 0:
        return features
    field_feature_count = int(features.shape[1]) - parameter_feature_count
    if field_feature_count <= 0:
        raise ValueError("Stable features do not contain a field feature block")
    weight = np.sqrt(float(field_feature_count) / float(parameter_feature_count))
    features[:, -parameter_feature_count:] *= weight
    return features


def stable_input_features(
    inputs: np.ndarray,
    spectral_modes: int = 24,
    field_dim: int | None = None,
    field_shape: tuple[int, ...] | None = None,
    field_channels: int = 1,
) -> np.ndarray:
    """从可观测 PDE 输入构造固定、低维且不依赖标签的几何特征。

    1D 场使用前 ``spectral_modes`` 个非零 rFFT 幅值；2D 场使用半径最小的
    非零 rFFT2 模式。两者再拼接均值、标准差、RMS、最大绝对值、梯度和
    高频能量比例。CE 等带参数任务还拼接原参数及 signed-log 参数。

    注意：这里绝不读取 ``train_u``、regime ID 或测试集信息。
    """
    inputs = np.asarray(inputs, dtype=np.float64)
    field_dim = int(inputs.shape[1]) if field_dim is None else int(field_dim)
    if field_dim <= 1 or field_dim > int(inputs.shape[1]):
        raise ValueError(f"Invalid field_dim={field_dim} for inputs {inputs.shape}")
    fields = inputs[:, :field_dim]
    parameters = inputs[:, field_dim:]
    field_channels = int(field_channels)
    if field_channels <= 0 or field_dim % field_channels != 0:
        raise ValueError(
            f"field_channels={field_channels} is incompatible with field_dim={field_dim}"
        )
    if field_channels > 1:
        # Keep multiphysics fields channel-major and extract each channel
        # independently.  A single FFT over a concatenated CNS state would
        # create artificial jumps at density/pressure/velocity boundaries.
        per_channel_dim = field_dim // field_channels
        resolved_channel_shape = (
            (per_channel_dim,)
            if field_shape is None
            else tuple(int(value) for value in field_shape)
        )
        if int(np.prod(resolved_channel_shape)) != per_channel_dim:
            raise ValueError(
                f"field_shape={resolved_channel_shape} is incompatible with "
                f"field_dim={field_dim} and field_channels={field_channels}"
            )
        channel_features = [
            stable_input_features(
                fields[:, channel * per_channel_dim : (channel + 1) * per_channel_dim],
                spectral_modes=spectral_modes,
                field_dim=per_channel_dim,
                field_shape=resolved_channel_shape,
            )
            for channel in range(field_channels)
        ]
        pieces = channel_features
        if parameters.shape[1] > 0:
            pieces.extend(
                [parameters, np.sign(parameters) * np.log1p(np.abs(parameters))]
            )
        return np.concatenate(pieces, axis=1).astype(np.float32)
    resolved_shape = (field_dim,) if field_shape is None else tuple(int(v) for v in field_shape)
    if int(np.prod(resolved_shape)) != field_dim or len(resolved_shape) not in (1, 2):
        raise ValueError(
            f"field_shape={resolved_shape} is incompatible with field_dim={field_dim}"
        )
    if len(resolved_shape) == 1:
        # 周期 1D 场：丢弃直流项，只保留最稳定的低频幅值。
        nx = field_dim
        spectrum = np.abs(np.fft.rfft(fields, axis=1)) / nx
        available = min(int(spectral_modes), int(spectrum.shape[1]) - 1)
        spectral = np.log1p(spectrum[:, 1 : available + 1])
        gradient = (np.roll(fields, -1, axis=1) - fields) * nx
        low_energy = np.sum(spectrum[:, 1 : min(5, spectrum.shape[1])] ** 2, axis=1)
        total_energy = np.sum(spectrum[:, 1:] ** 2, axis=1) + 1.0e-12
        maximum_gradient = np.max(np.abs(gradient), axis=1)
        mean_gradient = np.mean(np.abs(gradient), axis=1)
    else:
        # 2D 场：按 Fourier 半径排序，而不是按展平后的数组顺序取模式。
        ny, nx = resolved_shape
        field_grid = fields.reshape((-1, ny, nx))
        spectrum_grid = np.abs(np.fft.rfft2(field_grid, axes=(1, 2))) / field_dim
        ky = np.abs(np.fft.fftfreq(ny) * ny)
        kx = np.fft.rfftfreq(nx) * nx
        radius = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
        flat_radius = radius.reshape(-1)
        nonzero = np.flatnonzero(flat_radius > 0.0)
        mode_order = nonzero[np.argsort(flat_radius[nonzero], kind="stable")]
        mode_order = mode_order[: min(int(spectral_modes), int(mode_order.size))]
        flat_spectrum = spectrum_grid.reshape((fields.shape[0], -1))
        spectral = np.log1p(flat_spectrum[:, mode_order])
        gradient_y, gradient_x = np.gradient(
            field_grid,
            1.0 / float(ny),
            1.0 / float(nx),
            axis=(1, 2),
        )
        gradient_magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
        maximum_gradient = np.max(gradient_magnitude, axis=(1, 2))
        mean_gradient = np.mean(gradient_magnitude, axis=(1, 2))
        low_mask = (radius > 0.0) & (radius <= 2.0)
        nonzero_mask = radius > 0.0
        low_energy = np.sum(spectrum_grid[:, low_mask] ** 2, axis=1)
        total_energy = np.sum(spectrum_grid[:, nonzero_mask] ** 2, axis=1) + 1.0e-12
    # 最后一维 1-E_low/E_total 衡量输入中落在高频部分的能量比例。
    descriptors = np.column_stack(
        [
            np.mean(fields, axis=1),
            np.std(fields, axis=1),
            np.sqrt(np.mean(fields**2, axis=1)),
            np.max(np.abs(fields), axis=1),
            maximum_gradient,
            mean_gradient,
            1.0 - low_energy / total_energy,
        ]
    )
    pieces = [spectral, descriptors]
    if parameters.shape[1] > 0:
        pieces.extend([parameters, np.sign(parameters) * np.log1p(np.abs(parameters))])
    return np.concatenate(pieces, axis=1).astype(np.float32)


def fit_region_partition(
    train_a: np.ndarray,
    val_a: np.ndarray,
    config: AcquisitionConfig,
    seed: int,
    field_dim: int | None = None,
    field_shape: tuple[int, ...] | None = None,
    field_channels: int = 1,
) -> RegionPartition:
    """建立 Residual-Tail 使用的固定输入区域和部署区域质量。

    scaler 只接触训练池/验证集的输入特征；K-means 只在训练池输入上拟合。
    平衡验证集只通过 cluster membership 给出 ``target_mass``，无需其 PDE
    输出标签。后续主动学习轮次不会重新拟合这个分区。
    """
    train_raw = stable_input_features(
        train_a, config.spectral_modes, field_dim, field_shape, field_channels
    )
    val_raw = stable_input_features(
        val_a, config.spectral_modes, field_dim, field_shape, field_channels
    )
    # 使用所有可见输入确定统一量纲，不使用任何 PDE solution。
    scaler = StandardScaler().fit(np.concatenate([train_raw, val_raw], axis=0))
    parameter_count = int(train_a.shape[1]) - (
        int(train_a.shape[1]) if field_dim is None else int(field_dim)
    )
    train_features = balance_parameter_feature_block(
        scaler.transform(train_raw), parameter_count
    )
    val_features = balance_parameter_feature_block(
        scaler.transform(val_raw), parameter_count
    )
    # 10 个无监督簇是几何区域；它们与 5 个隐藏生成 regime 没有一一对应关系。
    kmeans = KMeans(
        n_clusters=int(config.clusters),
        n_init=10,
        random_state=int(seed),
    ).fit(train_features)
    train_clusters = kmeans.labels_.astype(np.int64)
    val_clusters = kmeans.predict(val_features).astype(np.int64)
    # 平衡验证输入落入各簇的比例近似部署分布 p_k。
    target_mass = np.bincount(val_clusters, minlength=int(config.clusters)).astype(np.float64)
    target_mass /= max(float(target_mass.sum()), 1.0)
    return RegionPartition(
        scaler=scaler,
        kmeans=kmeans,
        train_features=train_features,
        val_features=val_features,
        train_clusters=train_clusters,
        target_mass=target_mass,
    )


@torch.no_grad()
def branch_latent_features(
    model: DeepONet1D,
    inputs: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    output = []
    for start in range(0, int(inputs.shape[0]), int(batch_size)):
        batch = (inputs[start : start + int(batch_size)] - input_mean) / input_std
        tensor = torch.from_numpy(batch.astype(np.float32)).to(device)
        output.append(model.branch_features(tensor).cpu().numpy())
    features = np.concatenate(output, axis=0).astype(np.float32)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1.0e-8)


def select_kmeans_representatives(
    features: np.ndarray,
    candidates: np.ndarray,
    total: int,
    seed: int,
) -> tuple[np.ndarray, dict]:
    local_features = np.asarray(features[candidates], dtype=np.float32)
    n_select = min(int(total), int(candidates.size))
    kmeans = MiniBatchKMeans(
        n_clusters=n_select,
        random_state=int(seed),
        n_init=3,
        batch_size=min(2048, max(256, int(candidates.size))),
        max_iter=100,
        reassignment_ratio=0.0,
    ).fit(local_features)
    labels = kmeans.labels_
    selected_positions: list[int] = []
    for cluster in range(n_select):
        positions = np.flatnonzero(labels == cluster)
        if positions.size == 0:
            continue
        distances = np.sum(
            (local_features[positions] - kmeans.cluster_centers_[cluster]) ** 2,
            axis=1,
        )
        selected_positions.append(int(positions[int(np.argmin(distances))]))

    selected_mask = np.zeros(candidates.size, dtype=bool)
    selected_mask[selected_positions] = True
    if len(selected_positions) < n_select:
        if selected_positions:
            distances = np.full(candidates.size, np.inf, dtype=np.float32)
            for position in selected_positions:
                new_distance = np.sum(
                    (local_features - local_features[position][None, :]) ** 2,
                    axis=1,
                )
                distances = np.minimum(distances, new_distance)
        else:
            distances = np.sum(local_features**2, axis=1)
        while len(selected_positions) < n_select:
            distances[selected_mask] = -np.inf
            position = int(np.argmax(distances))
            selected_positions.append(position)
            selected_mask[position] = True
            new_distance = np.sum(
                (local_features - local_features[position][None, :]) ** 2,
                axis=1,
            )
            distances = np.minimum(distances, new_distance)

    selected = candidates[np.asarray(selected_positions, dtype=np.int64)]
    diagnostics = {
        "kind": "kmeans_branch_latent",
        "inertia": float(kmeans.inertia_),
        "empty_clusters": int(n_select - np.unique(labels).size),
        "selected_n": int(selected.size),
    }
    return np.sort(selected.astype(np.int64)), diagnostics


def cross_fitted_residuals(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    labeled: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    train_config: TrainConfig,
    acquisition_config: AcquisitionConfig,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, list[DeepONet1D], np.ndarray]:
    """为每个已标注样本计算真正的 out-of-fold Relative-L2 残差。

    若直接用一个模型在自己的训练样本上计算残差，过拟合会让风险目标偏小。
    这里将 ``labeled`` 分为 F 折：第 f 个 probe 只训练其余 F-1 折，并只
    预测第 f 折。拼回后的 ``oof_prediction`` 因而没有样本内预测。

    返回的 probe 模型还会用于 ensemble-variance 消融和 oracle 信号诊断；
    正式 Residual-Tail 的风险标签仅来自第一项 OOF 残差。
    """
    if acquisition_config.residual_target_mode == "in_sample":
        return in_sample_residuals(
            train_a,
            train_u,
            x,
            labeled,
            input_mean,
            input_std,
            train_config,
            seed,
            device,
        )
    if acquisition_config.residual_target_mode != "cross_fitted":
        raise ValueError(
            f"Unknown residual target mode: {acquisition_config.residual_target_mode}"
        )
    labeled = np.asarray(labeled, dtype=np.int64)
    if labeled.size < int(acquisition_config.folds) * 2:
        raise ValueError("The labeled set is too small for cross-fitting")
    splitter = KFold(
        n_splits=int(acquisition_config.folds),
        shuffle=True,
        random_state=int(seed),
    )
    # 该数组按 labeled 的原始局部顺序保存，每个位置只被其 hold-out fold 写入。
    oof_prediction = np.empty_like(train_u[labeled], dtype=np.float32)
    fold_id = np.empty(labeled.size, dtype=np.int64)
    models = []
    for fold, (train_pos, hold_pos) in enumerate(splitter.split(labeled)):
        print(f"cross-fit fold {fold + 1}/{acquisition_config.folds}", flush=True)
        # fold-specific seed 让三次 probe 可复现，同时避免完全相同的初始化。
        model, _ = train_model(
            train_a,
            train_u,
            x,
            labeled[train_pos],
            input_mean,
            input_std,
            train_config,
            seed=int(seed) + 1009 * (fold + 1),
            device=device,
        )
        oof_prediction[hold_pos] = predict(
            model,
            train_a[labeled[hold_pos]],
            x,
            input_mean,
            input_std,
            train_config.batch_size,
            device,
        )
        fold_id[hold_pos] = fold
        models.append(model)
    return per_sample_relative_l2(oof_prediction, train_u[labeled]), models, fold_id


def in_sample_residuals(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    labeled: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    train_config: TrainConfig,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, list[DeepONet1D], np.ndarray]:
    """Return residuals from one probe evaluated on its training samples.

    This deliberately biased signal is used only by the pre-registered
    ``no_crossfit`` component ablation. The architecture, schedule, and first
    probe seed offset match the proposed method; the only intervention is
    replacing out-of-fold predictions with in-sample predictions.
    """
    labeled = np.asarray(labeled, dtype=np.int64)
    print("train one in-sample residual probe", flush=True)
    model, _ = train_model(
        train_a,
        train_u,
        x,
        labeled,
        input_mean,
        input_std,
        train_config,
        seed=int(seed) + 1009,
        device=device,
    )
    prediction = predict(
        model,
        train_a[labeled],
        x,
        input_mean,
        input_std,
        train_config.batch_size,
        device,
    )
    residuals = per_sample_relative_l2(prediction, train_u[labeled])
    fold_id = np.full(labeled.size, -1, dtype=np.int64)
    return residuals, [model], fold_id


def kmeans_latent_batch(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    labeled: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    total_add: int,
    probe_config: TrainConfig,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    all_indices = np.arange(train_a.shape[0], dtype=np.int64)
    candidates = np.setdiff1d(all_indices, labeled, assume_unique=False)
    print("train one probe for KMeans branch features", flush=True)
    model, _ = train_model(
        train_a,
        train_u,
        x,
        labeled,
        input_mean,
        input_std,
        probe_config,
        seed=int(seed) + 1301,
        device=device,
    )
    features = branch_latent_features(
        model,
        train_a[candidates],
        input_mean,
        input_std,
        probe_config.batch_size,
        device,
    )
    local_candidates = np.arange(candidates.size, dtype=np.int64)
    local_selected, diagnostics = select_kmeans_representatives(
        features,
        local_candidates,
        total_add,
        seed=int(seed) + 1303,
    )
    selected = candidates[local_selected]
    trace = {
        "labeled_indices": np.asarray(labeled, dtype=np.int64),
        "candidate_indices": candidates.astype(np.int64),
        "selected_indices": selected.astype(np.int64),
        "selected_branch_features": features[local_selected].astype(np.float32),
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.sort(selected.astype(np.int64)), diagnostics, trace


def select_coreset_farthest_first(
    features: np.ndarray,
    labeled: np.ndarray,
    candidates: np.ndarray,
    total: int,
) -> tuple[np.ndarray, dict]:
    candidate_features = np.asarray(features[candidates], dtype=np.float32)
    labeled_features = np.asarray(features[labeled], dtype=np.float32)
    min_distance = np.full(candidates.size, np.inf, dtype=np.float32)
    for start in range(0, int(candidates.size), 2048):
        local = candidate_features[start : start + 2048]
        distances = (
            np.sum(local**2, axis=1, keepdims=True)
            + np.sum(labeled_features**2, axis=1)[None, :]
            - 2.0 * local @ labeled_features.T
        )
        min_distance[start : start + local.shape[0]] = np.maximum(
            distances.min(axis=1), 0.0
        )

    initial_distance = min_distance.copy()
    active = np.ones(candidates.size, dtype=bool)
    selected_positions: list[int] = []
    for _ in range(min(int(total), int(candidates.size))):
        scores = min_distance.copy()
        scores[~active] = -np.inf
        position = int(np.argmax(scores))
        selected_positions.append(position)
        active[position] = False
        new_distance = np.sum(
            (candidate_features - candidate_features[position][None, :]) ** 2,
            axis=1,
        )
        min_distance = np.minimum(min_distance, new_distance)

    positions = np.asarray(selected_positions, dtype=np.int64)
    selected = candidates[positions]
    diagnostics = {
        "kind": "coreset_branch_latent",
        "selected_initial_distance_mean": float(initial_distance[positions].mean()),
        "selected_n": int(selected.size),
    }
    return np.sort(selected.astype(np.int64)), diagnostics


def select_lcmd_representatives(
    features: np.ndarray,
    labeled: np.ndarray,
    candidates: np.ndarray,
    total: int,
) -> tuple[np.ndarray, dict]:
    """Select a representative batch with LCMD in a learned feature space.

    Labeled samples initialize the centers. Each candidate belongs to its
    closest center. At every step, LCMD chooses the cluster with the largest
    sum of squared center distances and promotes that cluster's furthest
    candidate to a new center.
    """
    features = np.asarray(features, dtype=np.float32)
    labeled = np.asarray(labeled, dtype=np.int64)
    candidates = np.asarray(candidates, dtype=np.int64)
    n_select = min(int(total), int(candidates.size))
    if labeled.size == 0:
        raise ValueError("LCMD requires at least one labeled center")
    if n_select <= 0:
        return np.empty(0, dtype=np.int64), {
            "kind": "lcmd_branch_latent",
            "initial_total_squared_distance": 0.0,
            "selected_distance_at_selection_mean": 0.0,
            "final_total_squared_distance": 0.0,
            "selected_n": 0,
        }

    candidate_features = np.asarray(features[candidates], dtype=np.float32)
    labeled_features = np.asarray(features[labeled], dtype=np.float32)
    candidate_norm = np.sum(candidate_features**2, axis=1)
    labeled_norm = np.sum(labeled_features**2, axis=1)
    min_distance = np.empty(candidates.size, dtype=np.float32)
    closest_center = np.empty(candidates.size, dtype=np.int64)
    for start in range(0, int(candidates.size), 2048):
        local = candidate_features[start : start + 2048]
        distances = (
            candidate_norm[start : start + local.shape[0], None]
            + labeled_norm[None, :]
            - 2.0 * local @ labeled_features.T
        )
        nearest = np.argmin(distances, axis=1)
        closest_center[start : start + local.shape[0]] = nearest
        min_distance[start : start + local.shape[0]] = np.maximum(
            distances[np.arange(local.shape[0]), nearest], 0.0
        )

    initial_total_distance = float(min_distance.sum(dtype=np.float64))
    active = np.ones(candidates.size, dtype=bool)
    selected_positions: list[int] = []
    selected_distances: list[float] = []
    center_count = int(labeled.size)
    for _ in range(n_select):
        active_positions = np.flatnonzero(active)
        cluster_mass = np.bincount(
            closest_center[active_positions],
            weights=min_distance[active_positions].astype(np.float64),
            minlength=center_count,
        )
        cluster = int(np.argmax(cluster_mass))
        members = active_positions[closest_center[active_positions] == cluster]
        if members.size == 0:
            members = active_positions
        position = int(members[int(np.argmax(min_distance[members]))])
        selected_positions.append(position)
        selected_distances.append(float(min_distance[position]))
        active[position] = False

        new_distance = np.maximum(
            candidate_norm
            + candidate_norm[position]
            - 2.0 * (candidate_features @ candidate_features[position]),
            0.0,
        )
        closer = active & (new_distance < min_distance)
        min_distance[closer] = new_distance[closer]
        closest_center[closer] = center_count
        min_distance[position] = 0.0
        center_count += 1

    positions = np.asarray(selected_positions, dtype=np.int64)
    selected = candidates[positions]
    diagnostics = {
        "kind": "lcmd_branch_latent",
        "initial_total_squared_distance": initial_total_distance,
        "selected_distance_at_selection_mean": float(np.mean(selected_distances)),
        "final_total_squared_distance": float(min_distance[active].sum(dtype=np.float64)),
        "selected_n": int(selected.size),
    }
    return np.sort(selected.astype(np.int64)), diagnostics


def coreset_latent_batch(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    labeled: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    total_add: int,
    probe_config: TrainConfig,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    all_indices = np.arange(train_a.shape[0], dtype=np.int64)
    candidates = np.setdiff1d(all_indices, labeled, assume_unique=False)
    print("train one probe for CoreSet branch features", flush=True)
    model, _ = train_model(
        train_a,
        train_u,
        x,
        labeled,
        input_mean,
        input_std,
        probe_config,
        seed=int(seed) + 1409,
        device=device,
    )
    features = branch_latent_features(
        model,
        train_a,
        input_mean,
        input_std,
        probe_config.batch_size,
        device,
    )
    selected, diagnostics = select_coreset_farthest_first(
        features,
        labeled,
        candidates,
        total_add,
    )
    trace = {
        "labeled_indices": np.asarray(labeled, dtype=np.int64),
        "candidate_indices": candidates.astype(np.int64),
        "selected_indices": selected.astype(np.int64),
        "selected_branch_features": features[selected].astype(np.float32),
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return selected, diagnostics, trace


def lcmd_latent_batch(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    labeled: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    total_add: int,
    probe_config: TrainConfig,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    all_indices = np.arange(train_a.shape[0], dtype=np.int64)
    candidates = np.setdiff1d(all_indices, labeled, assume_unique=False)
    print("train one probe for LCMD branch features", flush=True)
    model, _ = train_model(
        train_a,
        train_u,
        x,
        labeled,
        input_mean,
        input_std,
        probe_config,
        # Match Core-set exactly so only the batch selector changes.
        seed=int(seed) + 1409,
        device=device,
    )
    features = branch_latent_features(
        model,
        train_a,
        input_mean,
        input_std,
        probe_config.batch_size,
        device,
    )
    selected, diagnostics = select_lcmd_representatives(
        features,
        labeled,
        candidates,
        total_add,
    )
    trace = {
        "labeled_indices": np.asarray(labeled, dtype=np.int64),
        "candidate_indices": candidates.astype(np.int64),
        "selected_indices": selected.astype(np.int64),
        "selected_branch_features": features[selected].astype(np.float32),
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return selected, diagnostics, trace


def ensemble_uncertainty_batch(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    labeled: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    total_add: int,
    probe_config: TrainConfig,
    acquisition_config: AcquisitionConfig,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    all_indices = np.arange(train_a.shape[0], dtype=np.int64)
    candidates = np.setdiff1d(all_indices, labeled, assume_unique=False)
    _, models, fold_id = cross_fitted_residuals(
        train_a,
        train_u,
        x,
        labeled,
        input_mean,
        input_std,
        probe_config,
        acquisition_config,
        seed,
        device,
    )
    predictions = np.stack(
        [
            predict(
                model,
                train_a[candidates],
                x,
                input_mean,
                input_std,
                probe_config.batch_size,
                device,
            )
            for model in models
        ],
        axis=0,
    )
    uncertainty = np.mean(np.var(predictions, axis=0), axis=1)
    positions = np.argsort(uncertainty)[::-1][: int(total_add)]
    selected = np.sort(candidates[positions].astype(np.int64))
    diagnostics = {
        "kind": "ensemble_variance_topk",
        "ensemble_size": int(len(models)),
        "uncertainty_mean": float(uncertainty.mean()),
        "uncertainty_q95": float(np.quantile(uncertainty, 0.95)),
        "selected_uncertainty_mean": float(uncertainty[positions].mean()),
        "selected_n": int(selected.size),
    }
    selected_positions = np.searchsorted(candidates, selected)
    trace = {
        "labeled_indices": np.asarray(labeled, dtype=np.int64),
        "fold_ids": fold_id.astype(np.int16),
        "candidate_indices": candidates.astype(np.int64),
        "candidate_uncertainty": uncertainty.astype(np.float32),
        "selected_indices": selected.astype(np.int64),
        "selected_uncertainty": uncertainty[selected_positions].astype(np.float32),
    }
    del models, predictions
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return selected, diagnostics, trace


def power_sample_without_replacement(
    scores: np.ndarray,
    total: int,
    seed: int,
    beta: float = 1.0,
) -> np.ndarray:
    """Draw power-SBAL positions with ``p_i proportional to score_i**beta``.

    AL4PDE's public SBAL implementation uses beta=1 by default. Zero-score
    candidates are used only as a deterministic-seed uniform fallback when
    fewer than ``total`` candidates have positive uncertainty.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    total = int(total)
    if total < 0 or total > scores.size:
        raise ValueError(f"Cannot select {total} positions from {scores.size} scores")
    if float(beta) < 0.0:
        raise ValueError("SBAL beta must be non-negative")
    if total == 0:
        return np.empty(0, dtype=np.int64)
    clean = np.where(np.isfinite(scores), np.maximum(scores, 0.0), 0.0)
    weights = np.power(clean, float(beta))
    rng = np.random.default_rng(int(seed))
    positive = np.flatnonzero(weights > 0.0)
    if positive.size >= total:
        probability = weights / weights.sum()
        return np.asarray(
            rng.choice(scores.size, size=total, replace=False, p=probability),
            dtype=np.int64,
        )
    # This edge case is equivalent to exhausting all informative points, then
    # reverting to uniform sampling for the still-unfilled batch positions.
    zero = np.flatnonzero(weights <= 0.0)
    fill = rng.choice(zero, size=total - positive.size, replace=False)
    return np.concatenate([positive.astype(np.int64), np.asarray(fill, dtype=np.int64)])


def sbal_uncertainty_batch(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    labeled: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    total_add: int,
    probe_config: TrainConfig,
    acquisition_config: AcquisitionConfig,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """AL4PDE-style power SBAL using the frozen three-probe variance score."""
    all_indices = np.arange(train_a.shape[0], dtype=np.int64)
    candidates = np.setdiff1d(all_indices, labeled, assume_unique=False)
    _, models, fold_id = cross_fitted_residuals(
        train_a,
        train_u,
        x,
        labeled,
        input_mean,
        input_std,
        probe_config,
        acquisition_config,
        seed,
        device,
    )
    predictions = np.stack(
        [
            predict(
                model,
                train_a[candidates],
                x,
                input_mean,
                input_std,
                probe_config.batch_size,
                device,
            )
            for model in models
        ],
        axis=0,
    )
    uncertainty = np.mean(np.var(predictions, axis=0), axis=1)
    beta = 1.0
    positions = power_sample_without_replacement(
        uncertainty,
        total_add,
        seed=int(seed) + 6197,
        beta=beta,
    )
    selected = np.sort(candidates[positions].astype(np.int64))
    selected_positions = np.searchsorted(candidates, selected)
    diagnostics = {
        "kind": "ensemble_variance_power_sbal",
        "ensemble_size": int(len(models)),
        "power_beta": beta,
        "uncertainty_mean": float(uncertainty.mean()),
        "uncertainty_q95": float(np.quantile(uncertainty, 0.95)),
        "selected_uncertainty_mean": float(uncertainty[positions].mean()),
        "selected_n": int(selected.size),
    }
    trace = {
        "labeled_indices": np.asarray(labeled, dtype=np.int64),
        "fold_ids": fold_id.astype(np.int16),
        "candidate_indices": candidates.astype(np.int64),
        "candidate_uncertainty": uncertainty.astype(np.float32),
        "selected_indices": selected.astype(np.int64),
        "selected_uncertainty": uncertainty[selected_positions].astype(np.float32),
        "power_beta": np.asarray(beta, dtype=np.float32),
    }
    del models, predictions
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return selected, diagnostics, trace


@torch.no_grad()
def regression_badge_embeddings(
    model: DeepONet1D,
    inputs: np.ndarray,
    x: np.ndarray,
    ensemble_mean_prediction: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    batch_size: int,
    projection_dim: int,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    """Projected last-branch-layer gradients against an ensemble pseudo-target."""
    model.eval()
    x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
    trunk = model.trunk(x_tensor[:, None] if x_tensor.ndim == 1 else x_tensor)
    latent_dim = int(trunk.shape[1])
    width = int(model.branch.net[-1].in_features)
    rng = np.random.default_rng(int(seed))
    left = torch.from_numpy(
        (rng.standard_normal((latent_dim, int(projection_dim))) / np.sqrt(latent_dim)).astype(
            np.float32
        )
    ).to(device)
    right = torch.from_numpy(
        (rng.standard_normal((width, int(projection_dim))) / np.sqrt(width)).astype(np.float32)
    ).to(device)
    output = []
    for start in range(0, int(inputs.shape[0]), int(batch_size)):
        batch = (inputs[start : start + int(batch_size)] - input_mean) / input_std
        branch_input = torch.from_numpy(batch.astype(np.float32)).to(device)
        penultimate = model.branch_penultimate_features(branch_input)
        coefficients = model.branch.net[-1](penultimate)
        prediction = (
            torch.einsum("bd,nd->bn", coefficients, trunk) / np.sqrt(latent_dim) + model.bias
        )
        pseudo_target = torch.from_numpy(
            ensemble_mean_prediction[start : start + int(batch_size)].astype(np.float32)
        ).to(device)
        residual = prediction - pseudo_target
        denominator = torch.mean(pseudo_target**2, dim=1).clamp_min(1.0e-8)
        coefficient_gradient = (
            (2.0 / (prediction.shape[1] * np.sqrt(latent_dim)))
            * torch.matmul(residual, trunk)
            / denominator[:, None]
        )
        projected = (coefficient_gradient @ left) * (penultimate @ right)
        output.append((projected / np.sqrt(int(projection_dim))).cpu().numpy())
    return np.concatenate(output, axis=0).astype(np.float32)


def select_badge_kmeans_plus_plus(
    embeddings: np.ndarray,
    candidates: np.ndarray,
    total: int,
    seed: int,
) -> tuple[np.ndarray, dict]:
    n_select = min(int(total), int(candidates.size))
    _, positions = kmeans_plusplus(
        np.asarray(embeddings, dtype=np.float32),
        n_clusters=n_select,
        random_state=int(seed),
    )
    positions = np.asarray(positions, dtype=np.int64)
    positions = np.asarray(list(dict.fromkeys(positions.tolist())), dtype=np.int64)
    if positions.size < n_select:
        norms = np.linalg.norm(embeddings, axis=1)
        remaining = np.setdiff1d(np.arange(candidates.size), positions, assume_unique=False)
        fill = remaining[np.argsort(norms[remaining])[::-1][: n_select - positions.size]]
        positions = np.concatenate([positions, fill])
    selected = candidates[positions]
    norms = np.linalg.norm(embeddings, axis=1)
    diagnostics = {
        "kind": "badge_regression_projected_gradient",
        "gradient_norm_mean": float(norms.mean()),
        "gradient_norm_q95": float(np.quantile(norms, 0.95)),
        "selected_gradient_norm_mean": float(norms[positions].mean()),
        "selected_n": int(selected.size),
    }
    return np.sort(selected.astype(np.int64)), diagnostics


def badge_regression_batch(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    labeled: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    total_add: int,
    probe_config: TrainConfig,
    acquisition_config: AcquisitionConfig,
    projection_dim: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    all_indices = np.arange(train_a.shape[0], dtype=np.int64)
    candidates = np.setdiff1d(all_indices, labeled, assume_unique=False)
    _, models, fold_id = cross_fitted_residuals(
        train_a,
        train_u,
        x,
        labeled,
        input_mean,
        input_std,
        probe_config,
        acquisition_config,
        seed,
        device,
    )
    predictions = np.stack(
        [
            predict(
                model,
                train_a[candidates],
                x,
                input_mean,
                input_std,
                probe_config.batch_size,
                device,
            )
            for model in models
        ],
        axis=0,
    )
    ensemble_mean = predictions.mean(axis=0)
    embeddings = regression_badge_embeddings(
        models[0],
        train_a[candidates],
        x,
        ensemble_mean,
        input_mean,
        input_std,
        probe_config.batch_size,
        projection_dim,
        seed=int(seed) + 1709,
        device=device,
    )
    selected, diagnostics = select_badge_kmeans_plus_plus(
        embeddings,
        candidates,
        total_add,
        seed=int(seed) + 1721,
    )
    diagnostics.update(
        {
            "projection_dim": int(projection_dim),
            "ensemble_size": int(len(models)),
        }
    )
    selected_positions = np.searchsorted(candidates, selected)
    trace = {
        "labeled_indices": np.asarray(labeled, dtype=np.int64),
        "fold_ids": fold_id.astype(np.int16),
        "candidate_indices": candidates.astype(np.int64),
        "candidate_gradient_norm": np.linalg.norm(embeddings, axis=1).astype(np.float32),
        "selected_indices": selected.astype(np.int64),
        "selected_gradient_embedding": embeddings[selected_positions].astype(np.float32),
    }
    del models, predictions
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return selected, diagnostics, trace


def fit_risk_predictor(
    features: np.ndarray,
    residuals: np.ndarray,
    quantile: float,
    seed: int,
) -> HistGradientBoostingRegressor:
    """拟合输入特征到 OOF 残差上分位数的非参数风险模型。

    quantile loss 不预测平均残差，而预测给定输入下较保守的高分位残差。
    ``min_leaf`` 随当前已标注集缩放，其他参数在所有正式实验中冻结。
    """
    min_leaf = max(5, min(20, int(features.shape[0]) // 20))
    regressor = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=float(quantile),
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=15,
        min_samples_leaf=min_leaf,
        l2_regularization=1.0,
        random_state=int(seed),
    )
    regressor.fit(features, residuals)
    return regressor


def weighted_cvar(values: np.ndarray, weights: np.ndarray, alpha: float) -> float:
    """计算离散、带概率权重的上尾 CVaR。

    ``values[k]`` 是区域风险，``weights[k]`` 是部署质量 p_k。实现从最高
    风险区域开始累积恰好 ``1-alpha`` 的概率质量；边界区域只取所需的
    分数权重。该算法等价于离散形式
    min_eta eta + sum_k p_k (R_k-eta)_+ / (1-alpha)。
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not valid.any():
        return 0.0
    values = values[valid]
    weights = weights[valid]
    weights /= weights.sum()
    tail_mass = max(1.0 - float(alpha), 1.0e-8)
    # 由最危险区域向下填满上尾概率质量，避免把簇数误当成相等权重。
    order = np.argsort(values)[::-1]
    remaining = tail_mass
    total = 0.0
    for index in order.tolist():
        used = min(float(weights[index]), remaining)
        total += used * float(values[index])
        remaining -= used
        if remaining <= 1.0e-12:
            break
    return total / tail_mass


def post_query_region_risk(
    region_risk: np.ndarray,
    labeled_counts: np.ndarray,
    quotas: np.ndarray,
    exponent: float,
    smoothing: float,
) -> np.ndarray:
    """用冻结的幂律学习曲线近似分配 q_k 个标签后的区域风险。

    R_k(q_k) = R_k(0) * ((n_k+s)/(n_k+q_k+s))**beta。
    它仅用于比较配额的预期边际收益，不会替代实际网络训练或测试。
    """
    before = np.asarray(labeled_counts, dtype=np.float64) + float(smoothing)
    after = before + np.asarray(quotas, dtype=np.float64)
    return np.asarray(region_risk, dtype=np.float64) * (before / np.maximum(after, 1.0)) ** float(exponent)


def allocate_tail_budget(
    candidate_clusters: np.ndarray,
    region_risk: np.ndarray,
    labeled_counts: np.ndarray,
    target_mass: np.ndarray,
    total: int,
    config: AcquisitionConfig,
) -> np.ndarray:
    """以贪心边际 CVaR 降幅为一个查询 batch 分配整数区域配额。

    每次尝试将一个标签加到某个仍有容量的簇，重新计算查询后区域风险和
    加权 CVaR，并选择下降量最大的簇。它是可解释的组合优化近似，不是
    对全局整数规划最优性的声明。
    """
    clusters = int(region_risk.size)
    available = np.bincount(candidate_clusters, minlength=clusters).astype(np.int64)
    quotas = np.zeros(clusters, dtype=np.int64)
    eligible = (available > 0) & (target_mass > 0.0)
    # batch 足够时先让每个有候选且有部署质量的区域至少得到一个位置。
    if int(total) >= int(eligible.sum()):
        quotas[eligible] = 1
    # 30% 上限防止一个高风险簇吞掉整个 batch。
    cap = max(1, int(np.ceil(float(config.max_cluster_fraction) * int(total))))
    cap_by_cluster = np.minimum(available, cap)

    while int(quotas.sum()) < int(total):
        current_risk = post_query_region_risk(
            region_risk,
            labeled_counts,
            quotas,
            config.learning_exponent,
            config.count_smoothing,
        )
        current_objective = weighted_cvar(current_risk, target_mass, config.cvar_alpha)
        best_cluster = -1
        best_reduction = -np.inf
        best_fallback = -np.inf
        # 穷举“下一枚标签放在哪个簇”，但不在簇内逐样本穷举。
        for cluster in range(clusters):
            if quotas[cluster] >= cap_by_cluster[cluster]:
                continue
            trial = quotas.copy()
            trial[cluster] += 1
            trial_risk = post_query_region_risk(
                region_risk,
                labeled_counts,
                trial,
                config.learning_exponent,
                config.count_smoothing,
            )
            reduction = current_objective - weighted_cvar(trial_risk, target_mass, config.cvar_alpha)
            # CVaR 降幅相同，用部署质量加权的局部风险下降作确定性 tie-break。
            fallback = float(target_mass[cluster]) * float(current_risk[cluster] - trial_risk[cluster])
            if reduction > best_reduction + 1.0e-15 or (
                abs(reduction - best_reduction) <= 1.0e-15 and fallback > best_fallback
            ):
                best_cluster = cluster
                best_reduction = reduction
                best_fallback = fallback
        if best_cluster < 0:
            remaining_capacity = available - quotas
            best_cluster = int(np.argmax(remaining_capacity))
            if remaining_capacity[best_cluster] <= 0:
                break
        quotas[best_cluster] += 1
    return quotas


def allocate_static_tail_budget(
    candidate_clusters: np.ndarray,
    region_risk: np.ndarray,
    target_mass: np.ndarray,
    total: int,
    config: AcquisitionConfig,
) -> np.ndarray:
    """Static target-mass-times-risk quotas without marginal learning returns."""
    clusters = int(region_risk.size)
    available = np.bincount(candidate_clusters, minlength=clusters).astype(np.int64)
    scores = np.maximum(np.asarray(region_risk, dtype=np.float64), 0.0) * np.maximum(
        np.asarray(target_mass, dtype=np.float64), 0.0
    )
    if not np.any(scores > 0.0):
        scores = np.maximum(np.asarray(target_mass, dtype=np.float64), 0.0)
    if not np.any(scores > 0.0):
        scores = (available > 0).astype(np.float64)
    desired = scores / scores.sum() * int(total)
    quotas = np.zeros(clusters, dtype=np.int64)
    cap = max(1, int(np.ceil(float(config.max_cluster_fraction) * int(total))))
    cap_by_cluster = np.minimum(available, cap)
    while int(quotas.sum()) < int(total):
        eligible = quotas < cap_by_cluster
        if not eligible.any():
            eligible = quotas < available
            if not eligible.any():
                break
        deficits = desired - quotas.astype(np.float64)
        deficits[~eligible] = -np.inf
        quotas[int(np.argmax(deficits))] += 1
    return quotas


def allocate_target_mass_budget(
    candidate_clusters: np.ndarray,
    labeled_counts: np.ndarray,
    target_mass: np.ndarray,
    total: int,
    config: AcquisitionConfig,
) -> np.ndarray:
    """Allocate a batch toward target regional coverage without using risk."""
    clusters = int(target_mass.size)
    available = np.bincount(candidate_clusters, minlength=clusters).astype(np.int64)
    quotas = np.zeros(clusters, dtype=np.int64)
    cap = max(1, int(np.ceil(float(config.max_cluster_fraction) * int(total))))
    cap_by_cluster = np.minimum(available, cap)
    desired_final = np.asarray(target_mass, dtype=np.float64) * (
        float(np.asarray(labeled_counts).sum()) + int(total)
    )

    while int(quotas.sum()) < int(total):
        eligible = quotas < cap_by_cluster
        if not eligible.any():
            # A strict fractional cap can be infeasible when very few clusters
            # are nonempty. Relax it only enough to finish the requested batch.
            eligible = quotas < available
            if not eligible.any():
                break
        deficits = desired_final - (
            np.asarray(labeled_counts, dtype=np.float64) + quotas.astype(np.float64)
        )
        deficits[~eligible] = -np.inf
        cluster = int(np.argmax(deficits))
        quotas[cluster] += 1
    return quotas


def clipped_risk_weighted_coverage(
    features: np.ndarray,
    risks: np.ndarray,
    clusters: np.ndarray,
    labeled: np.ndarray,
    candidates: np.ndarray,
    quotas: np.ndarray,
) -> np.ndarray:
    """在每个已获配额的区域内选择“高风险且不重复”的具体样本。

    距离始终是标准化稳定输入特征 ``features`` 中的平方欧氏距离，绝不是
    未知 PDE 输出之间的距离。风险和距离均在区域内按 95% 分位数截断，
    防止单个异常值控制整批选择。
    """
    selected: list[int] = []
    for cluster, quota in enumerate(np.asarray(quotas, dtype=np.int64).tolist()):
        if quota <= 0:
            continue
        local = candidates[clusters[candidates] == cluster]
        if local.size == 0:
            continue
        local_features = features[local]
        local_risk = np.maximum(risks[local], 0.0)
        # 对极端风险预测做 winsorization，但保留区域内大部分风险排序。
        risk_cap = max(float(np.quantile(local_risk, 0.95)), 1.0e-8)
        clipped_risk = np.minimum(local_risk, risk_cap)
        labeled_local = labeled[clusters[labeled] == cluster]
        first_position: int | None = None
        if labeled_local.size:
            # d_i：候选点到同一区域内最近已标注点的平方欧氏距离。
            distances = np.min(
                np.sum((local_features[:, None, :] - features[labeled_local][None, :, :]) ** 2, axis=2),
                axis=1,
            )
        else:
            # 冷启动区域没有已标注锚点：先选最靠近风险加权中心的代表点。
            weights = clipped_risk + 1.0e-6
            center = np.average(local_features, axis=0, weights=weights)
            center_distances = np.sum((local_features - center[None, :]) ** 2, axis=1)
            first_position = int(np.argmin(center_distances))
            distances = np.full(local.size, np.inf, dtype=np.float64)

        active = np.ones(local.size, dtype=bool)
        for local_step in range(min(int(quota), int(local.size))):
            if local_step == 0 and first_position is not None:
                position = first_position
                chosen = int(local[position])
                selected.append(chosen)
                active[position] = False
                distances = np.sum((local_features - features[chosen][None, :]) ** 2, axis=1)
                continue
            # 每选一个点后，farthest-first 距离都相对新的已覆盖集合更新。
            distance_cap = max(float(np.quantile(distances[active], 0.95)), 1.0e-8)
            clipped_distance = np.minimum(distances, distance_cap)
            risk_scale = clipped_risk / max(float(np.median(clipped_risk[active])), 1.0e-8)
            # sqrt 温和地偏向高风险；0.25 下限避免低风险点完全失去覆盖机会。
            score = np.sqrt(np.maximum(risk_scale, 0.25)) * clipped_distance
            score[~active] = -np.inf
            position = int(np.argmax(score))
            chosen = int(local[position])
            selected.append(chosen)
            active[position] = False
            new_distance = np.sum((local_features - features[chosen][None, :]) ** 2, axis=1)
            distances = np.minimum(distances, new_distance)
    return np.asarray(selected, dtype=np.int64)


def random_within_clusters(
    clusters: np.ndarray,
    candidates: np.ndarray,
    quotas: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Sample uniformly inside each cluster after quotas have been fixed."""
    rng = np.random.default_rng(int(seed))
    selected: list[int] = []
    for cluster, quota in enumerate(np.asarray(quotas, dtype=np.int64).tolist()):
        if quota <= 0:
            continue
        local = candidates[clusters[candidates] == cluster]
        if local.size == 0:
            continue
        chosen = rng.choice(local, size=min(int(quota), int(local.size)), replace=False)
        selected.extend(np.asarray(chosen, dtype=np.int64).tolist())
    return np.asarray(selected, dtype=np.int64)


def highest_risk_within_clusters(
    risks: np.ndarray,
    clusters: np.ndarray,
    candidates: np.ndarray,
    quotas: np.ndarray,
) -> np.ndarray:
    """Take the highest predicted-risk candidates under fixed cluster quotas.

    This is the ``no_diversity`` intervention: allocation and predicted risk
    are unchanged, while every distance/coverage term is removed. Candidate
    indices provide a deterministic ascending tie-break.
    """
    risks = np.asarray(risks, dtype=np.float64)
    clusters = np.asarray(clusters, dtype=np.int64)
    candidates = np.sort(np.asarray(candidates, dtype=np.int64))
    quotas = np.asarray(quotas, dtype=np.int64)
    selected: list[int] = []
    for cluster, quota in enumerate(quotas.tolist()):
        if quota <= 0:
            continue
        local = candidates[clusters[candidates] == cluster]
        if int(quota) > int(local.size):
            raise ValueError(f"Cluster {cluster} quota exceeds candidate capacity")
        order = np.argsort(-risks[local], kind="stable")
        selected.extend(local[order[: int(quota)]].tolist())
    return np.sort(np.asarray(selected, dtype=np.int64))


def target_mass_random_batch(
    pool_size: int,
    labeled: np.ndarray,
    partition: RegionPartition,
    total_add: int,
    acquisition_config: AcquisitionConfig,
    seed: int,
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """Target-mass coverage allocation followed by random within-region sampling."""
    all_indices = np.arange(int(pool_size), dtype=np.int64)
    candidates = np.setdiff1d(all_indices, labeled, assume_unique=False)
    labeled_counts = np.bincount(
        partition.train_clusters[labeled], minlength=int(acquisition_config.clusters)
    ).astype(np.int64)
    candidate_clusters = partition.train_clusters[candidates]
    quotas = allocate_target_mass_budget(
        candidate_clusters,
        labeled_counts,
        partition.target_mass,
        total_add,
        acquisition_config,
    )
    selected = random_within_clusters(
        partition.train_clusters,
        candidates,
        quotas,
        seed=int(seed) + 4243,
    )
    if selected.size < int(total_add):
        remaining = np.setdiff1d(candidates, selected, assume_unique=False)
        rng = np.random.default_rng(int(seed) + 8111)
        fill = rng.choice(remaining, size=int(total_add) - selected.size, replace=False)
        selected = np.concatenate([selected, np.asarray(fill, dtype=np.int64)])

    diagnostics = {
        "kind": "target_mass_coverage",
        "labeled_counts": labeled_counts.astype(int).tolist(),
        "target_mass": partition.target_mass.astype(float).tolist(),
        "quotas": quotas.astype(int).tolist(),
        "within_selector": "random",
        "selected_n": int(selected.size),
    }
    trace = {
        "labeled_indices": np.asarray(labeled, dtype=np.int64),
        "candidate_indices": candidates.astype(np.int64),
        "candidate_clusters": candidate_clusters.astype(np.int16),
        "selected_indices": selected.astype(np.int64),
    }
    return np.sort(selected.astype(np.int64)), diagnostics, trace


def allocate_weighted_cluster_budget(
    weights: np.ndarray,
    available: np.ndarray,
    total: int,
) -> np.ndarray:
    """Deterministically apportion a batch by highest averages ``w_k/(q_k+1)``."""
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    available = np.asarray(available, dtype=np.int64).reshape(-1)
    total = int(total)
    if weights.shape != available.shape:
        raise ValueError("weights and available must have identical shapes")
    if total < 0 or total > int(np.maximum(available, 0).sum()):
        raise ValueError("Requested cluster budget exceeds candidate capacity")
    clean = np.where(np.isfinite(weights), np.maximum(weights, 0.0), 0.0)
    clean[available <= 0] = 0.0
    if not np.any(clean > 0.0):
        clean = (available > 0).astype(np.float64)
    quotas = np.zeros_like(available)
    while int(quotas.sum()) < total:
        eligible = quotas < available
        priority = np.full(clean.shape, -np.inf, dtype=np.float64)
        priority[eligible] = clean[eligible] / (quotas[eligible] + 1.0)
        quotas[int(np.argmax(priority))] += 1
    return quotas


def farthest_first_within_clusters(
    features: np.ndarray,
    clusters: np.ndarray,
    labeled: np.ndarray,
    candidates: np.ndarray,
    quotas: np.ndarray,
) -> np.ndarray:
    """Select a pure farthest-first diverse batch independently in each cluster."""
    features = np.asarray(features, dtype=np.float64)
    clusters = np.asarray(clusters, dtype=np.int64)
    labeled = np.asarray(labeled, dtype=np.int64)
    candidates = np.asarray(candidates, dtype=np.int64)
    quotas = np.asarray(quotas, dtype=np.int64)
    selected: list[int] = []
    for cluster, quota in enumerate(quotas.tolist()):
        local = candidates[clusters[candidates] == cluster]
        if quota <= 0:
            continue
        if int(quota) > int(local.size):
            raise ValueError(f"Cluster {cluster} quota exceeds candidate capacity")
        local_features = features[local]
        active = np.ones(local.size, dtype=bool)
        anchors = labeled[clusters[labeled] == cluster]
        if anchors.size:
            distances = np.min(
                np.sum(
                    (local_features[:, None, :] - features[anchors][None, :, :]) ** 2,
                    axis=2,
                ),
                axis=1,
            )
            steps_left = int(quota)
        else:
            # With no labeled anchor, begin at the most representative local
            # candidate and let farthest-first spread the rest of the quota.
            centroid = np.mean(local_features, axis=0)
            first = int(np.argmin(np.sum((local_features - centroid[None, :]) ** 2, axis=1)))
            chosen = int(local[first])
            selected.append(chosen)
            active[first] = False
            distances = np.sum((local_features - features[chosen][None, :]) ** 2, axis=1)
            steps_left = int(quota) - 1
        for _ in range(steps_left):
            position = int(np.argmax(np.where(active, distances, -np.inf)))
            chosen = int(local[position])
            selected.append(chosen)
            active[position] = False
            new_distance = np.sum(
                (local_features - features[chosen][None, :]) ** 2, axis=1
            )
            distances = np.minimum(distances, new_distance)
    return np.sort(np.asarray(selected, dtype=np.int64))


def rank_product_within_clusters(
    features: np.ndarray,
    risks: np.ndarray,
    clusters: np.ndarray,
    labeled: np.ndarray,
    candidates: np.ndarray,
    quotas: np.ndarray,
) -> np.ndarray:
    """Select points that jointly rank high in residual risk and coverage.

    Risk and squared distance are converted to empirical percentile ranks
    inside each fixed input cluster.  Their product is scale-free and treats
    the two criteria symmetrically, so this selector needs no clipping level,
    exponent, floor, or mixing coefficient.  Ties are deterministic because
    ``candidates`` and the returned indices are sorted.
    """
    features = np.asarray(features, dtype=np.float64)
    risks = np.maximum(np.asarray(risks, dtype=np.float64), 0.0)
    clusters = np.asarray(clusters, dtype=np.int64)
    labeled = np.asarray(labeled, dtype=np.int64)
    candidates = np.sort(np.asarray(candidates, dtype=np.int64))
    selected: list[int] = []

    for cluster, quota in enumerate(np.asarray(quotas, dtype=np.int64).tolist()):
        if quota <= 0:
            continue
        local = candidates[clusters[candidates] == cluster]
        if local.size == 0:
            continue
        local_features = features[local]
        risk_rank = rankdata(risks[local], method="average") / float(local.size)
        active = np.ones(local.size, dtype=bool)
        labeled_local = labeled[clusters[labeled] == cluster]

        if labeled_local.size:
            distances = np.min(
                np.sum(
                    (local_features[:, None, :] - features[labeled_local][None, :, :]) ** 2,
                    axis=2,
                ),
                axis=1,
            )
        else:
            # With no anchor, start from the highest predicted-risk point.  The
            # sorted local indices make equal-risk ties deterministic.
            first_position = int(np.argmax(risk_rank))
            chosen = int(local[first_position])
            selected.append(chosen)
            active[first_position] = False
            distances = np.sum((local_features - features[chosen][None, :]) ** 2, axis=1)

        remaining_quota = min(int(quota), int(local.size)) - int(not active.all())
        for _ in range(max(remaining_quota, 0)):
            positions = np.flatnonzero(active)
            if positions.size == 0:
                break
            distance_rank = rankdata(distances[positions], method="average") / float(
                positions.size
            )
            score = risk_rank[positions] * distance_rank
            position = int(positions[int(np.argmax(score))])
            chosen = int(local[position])
            selected.append(chosen)
            active[position] = False
            new_distance = np.sum((local_features - features[chosen][None, :]) ** 2, axis=1)
            distances = np.minimum(distances, new_distance)

    return np.sort(np.asarray(selected, dtype=np.int64))


def signal_diagnostics(
    models: list[DeepONet1D],
    candidates: np.ndarray,
    predicted_risk: np.ndarray,
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    batch_size: int,
    device: torch.device,
    candidate_clusters: np.ndarray,
    region_risk: np.ndarray,
    candidate_predictions: np.ndarray | None = None,
) -> dict[str, float]:
    predictions = (
        np.asarray(candidate_predictions, dtype=np.float32)
        if candidate_predictions is not None
        else np.stack(
            [
                predict(
                    model,
                    train_a[candidates],
                    x,
                    input_mean,
                    input_std,
                    batch_size,
                    device,
                )
                for model in models
            ],
            axis=0,
        )
    )
    mean_prediction = predictions.mean(axis=0)
    true_error = per_sample_relative_l2(mean_prediction, train_u[candidates])
    variance = np.mean(np.var(predictions, axis=0), axis=1)
    risk_score = predicted_risk[candidates]

    def correlation(left: np.ndarray, right: np.ndarray) -> float:
        value = spearmanr(left, right).statistic
        return float(value) if np.isfinite(value) else 0.0

    worst_n = max(1, int(np.ceil(0.10 * candidates.size)))
    predicted_n = max(worst_n, int(np.ceil(0.20 * candidates.size)))
    true_worst = set(np.argsort(true_error)[-worst_n:].tolist())

    def recall(score: np.ndarray) -> float:
        predicted = set(np.argsort(score)[-predicted_n:].tolist())
        return float(len(true_worst.intersection(predicted)) / worst_n)

    cluster_error_q95 = np.full(region_risk.shape, np.nan, dtype=np.float64)
    for cluster in range(region_risk.size):
        mask = candidate_clusters == cluster
        if np.any(mask):
            cluster_error_q95[cluster] = float(np.quantile(true_error[mask], 0.95))
    valid_clusters = np.isfinite(cluster_error_q95)
    cluster_correlation = (
        correlation(region_risk[valid_clusters], cluster_error_q95[valid_clusters])
        if int(valid_clusters.sum()) >= 2
        else 0.0
    )

    return {
        "risk_error_spearman": correlation(risk_score, true_error),
        "variance_error_spearman": correlation(variance, true_error),
        "risk_worst10_recall_at20": recall(risk_score),
        "variance_worst10_recall_at20": recall(variance),
        "candidate_error_mean": float(true_error.mean()),
        "candidate_error_q95": float(np.quantile(true_error, 0.95)),
        "cluster_risk_error_q95_spearman": cluster_correlation,
        "cluster_error_q95": cluster_error_q95.tolist(),
    }


def crossfit_residual_diversity_batch(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    labeled: np.ndarray,
    partition: RegionPartition,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    total_add: int,
    probe_config: TrainConfig,
    acquisition_config: AcquisitionConfig,
    seed: int,
    device: torch.device,
    run_oracle_diagnostics: bool = True,
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """Simplified CFRD: input clusters, cross-fit residuals, and diversity."""
    all_indices = np.arange(train_a.shape[0], dtype=np.int64)
    candidates = np.setdiff1d(all_indices, labeled, assume_unique=False)
    residuals, models, fold_id = cross_fitted_residuals(
        train_a,
        train_u,
        x,
        labeled,
        input_mean,
        input_std,
        probe_config,
        acquisition_config,
        seed,
        device,
    )
    global_risk = float(np.mean(residuals))
    region_risk = np.full(int(acquisition_config.clusters), global_risk, dtype=np.float64)
    labeled_clusters = partition.train_clusters[labeled]
    for cluster in range(int(acquisition_config.clusters)):
        local = residuals[labeled_clusters == cluster]
        if local.size:
            region_risk[cluster] = float(np.mean(local))
    candidate_clusters = partition.train_clusters[candidates]
    available = np.bincount(
        candidate_clusters, minlength=int(acquisition_config.clusters)
    ).astype(np.int64)
    allocation_weights = np.maximum(partition.target_mass, 0.0) * np.maximum(
        region_risk, 0.0
    )
    quotas = allocate_weighted_cluster_budget(allocation_weights, available, total_add)
    selected = farthest_first_within_clusters(
        partition.train_features,
        partition.train_clusters,
        labeled,
        candidates,
        quotas,
    )
    if selected.size != int(total_add):
        raise AssertionError(
            f"CFRD selected {selected.size} samples but requested {total_add}"
        )
    predicted_risk = region_risk[partition.train_clusters]
    diagnostics = {
        "kind": "crossfit_residual_diversity",
        "cross_fitted_residual_mean": global_risk,
        "fold_ids": fold_id.astype(int).tolist(),
        "labeled_counts": np.bincount(
            labeled_clusters, minlength=int(acquisition_config.clusters)
        ).astype(int).tolist(),
        "target_mass": partition.target_mass.astype(float).tolist(),
        "region_risk": region_risk.astype(float).tolist(),
        "allocation_weights": allocation_weights.astype(float).tolist(),
        "quotas": quotas.astype(int).tolist(),
        "risk_estimator": "cluster_mean_oof_relative_l2",
        "allocator": "target_mass_times_risk_highest_averages",
        "within_selector": "unweighted_farthest_first",
        "selected_n": int(selected.size),
    }
    if run_oracle_diagnostics:
        diagnostics.update(
            signal_diagnostics(
                models,
                candidates,
                predicted_risk,
                train_a,
                train_u,
                x,
                input_mean,
                input_std,
                probe_config.batch_size,
                device,
                candidate_clusters,
                region_risk,
            )
        )
    trace = {
        "labeled_indices": labeled.astype(np.int64),
        "cross_fitted_residuals": residuals.astype(np.float32),
        "fold_ids": fold_id.astype(np.int16),
        "candidate_indices": candidates.astype(np.int64),
        "candidate_clusters": candidate_clusters.astype(np.int16),
        "predicted_candidate_risk": predicted_risk[candidates].astype(np.float32),
        "region_risk": region_risk.astype(np.float32),
        "allocation_weights": allocation_weights.astype(np.float32),
        "quotas": quotas.astype(np.int64),
        "selected_indices": selected.astype(np.int64),
    }
    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return selected, diagnostics, trace


def residual_tail_batch(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    labeled: np.ndarray,
    partition: RegionPartition,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    total_add: int,
    probe_config: TrainConfig,
    acquisition_config: AcquisitionConfig,
    seed: int,
    device: torch.device,
    run_oracle_diagnostics: bool = True,
    within_selector: str = "risk_weighted_coverage",
    risk_signal: str = "residual_predictor",
    target_mass_mode: str = "deployment",
    allocator: str = "marginal_cvar",
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """执行一个完整 Residual-Tail 查询轮次并返回新增样本索引。

    正式配置为 residual_predictor + deployment target mass + marginal_cvar
    + risk_weighted_coverage。其余字符串选项只服务于受控消融实验。
    ``run_oracle_diagnostics`` 会在选点之后用隐藏标签评价信号质量；这些
    诊断量不会回流到 ``predicted_risk``、``quotas`` 或 ``selected``。
    """
    all_indices = np.arange(train_a.shape[0], dtype=np.int64)
    candidates = np.setdiff1d(all_indices, labeled, assume_unique=False)
    # 1) 用三折 probe 得到每个已标注样本的样本外相对残差。
    residuals, models, fold_id = cross_fitted_residuals(
        train_a,
        train_u,
        x,
        labeled,
        input_mean,
        input_std,
        probe_config,
        acquisition_config,
        seed,
        device,
    )
    candidate_predictions = None
    if risk_signal == "residual_predictor":
        # 2) 正式信号：从输入特征预测 OOF 残差的条件上分位数。
        risk_model = fit_risk_predictor(
            partition.train_features[labeled],
            residuals,
            acquisition_config.risk_quantile,
            seed,
        )
        predicted_risk = np.maximum(risk_model.predict(partition.train_features), 0.0)
    elif risk_signal == "ensemble_variance":
        # 消融信号：使用三个 probe 的预测方差，其他选择组件保持不变。
        candidate_predictions = np.stack(
            [
                predict(
                    model,
                    train_a[candidates],
                    x,
                    input_mean,
                    input_std,
                    probe_config.batch_size,
                    device,
                )
                for model in models
            ],
            axis=0,
        )
        variance = np.mean(np.var(candidate_predictions, axis=0), axis=1)
        positive = variance[variance > 0.0]
        scale = float(np.median(positive)) if positive.size else 1.0
        predicted_risk = np.zeros(train_a.shape[0], dtype=np.float64)
        predicted_risk[candidates] = variance / max(scale, 1.0e-12)
    else:
        raise ValueError(f"Unknown risk signal: {risk_signal}")
    # 3) 用每个候选簇的预测风险 80% 分位数形成区域风险 R_k(0)。
    region_risk = np.zeros(int(acquisition_config.clusters), dtype=np.float64)
    for cluster in range(int(acquisition_config.clusters)):
        local = candidates[partition.train_clusters[candidates] == cluster]
        if local.size:
            region_risk[cluster] = float(
                np.quantile(predicted_risk[local], acquisition_config.cluster_quantile)
            )
    labeled_counts = np.bincount(
        partition.train_clusters[labeled], minlength=int(acquisition_config.clusters)
    ).astype(np.int64)
    candidate_clusters = partition.train_clusters[candidates]
    if target_mass_mode == "deployment":
        # 正式方法：p_k 来自平衡验证输入，代表部署目标，而非候选池频率。
        effective_target_mass = partition.target_mass
    elif target_mass_mode == "pool":
        effective_target_mass = np.bincount(
            partition.train_clusters, minlength=int(acquisition_config.clusters)
        ).astype(np.float64)
        effective_target_mass /= effective_target_mass.sum()
    else:
        raise ValueError(f"Unknown target mass mode: {target_mass_mode}")
    if allocator == "marginal_cvar":
        # 4) 区域级决策：这一轮的 total_add 个标签分别给每个簇多少。
        quotas = allocate_tail_budget(
            candidate_clusters,
            region_risk,
            labeled_counts,
            effective_target_mass,
            total_add,
            acquisition_config,
        )
    elif allocator in {"static_risk_mass", "static_mass_only"}:
        # 配额对照仅令 R_k=1；真实 predicted_risk 和下方区域内覆盖不变。
        # 仍使用本轮静态分配器，不改成累计部署缺口分配器。
        allocation_risk = (
            np.ones_like(region_risk) if allocator == "static_mass_only" else region_risk
        )
        quotas = allocate_static_tail_budget(
            candidate_clusters,
            allocation_risk,
            effective_target_mass,
            total_add,
            acquisition_config,
        )
    else:
        raise ValueError(f"Unknown allocator: {allocator}")
    if within_selector == "risk_weighted_coverage":
        # 5) 样本级决策：在每个簇中同时考虑风险与非冗余覆盖。
        selected = clipped_risk_weighted_coverage(
            partition.train_features,
            predicted_risk,
            partition.train_clusters,
            labeled,
            candidates,
            quotas,
        )
    elif within_selector == "random":
        selected = random_within_clusters(
            partition.train_clusters,
            candidates,
            quotas,
            seed=int(seed) + 4243,
        )
    elif within_selector == "highest_risk":
        selected = highest_risk_within_clusters(
            predicted_risk,
            partition.train_clusters,
            candidates,
            quotas,
        )
    else:
        raise ValueError(f"Unknown within-cluster selector: {within_selector}")
    if selected.size < int(total_add):
        # 极少数配额因空簇/容量约束未填满时，以全局剩余最高风险安全补足。
        remaining = np.setdiff1d(candidates, selected, assume_unique=False)
        order = np.argsort(predicted_risk[remaining])[::-1]
        selected = np.concatenate([selected, remaining[order[: int(total_add) - selected.size]]])

    diagnostics = {
        "fold_ids": fold_id.astype(int).tolist(),
        "labeled_counts": labeled_counts.astype(int).tolist(),
        "target_mass": effective_target_mass.astype(float).tolist(),
        "region_risk": region_risk.astype(float).tolist(),
        "quotas": quotas.astype(int).tolist(),
        "within_selector": within_selector,
        "risk_signal": risk_signal,
        "target_mass_mode": target_mass_mode,
        "allocator": allocator,
        "residual_target_mode": acquisition_config.residual_target_mode,
        "residual_target_mean": float(residuals.mean()),
        "residual_target_q90": float(np.quantile(residuals, 0.90)),
        "selected_n": int(selected.size),
    }
    if acquisition_config.residual_target_mode == "cross_fitted":
        diagnostics["cross_fitted_residual_mean"] = float(residuals.mean())
        diagnostics["cross_fitted_residual_q90"] = float(
            np.quantile(residuals, 0.90)
        )
    else:
        diagnostics["in_sample_residual_mean"] = float(residuals.mean())
        diagnostics["in_sample_residual_q90"] = float(np.quantile(residuals, 0.90))
    if run_oracle_diagnostics:
        # 仅记录“如果事后知道候选标签，风险信号有多准”；不改变本轮选择。
        diagnostics.update(
            signal_diagnostics(
                models,
                candidates,
                predicted_risk,
                train_a,
                train_u,
                x,
                input_mean,
                input_std,
                probe_config.batch_size,
                device,
                candidate_clusters,
                region_risk,
                candidate_predictions=candidate_predictions,
            )
        )
    trace = {
        "labeled_indices": labeled.astype(np.int64),
        "residual_targets": residuals.astype(np.float32),
        "fold_ids": fold_id.astype(np.int16),
        "candidate_indices": candidates.astype(np.int64),
        "candidate_clusters": candidate_clusters.astype(np.int16),
        "predicted_candidate_risk": predicted_risk[candidates].astype(np.float32),
        "selected_indices": selected.astype(np.int64),
        "selected_predicted_risk": predicted_risk[selected].astype(np.float32),
    }
    if acquisition_config.residual_target_mode == "in_sample":
        trace["in_sample_residuals"] = residuals.astype(np.float32)
    else:
        trace["cross_fitted_residuals"] = residuals.astype(np.float32)
    del models, candidate_predictions
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.sort(selected.astype(np.int64)), diagnostics, trace


def residual_guided_diversity_batch(
    train_a: np.ndarray,
    train_u: np.ndarray,
    x: np.ndarray,
    labeled: np.ndarray,
    partition: RegionPartition,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    total_add: int,
    probe_config: TrainConfig,
    acquisition_config: AcquisitionConfig,
    seed: int,
    device: torch.device,
    run_oracle_diagnostics: bool = True,
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """Reduced-complexity residual acquisition with rank-based diversity.

    This post-CFRD candidate restores candidate-level residual generalization
    and residual-guided diversity, the two components supported by the frozen
    one-factor ablations.  Regional allocation remains the parameter-light
    deployment-mass-times-mean-risk rule.
    """
    all_indices = np.arange(train_a.shape[0], dtype=np.int64)
    labeled = np.sort(np.asarray(labeled, dtype=np.int64))
    candidates = np.setdiff1d(all_indices, labeled, assume_unique=False)
    residuals, models, fold_id = cross_fitted_residuals(
        train_a,
        train_u,
        x,
        labeled,
        input_mean,
        input_std,
        probe_config,
        acquisition_config,
        seed,
        device,
    )
    risk_model = fit_risk_predictor(
        partition.train_features[labeled],
        residuals,
        acquisition_config.risk_quantile,
        seed,
    )
    predicted_risk = np.maximum(
        np.asarray(risk_model.predict(partition.train_features), dtype=np.float64),
        0.0,
    )
    candidate_clusters = partition.train_clusters[candidates]
    clusters = int(acquisition_config.clusters)
    available = np.bincount(candidate_clusters, minlength=clusters).astype(np.int64)
    region_risk = np.zeros(clusters, dtype=np.float64)
    for cluster in range(clusters):
        local = candidates[candidate_clusters == cluster]
        if local.size:
            region_risk[cluster] = float(np.mean(predicted_risk[local]))
    allocation_weights = np.maximum(partition.target_mass, 0.0) * region_risk
    quotas = allocate_weighted_cluster_budget(allocation_weights, available, total_add)
    selected = rank_product_within_clusters(
        partition.train_features,
        predicted_risk,
        partition.train_clusters,
        labeled,
        candidates,
        quotas,
    )
    if selected.size != int(total_add):
        raise RuntimeError(
            f"RGD selected {selected.size} candidates but {int(total_add)} were requested"
        )

    labeled_counts = np.bincount(
        partition.train_clusters[labeled], minlength=clusters
    ).astype(np.int64)
    diagnostics = {
        "kind": "residual_guided_rank_diversity",
        "cross_fitted_residual_mean": float(residuals.mean()),
        "cross_fitted_residual_q90": float(np.quantile(residuals, 0.90)),
        "fold_ids": fold_id.astype(int).tolist(),
        "labeled_counts": labeled_counts.astype(int).tolist(),
        "target_mass": partition.target_mass.astype(float).tolist(),
        "region_risk": region_risk.astype(float).tolist(),
        "allocation_weights": allocation_weights.astype(float).tolist(),
        "quotas": quotas.astype(int).tolist(),
        "risk_estimator": "conditional_oof_relative_l2_quantile",
        "risk_quantile": float(acquisition_config.risk_quantile),
        "region_aggregator": "candidate_mean_predicted_risk",
        "allocator": "target_mass_times_risk_highest_averages",
        "within_selector": "risk_distance_empirical_rank_product",
        "selected_n": int(selected.size),
    }
    if run_oracle_diagnostics:
        diagnostics.update(
            signal_diagnostics(
                models,
                candidates,
                predicted_risk,
                train_a,
                train_u,
                x,
                input_mean,
                input_std,
                probe_config.batch_size,
                device,
                candidate_clusters,
                region_risk,
            )
        )
    trace = {
        "labeled_indices": labeled.astype(np.int64),
        "cross_fitted_residuals": residuals.astype(np.float32),
        "fold_ids": fold_id.astype(np.int16),
        "candidate_indices": candidates.astype(np.int64),
        "candidate_clusters": candidate_clusters.astype(np.int16),
        "predicted_candidate_risk": predicted_risk[candidates].astype(np.float32),
        "selected_indices": selected.astype(np.int64),
        "selected_predicted_risk": predicted_risk[selected].astype(np.float32),
    }
    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.sort(selected.astype(np.int64)), diagnostics, trace
