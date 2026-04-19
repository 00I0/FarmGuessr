"""PyTorch spatial U-Net baseline for the FarmGuessr benchmark.

This model treats each 500 m grid cell as a pixel. It consumes the benchmark's
fold-local ``SpatialTopology`` row/column placement and trains a patch-based
U-Net over feature rasters, while preserving the no-raw-coordinate feature
contract.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from farmguessr_ml.model_interface import FoldContext, PredictionBundle, TargetBundle


LOGGER = logging.getLogger(__name__)
NEGATIVE_LABEL = "no_herd"
DEFAULT_POSITIVE_HERD_TYPE = "small commercial beef"
FORBIDDEN_FEATURE_COLUMNS = {
    "herd_type_label",
    "herd_size",
    "herd_long",
    "herd_lat",
    "nuts3_id",
    "x_3035",
    "y_3035",
}


def _group_norm_groups(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


def create_model(config: dict[str, Any]):
    """Factory used by the FarmGuessr benchmark runner."""

    return TorchSpatialUNet(config)


def select_torch_device() -> torch.device:
    return torch.device("cpu")


def _mps_is_available() -> bool:
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def _device_is_usable(device: torch.device) -> bool:
    try:
        torch.empty(1, device=device)
    except Exception as exc:
        LOGGER.warning("Torch device %s reported available but is not usable: %s", device, exc)
        return False
    return True


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction), bias=False),
            nn.GELU(),
            nn.Linear(max(1, channels // reduction), channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ConvBlock(nn.Module):
    """Residual U-Net block with SE layer."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(1, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(1, out_channels),
            nn.GELU(),
            SEBlock(out_channels)
        )
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.GroupNorm(1, out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.shortcut(x)


class DownBlock(nn.Module):
    """U-Net downsampling block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(2), ConvBlock(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """U-Net upsampling block with skip concatenation."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        )
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff_y = skip.shape[-2] - x.shape[-2]
        diff_x = skip.shape[-1] - x.shape[-1]
        if diff_y != 0 or diff_x != 0:
            x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class SpatialUNet(nn.Module):
    """Patch U-Net with one shared spatial encoder and three output maps."""

    def __init__(
        self,
        *,
        input_channels: int,
        num_herd_types: int,
        base_channels: int = 32,
        depth: int = 3,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if input_channels <= 0:
            raise ValueError(f"input_channels must be positive, got {input_channels}")
        if num_herd_types <= 0:
            raise ValueError(f"num_herd_types must be positive, got {num_herd_types}")
        if base_channels <= 0:
            raise ValueError(f"base_channels must be positive, got {base_channels}")
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}")

        channels = [base_channels * (2**level) for level in range(depth + 1)]
        self.input_block = ConvBlock(input_channels, channels[0])
        self.down_blocks = nn.ModuleList(
            DownBlock(channels[level], channels[level + 1]) for level in range(depth)
        )
        self.up_blocks = nn.ModuleList(
            UpBlock(channels[level + 1], channels[level], channels[level])
            for level in range(depth - 1, -1, -1)
        )
        self.dropout = nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity()
        self.presence_head = nn.Conv2d(channels[0], 1, kernel_size=1)
        self.herd_type_head = nn.Conv2d(channels[0], num_herd_types, kernel_size=1)
        self.herd_size_head = nn.Conv2d(channels[0], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        skips: list[torch.Tensor] = []
        x = self.input_block(x)
        skips.append(x)
        for down in self.down_blocks:
            x = down(x)
            skips.append(x)

        x = skips.pop()
        for up in self.up_blocks:
            skip = skips.pop()
            x = up(x, skip)

        x = self.dropout(x)
        return {
            "presence_logits": self.presence_head(x).squeeze(1),
            "herd_type_logits": self.herd_type_head(x),
            "herd_size_pred": self.herd_size_head(x).squeeze(1),
        }


class HomoscedasticUncertaintyLoss(nn.Module):
    """Learn task loss scales for location, type, and size losses."""

    def __init__(self, initial_log_sigma: float = 0.0) -> None:
        super().__init__()
        self.log_sigmas = nn.Parameter(torch.full((3,), float(initial_log_sigma)))

    def forward(
        self,
        *,
        location_loss: torch.Tensor,
        herd_type_loss: torch.Tensor,
        herd_size_loss: torch.Tensor,
        active_tasks: tuple[bool, bool, bool] = (True, True, True),
    ) -> torch.Tensor:
        losses = torch.stack((location_loss, herd_type_loss, herd_size_loss))
        weighted_terms = 0.5 * torch.exp(-2.0 * self.log_sigmas) * losses + self.log_sigmas
        active_mask = torch.tensor(active_tasks, dtype=torch.bool, device=weighted_terms.device)
        return weighted_terms[active_mask].sum()

    def detached_sigmas(self) -> dict[str, float]:
        sigmas = torch.exp(self.log_sigmas.detach()).cpu().tolist()
        return {
            "location": float(sigmas[0]),
            "herd_type": float(sigmas[1]),
            "herd_size": float(sigmas[2]),
        }


@dataclass(frozen=True)
class PatchGroups:
    """Cell indices grouped by non-overlapping or strided patch origin."""

    origins: tuple[tuple[int, int], ...]
    groups: dict[tuple[int, int], np.ndarray]


class SpatialPatchDataset(Dataset):
    """Build raster patches from row-wise features and topology positions."""

    def __init__(
        self,
        *,
        features: np.ndarray,
        grid_rows: np.ndarray,
        grid_cols: np.ndarray,
        presence: np.ndarray,
        herd_type: np.ndarray,
        herd_size: np.ndarray,
        patch_size: int,
        stride: int,
        n_rows: int,
        n_cols: int,
    ) -> None:
        self.features = features
        self.grid_rows = grid_rows.astype(np.int32, copy=False)
        self.grid_cols = grid_cols.astype(np.int32, copy=False)
        self.presence = presence.astype(np.float32, copy=False)
        self.herd_type = herd_type.astype(np.int64, copy=False)
        self.herd_size = herd_size.astype(np.float32, copy=False)
        self.patch_size = int(patch_size)
        self.n_features = int(features.shape[1])
        patch_groups = make_patch_groups(
            self.grid_rows,
            self.grid_cols,
            patch_size=patch_size,
            stride=stride,
            n_rows=n_rows,
            n_cols=n_cols,
        )
        self.origins = patch_groups.origins
        self.groups = patch_groups.groups
        self.augment = False

    def train_mode(self, augment: bool = True) -> "SpatialPatchDataset":
        self.augment = augment
        return self

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, item: int):
        row0, col0 = self.origins[item]
        indices = self.groups[(row0, col0)]
        feature_patch, observed = make_feature_patch(
            features=self.features,
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            indices=indices,
            row0=row0,
            col0=col0,
            patch_size=self.patch_size,
        )
        local_rows = self.grid_rows[indices] - row0
        local_cols = self.grid_cols[indices] - col0
        presence_patch = np.zeros((self.patch_size, self.patch_size), dtype=np.float32)
        herd_type_patch = np.zeros((self.patch_size, self.patch_size), dtype=np.int64)
        herd_size_patch = np.zeros((self.patch_size, self.patch_size), dtype=np.float32)
        presence_patch[local_rows, local_cols] = self.presence[indices]
        herd_type_patch[local_rows, local_cols] = self.herd_type[indices]
        herd_size_patch[local_rows, local_cols] = self.herd_size[indices]
        model_input = np.concatenate([feature_patch, observed[None].astype(np.float32)], axis=0)

        return (
            torch.from_numpy(model_input),
            torch.from_numpy(observed),
            torch.from_numpy(presence_patch),
            torch.from_numpy(herd_type_patch),
            torch.from_numpy(herd_size_patch),
        )


def make_patch_groups(
    grid_rows: np.ndarray,
    grid_cols: np.ndarray,
    *,
    patch_size: int,
    stride: int,
    n_rows: int,
    n_cols: int,
) -> PatchGroups:
    if patch_size <= 0 or stride <= 0:
        raise ValueError("patch_size and stride must be positive")
    max_row0 = max(int(n_rows) - int(patch_size), 0)
    max_col0 = max(int(n_cols) - int(patch_size), 0)
    origin_rows = np.minimum((grid_rows // stride) * stride, max_row0).astype(np.int32)
    origin_cols = np.minimum((grid_cols // stride) * stride, max_col0).astype(np.int32)

    groups: dict[tuple[int, int], list[int]] = {}
    for idx, key in enumerate(zip(origin_rows.tolist(), origin_cols.tolist(), strict=False)):
        groups.setdefault((int(key[0]), int(key[1])), []).append(idx)
    array_groups = {key: np.asarray(indices, dtype=np.int64) for key, indices in groups.items()}
    return PatchGroups(origins=tuple(sorted(array_groups)), groups=array_groups)


def make_feature_patch(
    *,
    features: np.ndarray,
    grid_rows: np.ndarray,
    grid_cols: np.ndarray,
    indices: np.ndarray,
    row0: int,
    col0: int,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    patch = np.zeros((features.shape[1], patch_size, patch_size), dtype=np.float32)
    observed = np.zeros((patch_size, patch_size), dtype=bool)
    local_rows = grid_rows[indices] - int(row0)
    local_cols = grid_cols[indices] - int(col0)
    patch[:, local_rows, local_cols] = features[indices].T.astype(np.float32, copy=False)
    observed[local_rows, local_cols] = True
    return patch, observed


@dataclass
class SpatialLossOutput:
    total_loss: torch.Tensor
    presence_loss: torch.Tensor
    herd_type_loss: torch.Tensor
    herd_size_loss: torch.Tensor
    num_positive: int


def compute_spatial_multitask_loss(
    outputs: dict[str, torch.Tensor],
    *,
    observed_mask: torch.Tensor,
    presence_target: torch.Tensor,
    herd_type_target: torch.Tensor,
    herd_size_target: torch.Tensor,
    uncertainty_loss: HomoscedasticUncertaintyLoss,
    presence_criterion: nn.Module,
) -> SpatialLossOutput:
    observed_mask = observed_mask.bool()
    presence_target = presence_target.float()
    herd_size_target = herd_size_target.float()
    herd_type_target = herd_type_target.long()

    presence_raw = presence_criterion(outputs["presence_logits"], presence_target)
    num_observed = int(observed_mask.sum().item())
    
    if num_observed > 0:
        obs_b, obs_r, obs_c = observed_mask.nonzero(as_tuple=True)
        presence_loss = presence_raw[obs_b, obs_r, obs_c].mean()
    else:
        presence_loss = outputs["presence_logits"].sum() * 0.0

    positive_mask = observed_mask & presence_target.eq(1.0)
    num_positive = int(positive_mask.sum().item())
    if num_positive > 0:
        pos_b, pos_r, pos_c = positive_mask.nonzero(as_tuple=True)
        type_logits = outputs["herd_type_logits"].permute(0, 2, 3, 1)[pos_b, pos_r, pos_c]
        herd_type_loss = F.cross_entropy(type_logits, herd_type_target[pos_b, pos_r, pos_c])
        herd_size_loss = F.smooth_l1_loss(outputs["herd_size_pred"][pos_b, pos_r, pos_c], herd_size_target[pos_b, pos_r, pos_c])
    else:
        herd_type_loss = outputs["herd_type_logits"].sum() * 0.0
        herd_size_loss = outputs["herd_size_pred"].sum() * 0.0

    total_loss = presence_loss + (0.5 * herd_type_loss) + (0.5 * herd_size_loss)
    
    return SpatialLossOutput(
        total_loss=total_loss,
        presence_loss=presence_loss,
        herd_type_loss=herd_type_loss,
        herd_size_loss=herd_size_loss,
        num_positive=num_positive,
    )


@dataclass
class TorchSpatialUNet:
    """Fold-local patch U-Net using FarmGuessr topology metadata."""

    config: dict[str, Any]
    random_seed: int = field(init=False)
    patch_size: int = field(init=False)
    patch_stride: int = field(init=False)
    base_channels: int = field(init=False)
    depth: int = field(init=False)
    dropout: float = field(init=False)
    epochs: int = field(init=False)
    batch_size: int = field(init=False)
    optimizer_name: str = field(init=False)
    scheduler_name: str = field(init=False)
    learning_rate: float = field(init=False)
    weight_decay: float = field(init=False)
    onecycle_div_factor: float = field(init=False)
    onecycle_final_div_factor: float = field(init=False)
    onecycle_pct_start: float = field(init=False)
    onecycle_cycle_momentum: bool = field(init=False)
    cosine_eta_min: float = field(init=False)
    gradient_clip_norm: float = field(init=False)
    presence_pos_weight_cap: float = field(init=False)
    num_workers: int = field(init=False)
    log_training_info: bool = field(init=False)
    use_train_context_at_predict: bool = field(init=False)
    device_: torch.device = field(default_factory=select_torch_device, init=False)
    network_: SpatialUNet | None = field(default=None, init=False)
    uncertainty_loss_: HomoscedasticUncertaintyLoss | None = field(default=None, init=False)
    presence_criterion_: nn.Module | None = field(default=None, init=False)
    feature_columns_: tuple[str, ...] = field(default_factory=tuple, init=False)
    feature_mean_: np.ndarray | None = field(default=None, init=False)
    feature_scale_: np.ndarray | None = field(default=None, init=False)
    type_classes_: list[str] = field(default_factory=list, init=False)
    fallback_herd_type_: str = field(default=DEFAULT_POSITIVE_HERD_TYPE, init=False)
    fallback_herd_size_: float = field(default=1.0, init=False)
    train_features_: np.ndarray | None = field(default=None, init=False)
    train_grid_rows_: np.ndarray | None = field(default=None, init=False)
    train_grid_cols_: np.ndarray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.config = dict(self.config or {})
        self.random_seed = int(self.config.get("random_seed", 42))
        self.patch_size = int(self.config.get("patch_size", 128))
        self.patch_stride = int(self.config.get("patch_stride", self.patch_size))
        if self.patch_size <= 0 or self.patch_stride <= 0:
            raise ValueError("patch_size and patch_stride must be positive")
        self.base_channels = int(self.config.get("base_channels", 64))
        self.depth = int(self.config.get("depth", 4))
        if self.patch_size < 2**self.depth:
            raise ValueError("patch_size must be at least 2 ** depth")
        self.dropout = float(self.config.get("dropout", 0.20))
        self.epochs = int(self.config.get("epochs", 10))
        self.batch_size = int(self.config.get("batch_size", 8))
        self.optimizer_name = str(self.config.get("optimizer", "adamw")).lower()
        self.scheduler_name = str(self.config.get("scheduler", "cosine")).lower()
        self.learning_rate = float(self.config.get("learning_rate", 5e-4))
        self.weight_decay = float(self.config.get("weight_decay", 5e-3))
        self.onecycle_div_factor = float(self.config.get("onecycle_div_factor", 10.0))
        self.onecycle_final_div_factor = float(self.config.get("onecycle_final_div_factor", 100.0))
        self.onecycle_pct_start = float(self.config.get("onecycle_pct_start", 0.25))
        self.onecycle_cycle_momentum = bool(self.config.get("onecycle_cycle_momentum", False))
        self.cosine_eta_min = float(self.config.get("cosine_eta_min", self.learning_rate * 0.01))
        self.gradient_clip_norm = float(self.config.get("gradient_clip_norm", 5.0))
        self.presence_pos_weight_cap = float(self.config.get("presence_pos_weight_cap", 3.0))
        self.num_workers = int(self.config.get("num_workers", 0))
        self.log_training_info = bool(self.config.get("log_training_info", True))
        self.use_train_context_at_predict = bool(self.config.get("use_train_context_at_predict", True))
        self.fallback_herd_type_ = str(self.config.get("default_herd_type", DEFAULT_POSITIVE_HERD_TYPE))
        self.fallback_herd_size_ = float(self.config.get("default_herd_size", 1.0))

    def fit(self, features: pd.DataFrame, targets: TargetBundle, context: FoldContext) -> "TorchSpatialUNet":
        """Fit a U-Net from scratch for one benchmark fold."""

        if context.topology is None:
            raise ValueError("TorchSpatialUNet requires context.topology; run benchmark without --no-topology")

        self._set_random_seed(context.fold_id)
        self.feature_columns_ = tuple(features.columns)
        X = self._features_to_numpy(features, expected_columns=None)
        X = self._fit_transform_features(X)
        positions = context.topology.subset_positions(features.index)
        grid_rows = positions["grid_row"].to_numpy(dtype=np.int32)
        grid_cols = positions["grid_col"].to_numpy(dtype=np.int32)

        y_present = self._target_series(targets.location, features.index, "location").astype(int)
        y_type = self._target_series(targets.herd_type, features.index, "herd_type").astype("string")
        y_size = pd.to_numeric(
            self._target_series(targets.herd_size, features.index, "herd_size"),
            errors="coerce",
        ).fillna(0.0).clip(lower=0.0)

        positive_mask = y_present.eq(1).to_numpy()
        positive_count = int(positive_mask.sum())
        non_negative_type_mask = y_type.fillna(NEGATIVE_LABEL).ne(NEGATIVE_LABEL).to_numpy(dtype=bool)
        positive_types = y_type.iloc[np.flatnonzero(positive_mask & non_negative_type_mask)]
        self.type_classes_ = sorted(positive_types.dropna().astype(str).unique().tolist())
        if not self.type_classes_:
            self.type_classes_ = [self.fallback_herd_type_]
        self.fallback_herd_type_ = self._majority_label(positive_types, self.fallback_herd_type_)

        positive_sizes = y_size.iloc[np.flatnonzero(positive_mask)]
        if not positive_sizes.empty:
            self.fallback_herd_size_ = float(np.nanmedian(positive_sizes.to_numpy(dtype=float)))
            if not np.isfinite(self.fallback_herd_size_):
                self.fallback_herd_size_ = 1.0

        y_type_codes = self._encode_herd_types(y_type)
        y_size_log = np.log1p(y_size.to_numpy(dtype=np.float32))

        negative_count = len(y_present) - positive_count
        pos_weight_val = min(
            self.presence_pos_weight_cap,
            float(negative_count) / max(1.0, float(positive_count)),
        )
        self.presence_criterion_ = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_val], device=self.device_),
            reduction="none",
        )

        self.network_ = SpatialUNet(
            input_channels=X.shape[1] + 1,
            num_herd_types=len(self.type_classes_),
            base_channels=self.base_channels,
            depth=self.depth,
            dropout=self.dropout,
        ).to(self.device_)

        dataset = SpatialPatchDataset(
            features=X,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            presence=y_present.to_numpy(dtype=np.float32),
            herd_type=y_type_codes,
            herd_size=y_size_log.astype(np.float32),
            patch_size=self.patch_size,
            stride=self.patch_stride,
            n_rows=context.topology.n_rows,
            n_cols=context.topology.n_cols,
        ).train_mode(True)
        loader = DataLoader(
            dataset,
            batch_size=max(1, self.batch_size),
            shuffle=True,
            generator=torch.Generator().manual_seed(self.random_seed + context.fold_id * 1009),
            num_workers=max(0, self.num_workers),
            pin_memory=self.device_.type == "cuda",
        )

        if self.log_training_info:
            LOGGER.info(
                (
                    "Fold %s Torch Spatial U-Net fit: rows=%s positives=%s features=%s "
                    "patches=%s patch_size=%s stride=%s type_classes=%s device=%s "
                    "epochs=%s batch_size=%s lr=%.2g pos_weight=%.2f"
                ),
                context.fold_id,
                len(X),
                positive_count,
                X.shape[1],
                len(dataset),
                self.patch_size,
                self.patch_stride,
                len(self.type_classes_),
                self.device_,
                self.epochs,
                self.batch_size,
                self.learning_rate,
                pos_weight_val,
            )

        optimizer = self._make_optimizer()
        scheduler = self._make_scheduler(optimizer, total_steps=max(1, len(loader) * max(1, self.epochs)))
        self.network_.train()
        for _ in range(max(1, self.epochs)):
            for batch_features, observed, batch_present, batch_type, batch_size_log in loader:
                batch_features = batch_features.to(self.device_, non_blocking=True)
                observed = observed.to(self.device_, non_blocking=True)
                batch_present = batch_present.to(self.device_, non_blocking=True)
                batch_type = batch_type.to(self.device_, non_blocking=True)
                batch_size_log = batch_size_log.to(self.device_, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                outputs = self.network_(batch_features)
                losses = compute_spatial_multitask_loss(
                    outputs,
                    observed_mask=observed,
                    presence_target=batch_present,
                    herd_type_target=batch_type,
                    herd_size_target=batch_size_log,
                    uncertainty_loss=None,
                    presence_criterion=self.presence_criterion_,
                )
                if not torch.isfinite(losses.total_loss):
                    LOGGER.warning(
                        "Skipping non-finite Torch Spatial U-Net loss in fold %s: %s",
                        context.fold_id,
                        float(losses.total_loss.detach().cpu()),
                    )
                    optimizer.zero_grad(set_to_none=True)
                    continue
                losses.total_loss.backward()
                if self.gradient_clip_norm > 0:
                    grad_norm = nn.utils.clip_grad_norm_(
                        self.network_.parameters(),
                        self.gradient_clip_norm,
                    )
                    if not bool(torch.isfinite(grad_norm).item()):
                        LOGGER.warning(
                            "Skipping Torch Spatial U-Net optimizer step with non-finite gradient norm in fold %s",
                            context.fold_id,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        continue
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        if self.use_train_context_at_predict:
            self.train_features_ = X
            self.train_grid_rows_ = grid_rows
            self.train_grid_cols_ = grid_cols
        return self

    def predict(self, features: pd.DataFrame, context: FoldContext) -> PredictionBundle:
        """Predict all required outputs for every validation row."""

        if context.topology is None:
            raise ValueError("TorchSpatialUNet requires context.topology; run benchmark without --no-topology")
        if self.network_ is None:
            raise RuntimeError("Model must be fitted before predict()")

        X_validation = self._features_to_numpy(features, expected_columns=self.feature_columns_)
        X_validation = self._transform_features(X_validation)
        positions = context.topology.subset_positions(features.index)
        validation_rows = positions["grid_row"].to_numpy(dtype=np.int32)
        validation_cols = positions["grid_col"].to_numpy(dtype=np.int32)

        if self.use_train_context_at_predict and self.train_features_ is not None:
            all_features = np.vstack([self.train_features_, X_validation])
            all_rows = np.concatenate([self.train_grid_rows_, validation_rows]).astype(np.int32, copy=False)
            all_cols = np.concatenate([self.train_grid_cols_, validation_cols]).astype(np.int32, copy=False)
        else:
            all_features = X_validation
            all_rows = validation_rows
            all_cols = validation_cols

        all_groups = make_patch_groups(
            all_rows,
            all_cols,
            patch_size=self.patch_size,
            stride=self.patch_stride,
            n_rows=context.topology.n_rows,
            n_cols=context.topology.n_cols,
        ).groups
        validation_groups = make_patch_groups(
            validation_rows,
            validation_cols,
            patch_size=self.patch_size,
            stride=self.patch_stride,
            n_rows=context.topology.n_rows,
            n_cols=context.topology.n_cols,
        )

        location_score = np.zeros(len(features), dtype=np.float32)
        herd_size = np.zeros(len(features), dtype=np.float32)
        type_proba = np.zeros((len(features), len(self.type_classes_)), dtype=np.float32)

        self.network_.eval()
        with torch.inference_mode():
            for origin in validation_groups.origins:
                row0, col0 = origin
                patch_features, observed = make_feature_patch(
                    features=all_features,
                    grid_rows=all_rows,
                    grid_cols=all_cols,
                    indices=all_groups[origin],
                    row0=row0,
                    col0=col0,
                    patch_size=self.patch_size,
                )
                model_input = np.concatenate([patch_features, observed[None].astype(np.float32)], axis=0)
                batch = torch.from_numpy(model_input[None]).to(self.device_)
                outputs = self.network_(batch)

                val_indices = validation_groups.groups[origin]
                local_rows = validation_rows[val_indices] - row0
                local_cols = validation_cols[val_indices] - col0
                presence_logits = torch.nan_to_num(
                    outputs["presence_logits"][0, local_rows, local_cols],
                    nan=0.0,
                    posinf=20.0,
                    neginf=-20.0,
                ).clamp(-20.0, 20.0)
                size_log = outputs["herd_size_pred"][0, local_rows, local_cols].detach().cpu().numpy()
                logits = torch.nan_to_num(
                    outputs["herd_type_logits"][0, :, local_rows, local_cols].T,
                    nan=0.0,
                    posinf=20.0,
                    neginf=-20.0,
                ).clamp(-20.0, 20.0)
                proba = torch.softmax(logits, dim=1).detach().cpu().numpy()

                fallback_log_size = np.log1p(max(self.fallback_herd_size_, 0.0))
                size_log = np.nan_to_num(size_log, nan=fallback_log_size, posinf=fallback_log_size, neginf=0.0)
                size_log = np.clip(size_log, 0.0, 20.0)
                location_score[val_indices] = torch.sigmoid(presence_logits).detach().cpu().numpy().astype(np.float32)
                herd_size[val_indices] = np.clip(np.expm1(size_log), 0.0, None).astype(np.float32)
                type_proba[val_indices, :] = self._sanitize_probability_array(proba)

        herd_type_proba = pd.DataFrame(type_proba, index=features.index, columns=self.type_classes_)
        herd_type_label = self._labels_from_type_proba(herd_type_proba, len(features))

        return PredictionBundle(
            location_score=pd.Series(location_score, index=features.index, dtype=float),
            herd_type_label=pd.Series(herd_type_label, index=features.index, dtype="string"),
            herd_type_proba=herd_type_proba,
            herd_size=pd.Series(herd_size, index=features.index, dtype=float),
            metadata={
                "model": "torch_spatial_unet_v1",
                "architecture": "patch_unet",
                "uses_spatial_topology": True,
                "patch_size": self.patch_size,
                "patch_stride": self.patch_stride,
                "base_channels": self.base_channels,
                "depth": self.depth,
                "loss_weighting": "homoscedastic_uncertainty",
                "loss_sigmas": self.uncertainty_loss_.detached_sigmas() if self.uncertainty_loss_ is not None else {},
                "fold_id": context.fold_id,
                "type_classes": list(self.type_classes_),
                "device": str(self.device_),
                "epochs": self.epochs,
                "batch_size": self.batch_size,
            },
        )

    def _fit_transform_features(self, X: np.ndarray) -> np.ndarray:
        self.feature_mean_ = X.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = X.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale < 1e-6] = 1.0
        self.feature_scale_ = scale
        return self._transform_features(X)

    def _transform_features(self, X: np.ndarray) -> np.ndarray:
        if self.feature_mean_ is None or self.feature_scale_ is None:
            raise RuntimeError("Feature normalization statistics are not fitted")
        return ((X - self.feature_mean_) / self.feature_scale_).astype(np.float32, copy=False)

    def _sanitize_probability_array(self, proba: np.ndarray) -> np.ndarray:
        proba = np.nan_to_num(proba, nan=0.0, posinf=0.0, neginf=0.0)
        proba = np.clip(proba, 0.0, None)
        row_sums = proba.sum(axis=1, keepdims=True)
        bad_rows = (~np.isfinite(row_sums)) | (row_sums <= 0.0)
        if bad_rows.any():
            proba[bad_rows.reshape(-1), :] = 1.0 / max(1, len(self.type_classes_))
            row_sums = proba.sum(axis=1, keepdims=True)
        return (proba / row_sums).astype(np.float32, copy=False)

    def _make_optimizer(self) -> torch.optim.Optimizer:
        if self.network_ is None:
            raise RuntimeError("Network is not initialized")
        params = list(self.network_.parameters())
        if self.optimizer_name == "adamw":
            return torch.optim.AdamW(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        if self.optimizer_name == "adam":
            return torch.optim.Adam(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        if self.optimizer_name == "radam":
            return torch.optim.RAdam(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        raise ValueError(f"Unsupported optimizer {self.optimizer_name!r}")

    def _make_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_steps: int,
    ) -> torch.optim.lr_scheduler.LRScheduler | None:
        if self.scheduler_name in {"", "none", "constant"}:
            return None
        if self.scheduler_name == "onecycle":
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=self.learning_rate,
                total_steps=total_steps,
                pct_start=self.onecycle_pct_start,
                anneal_strategy="cos",
                cycle_momentum=self.onecycle_cycle_momentum,
                div_factor=self.onecycle_div_factor,
                final_div_factor=self.onecycle_final_div_factor,
            )
        if self.scheduler_name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=total_steps,
                eta_min=self.cosine_eta_min,
            )
        raise ValueError(f"Unsupported scheduler {self.scheduler_name!r}")

    def _encode_herd_types(self, y_type: pd.Series) -> np.ndarray:
        label_to_code = {label: code for code, label in enumerate(self.type_classes_)}
        codes = y_type.astype("string").astype(object).map(label_to_code).fillna(0)
        return codes.to_numpy(dtype=np.int64)

    def _features_to_numpy(
        self,
        features: pd.DataFrame,
        *,
        expected_columns: tuple[str, ...] | None,
    ) -> np.ndarray:
        self._validate_feature_frame(features, expected_columns=expected_columns)
        X = features.to_numpy(dtype=np.float32, copy=True)
        if not np.isfinite(X).all():
            raise ValueError("Features contain non-finite values")
        return X

    def _validate_feature_frame(
        self,
        features: pd.DataFrame,
        *,
        expected_columns: tuple[str, ...] | None,
    ) -> None:
        if not isinstance(features, pd.DataFrame):
            raise TypeError(f"features must be a pandas DataFrame, got {type(features)!r}")

        leaked = sorted(FORBIDDEN_FEATURE_COLUMNS.intersection(features.columns))
        if leaked:
            raise ValueError(f"Leakage-sensitive columns were passed as features: {leaked}")

        if expected_columns is not None and tuple(features.columns) != expected_columns:
            raise ValueError("Prediction feature columns do not match columns seen during fit")

        non_numeric = [
            column
            for column in features.columns
            if not pd.api.types.is_numeric_dtype(features[column])
        ]
        if non_numeric:
            raise TypeError(f"All features must be numeric; non-numeric columns: {non_numeric[:20]}")

        missing_counts = features.isna().sum()
        missing_counts = missing_counts[missing_counts.gt(0)]
        if not missing_counts.empty:
            raise ValueError(f"Features contain missing values: {missing_counts.head(20).to_dict()}")

    @staticmethod
    def _target_series(values: Any, index: pd.Index, name: str) -> pd.Series:
        if isinstance(values, pd.Series):
            if values.index.equals(index):
                return values.copy()
            if pd.Index(index).isin(values.index).all():
                return values.reindex(index)
            if len(values) == len(index):
                return pd.Series(values.to_numpy(), index=index, name=name)
            raise ValueError(f"Target {name!r} cannot be aligned to feature rows")
        return pd.Series(values, index=index, name=name)

    def _set_random_seed(self, fold_id: int) -> None:
        seed = self.random_seed + fold_id * 1009
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _labels_from_type_proba(self, proba: pd.DataFrame, n_rows: int) -> np.ndarray:
        if proba.empty:
            return np.full(n_rows, self.fallback_herd_type_, dtype=object)
        labels = proba.columns.to_numpy(dtype=object)
        return labels[np.asarray(proba.to_numpy().argmax(axis=1), dtype=int)]

    @staticmethod
    def _majority_label(labels: pd.Series, default: str) -> str:
        labels = labels.dropna().astype(str)
        labels = labels[labels.ne(NEGATIVE_LABEL)]
        if labels.empty:
            return default
        return str(labels.value_counts().idxmax())
