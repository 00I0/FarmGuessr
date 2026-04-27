"""Dense farm-site localization model (v4) using a pretrained CNN backbone.

v4 stays grid-based end to end:
- heatmap peaks propose candidate locations
- offsets refine those locations locally
- dense density mass decides how many candidates survive locally and globally

The implementation deliberately avoids using raw/original farm coordinates after
rasterization. Validation uses the exact same masked candidate set for decoding,
matching, metrics, model selection, and plot artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

import scipy.ndimage
from scipy.special import expit
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from farmguessr_ml.benchmark import (
    DEFAULT_TRAINING_TABLE,
    FORBIDDEN_FEATURE_COLUMNS as BENCHMARK_FORBIDDEN_FEATURE_COLUMNS,
    NEGATIVE_LABEL,
    BenchmarkConfig,
    average_precision,
    build_spatial_topology,
    collect_git_metadata,
    default_fold_assignment_path,
    exp_score,
    get_or_create_fold_assignments,
    load_training_table,
    make_fold_masks,
    nearest_prediction_distances,
    recall_at_n,
    summarize_folds,
    summarize_metric_table,
    weighted_score,
)
from farmguessr_ml.model_interface import SpatialTopology
from farmguessr_representation.torch_cnn_autoencoder_v5 import (
    DEFAULT_OUTPUT_PATH as DEFAULT_AUTOENCODER_CHECKPOINT,
    FORBIDDEN_FEATURE_COLUMNS as AUTOENCODER_FORBIDDEN_FEATURE_COLUMNS,
    FarmGridEncoder,
    load_trusted_checkpoint,
    seed_worker,
    select_torch_device,
)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    MATPLOTLIB_AVAILABLE = True
    MATPLOTLIB_IMPORT_ERROR: str | None = None
except Exception as exc:  # pragma: no cover
    plt = None
    MATPLOTLIB_AVAILABLE = False
    MATPLOTLIB_IMPORT_ERROR = str(exc)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cnn_autoencode_backbone_spatial_v4"
FORBIDDEN_FEATURE_COLUMNS = (
    set(AUTOENCODER_FORBIDDEN_FEATURE_COLUMNS)
    | set(BENCHMARK_FORBIDDEN_FEATURE_COLUMNS)
    | {"geometry", "fold_id", "patch_id"}
)


@dataclass
class LocationBackboneConfig:
    """Configuration for dense supervised v4 location training."""

    training_table: Path = DEFAULT_TRAINING_TABLE
    output_dir: Path = DEFAULT_OUTPUT_DIR
    experiment_name: str = "dev"
    group_column: str = "nuts3_id"
    n_folds: int = 5
    patches_per_fold: int = 4
    fold_seed: int = 42
    fold_assignment_path: Path | None = None
    boundary_buffer_m: float = 0.0
    grid_resolution_m: float = 200.0
    top_n: tuple[int, ...] = (100, 500, 1000, 5000)
    location_score_weights: dict[str, float] = field(
        default_factory=lambda: {"ap": 0.55, "recall_at_p": 0.25, "nearest_distance": 0.20}
    )
    tau_loc_m: float = 5_000.0

    pretrained_checkpoint: Path | None = DEFAULT_AUTOENCODER_CHECKPOINT
    use_checkpoint_normalization: bool = True
    patch_size: int = 160
    # Training stride is smaller than inference stride to diversify where
    # positives land relative to the center-weighted supervised objective.
    train_patch_stride: int = 40
    inference_patch_stride: int = 80
    base_channels: int = 32
    latent_channels: int = 64
    depth: int = 4
    encoder_channel_multiplier: float = 1.0
    decoder_stage_channels: tuple[int, int, int, int] = (64, 48, 32, 24)
    dropout: float = 0.10

    freeze_backbone_epochs: int = 5
    learning_rate: float = 5e-4
    encoder_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    scheduler_tail: str = "cosine"
    joint_constant_epochs: int = 6
    batch_size: int = 6
    inference_batch_size: int = 6
    epochs: int = 100
    early_stopping_patience: int = 12
    gradient_clip_norm: float = 5.0

    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    use_aux_head: bool = True
    aux_loss_weight: float = 0.05
    pos_weight: float | None = None
    center_weight_sigma_fraction: float = 0.25
    heatmap_loss_weight: float = 1.0
    offset_loss_weight: float = 0.25
    density_loss_weight: float = 0.50
    patch_mass_loss_weight: float = 0.02
    tile_mass_loss_weight: float = 0.03
    consistency_loss_weight: float = 0.05
    aux_heatmap_weight: float = 0.05

    size_weighting_enabled: bool = True
    site_size_aggregation: str = "sum"
    small_size_threshold: float = 50.0
    medium_size_threshold: float = 200.0
    large_size_threshold: float = 1000.0
    small_loss_weight: float = 0.20
    medium_loss_weight: float = 1.00
    large_loss_weight: float = 2.00
    huge_loss_weight: float = 4.00
    small_heatmap_sigma_cells: float = 8.0
    medium_heatmap_sigma_cells: float = 6.0
    large_heatmap_sigma_cells: float = 5.0
    huge_heatmap_sigma_cells: float = 4.0
    small_offset_radius_cells: float = 8.0
    medium_offset_radius_cells: float = 6.0
    large_offset_radius_cells: float = 5.0
    huge_offset_radius_cells: float = 4.0
    density_target_truncate_sigmas: float = 3.0
    density_softplus_beta: float = 1.0
    density_logit_clamp_min: float = -12.0
    density_logit_clamp_max: float = 12.0
    max_patch_mass_for_loss: float | None = None
    patch_mass_warmup_epochs: int = 30
    coarse_tile_grid: tuple[int, int] = (4, 4)
    consistency_blur_sigma_cells: float = 1.0

    feature_dropout_probability: float = 0.05
    cell_dropout: float = 0.02
    block_mask_ratio_max: float = 0.05
    block_mask_warmup_epochs: int = 5
    gaussian_noise_std: float = 0.01

    patch_sampling: str = "site_aware"
    positive_patch_fraction: float = 0.50
    center_sampling_fraction: float = 0.50
    center_positive_fraction: float = 0.45
    context_positive_fraction: float = 0.30
    general_negative_fraction: float = 0.25

    # This is intentionally a low junk floor, not the final decision rule.
    candidate_floor_threshold: float = 0.03
    candidate_pool_smoothing_sigma_cells: float = 1.0
    candidate_peak_window_size: int = 5
    candidate_final_min_distance_cells: float = 3.0
    decoding_tile_size_cells: int = 40
    decoding_budget_rounding: str = "round"
    decode_local_density_window_cells: int = 7
    # Optional post-budget adjustment that can trim or greedily back-fill
    # candidates toward the total density mass while still respecting NMS.
    decode_global_reconcile_to_density_mass: bool = False
    decode_global_reconcile_slack: int = 0
    validation_match_radii_m: tuple[int, ...] = (200, 400, 1000, 2000, 5000)
    model_selection_tile_mae_scale: float = 5.0

    num_folds_to_run: int | None = 1
    selected_fold_ids: tuple[int, ...] | None = None
    rotating_holdout_enabled: bool = False
    num_workers: int = 0
    random_seed: int = 42
    use_amp: bool = True
    resume_from: Path | None = None
    save_epoch_checkpoints: bool = False
    save_validation_predictions: bool = True
    save_validation_artifacts: bool = True
    debug_count_targets: bool = False
    log_every: int = 1
    git_label: str | None = None
    require_clean_git: bool = False


@dataclass(frozen=True)
class FeatureNormalizer:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    fill_values: np.ndarray
    source: str


@dataclass(frozen=True)
class PatchGroups:
    origins: tuple[tuple[int, int], ...]
    groups: dict[tuple[int, int], np.ndarray]


@dataclass
class FoldTrainingResult:
    fold_id: int
    metrics: dict[str, float]
    history: list[dict[str, float]]
    best_epoch: int
    best_validation_score: float
    best_validation_ap: float
    fold_dir: Path


@dataclass(frozen=True)
class FoldPreparedData:
    fold_id: int
    masks: Any
    topology: SpatialTopology
    train: pd.DataFrame
    validation: pd.DataFrame
    normalizer: FeatureNormalizer
    train_features: np.ndarray
    validation_features: np.ndarray
    all_features: np.ndarray
    train_rows: np.ndarray
    train_cols: np.ndarray
    validation_rows: np.ndarray
    validation_cols: np.ndarray
    valid_mask: np.ndarray
    train_positive_sites: np.ndarray
    validation_positive_sites: np.ndarray
    train_groups: PatchGroups
    center_weight: np.ndarray
    coarse_train_tiles: tuple[tuple[slice, slice], ...]
    coarse_decode_tiles: tuple[tuple[slice, slice], ...]


class DenseLocationPatchDatasetV4(Dataset):
    """Overlapping dense farm/no-farm patches for v4 location loss."""

    def __init__(
        self,
        *,
        features: np.ndarray,
        grid_rows: np.ndarray,
        grid_cols: np.ndarray,
        positive_sites: np.ndarray,
        config: LocationBackboneConfig,
        origins: tuple[tuple[int, int], ...],
        groups: dict[tuple[int, int], np.ndarray],
    ) -> None:
        self.features = features.astype(np.float32, copy=False)
        self.grid_rows = grid_rows.astype(np.int32, copy=False)
        self.grid_cols = grid_cols.astype(np.int32, copy=False)
        self.positive_sites = positive_sites.astype(np.float32, copy=False)
        self.patch_size = int(config.patch_size)
        self.config = config
        self.origins = origins
        self.groups = groups
        (
            self.center_positive_flags,
            self.context_positive_flags,
            self.general_negative_flags,
        ) = self._bucket_flags(float(config.center_sampling_fraction))
        self.positive_flags = self.center_positive_flags | self.context_positive_flags

    def _bucket_flags(self, center_sampling_fraction: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        crop_size = max(1, int(round(self.patch_size * center_sampling_fraction)))
        crop_size = min(self.patch_size, crop_size)
        row0_center = (self.patch_size - crop_size) // 2
        col0_center = (self.patch_size - crop_size) // 2
        row1_center = row0_center + crop_size
        col1_center = col0_center + crop_size
        center_positive: list[bool] = []
        context_positive: list[bool] = []
        general_negative: list[bool] = []
        for origin in self.origins:
            row0, col0 = origin
            local_sites = self.positive_sites[
                (self.positive_sites[:, 0] >= row0) & (self.positive_sites[:, 0] < row0 + self.patch_size) &
                (self.positive_sites[:, 1] >= col0) & (self.positive_sites[:, 1] < col0 + self.patch_size)
            ]
            any_positive = len(local_sites) > 0
            if any_positive:
                local_rows = local_sites[:, 0] - int(row0)
                local_cols = local_sites[:, 1] - int(col0)
                in_center = (
                    (local_rows >= row0_center) & (local_rows < row1_center) &
                    (local_cols >= col0_center) & (local_cols < col1_center)
                )
                has_center_positive = bool(in_center.any())
            else:
                has_center_positive = False
            center_positive.append(has_center_positive)
            context_positive.append(any_positive and not has_center_positive)
            general_negative.append(not any_positive)
        return (
            np.asarray(center_positive, dtype=bool),
            np.asarray(context_positive, dtype=bool),
            np.asarray(general_negative, dtype=bool),
        )

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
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
        heatmap, density, offset, offset_weight, count, heatmap_weight = make_target_patch(
            row0,
            col0,
            self.patch_size,
            self.positive_sites,
            self.config,
        )
        if (not math.isfinite(float(count))) or float(count) < 0.0 or float(count) > float(self.patch_size * self.patch_size):
            raise RuntimeError(
                "Invalid count from DenseLocationPatchDatasetV4.__getitem__: "
                f"item={item} row0={row0} col0={col0} count={count!r} "
                f"patch_size={self.patch_size} positive_sites={len(self.positive_sites)}"
            )
        targets = {
            "center_heatmap": torch.from_numpy(heatmap.astype(np.float32, copy=False)),
            "density": torch.from_numpy(density.astype(np.float32, copy=False)),
            "offset": torch.from_numpy(offset.astype(np.float32, copy=False)),
            "offset_weight": torch.from_numpy(offset_weight.astype(np.float32, copy=False)),
            "count": torch.tensor(count, dtype=torch.float32),
            "heatmap_weight": torch.from_numpy(heatmap_weight.astype(np.float32, copy=False)),
        }
        return (
            torch.from_numpy(feature_patch),
            torch.from_numpy(observed.astype(np.float32, copy=False)),
            targets,
        )


class PositiveAwarePatchSampler(Sampler[int]):
    """Mixture sampler that oversamples patches containing at least one farm."""

    def __init__(
        self,
        positive_flags: np.ndarray,
        *,
        positive_fraction: float,
        seed: int,
        num_samples: int | None = None,
    ) -> None:
        self.positive_indices = np.flatnonzero(positive_flags)
        self.general_indices = np.arange(len(positive_flags), dtype=np.int64)
        self.positive_fraction = float(positive_fraction)
        self.seed = int(seed)
        self.num_samples = int(num_samples or len(positive_flags))
        self.epoch = 0

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        self.epoch += 1
        if len(self.general_indices) == 0:
            return iter(())
        use_positive = len(self.positive_indices) > 0 and self.positive_fraction > 0.0
        sampled: list[int] = []
        for _ in range(self.num_samples):
            if use_positive and rng.random() < self.positive_fraction:
                sampled.append(int(rng.choice(self.positive_indices)))
            else:
                sampled.append(int(rng.choice(self.general_indices)))
        return iter(sampled)

    def __len__(self) -> int:
        return self.num_samples


class CenterAwarePatchSampler(Sampler[int]):
    """Three-bucket sampler aligned with center-weighted dense supervision.

    Patch-level positive sampling is too blunt when the loss and inference
    stitching both trust the center most. This sampler separates positives in
    the central crop from positives that only provide context, while still
    keeping a configurable stream of pure negatives.
    """

    def __init__(
        self,
        *,
        center_positive_flags: np.ndarray,
        context_positive_flags: np.ndarray,
        general_negative_flags: np.ndarray,
        fractions: tuple[float, float, float],
        seed: int,
        num_samples: int,
    ) -> None:
        self.buckets = {
            "center_positive": np.flatnonzero(center_positive_flags),
            "context_positive": np.flatnonzero(context_positive_flags),
            "general_negative": np.flatnonzero(general_negative_flags),
        }
        self.fractions = np.asarray(fractions, dtype=np.float64)
        self.seed = int(seed)
        self.num_samples = int(num_samples)
        self.epoch = 0

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        self.epoch += 1
        available_names = [name for name, indices in self.buckets.items() if len(indices) > 0]
        if not available_names:
            return iter(())
        raw_weights = np.asarray(
            [
                self.fractions[("center_positive", "context_positive", "general_negative").index(name)]
                for name in available_names
            ],
            dtype=np.float64,
        )
        if raw_weights.sum() <= 0.0:
            raw_weights = np.ones_like(raw_weights)
        weights = raw_weights / raw_weights.sum()
        sampled: list[int] = []
        for _ in range(self.num_samples):
            bucket_name = str(rng.choice(available_names, p=weights))
            sampled.append(int(rng.choice(self.buckets[bucket_name])))
        return iter(sampled)

    def __len__(self) -> int:
        return self.num_samples


def _group_norm_groups(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ConvNormMish(nn.Module):
    """Small projection used in the supervised decoder."""

    def __init__(self, in_channels: int, out_channels: int, *, kernel_size: int = 1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.GroupNorm(_group_norm_groups(out_channels), out_channels),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LightRefinementBlock(nn.Module):
    """Cheap residual refinement block for dense supervised decoding."""

    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_norm_groups(channels), channels),
            nn.Mish(),
            nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_norm_groups(channels), channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        refined = self.block(x)
        if refined.shape == x.shape:
            refined = refined + x
        return F.mish(refined)


class BilinearUpProject(nn.Module):
    """Bilinear x2 upsampling followed by a light channel projection."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.project = ConvNormMish(in_channels, out_channels, kernel_size=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.project(x)


class SkipLocationDecoderV4(nn.Module):
    """Compact FPN/LinkNet-style decoder with two additive lateral skips.

    Only the 20x20 and 40x40 encoder maps are tapped. Those two skips recover
    useful spatial detail without turning the model into a full U-Net. Additive
    skips are used instead of concatenation so each lateral path stays narrow
    and the supervised decoder remains much smaller than the encoder.
    """

    def __init__(
        self,
        *,
        latent_channels: int,
        skip20_channels: int,
        skip40_channels: int,
        stage_channels: tuple[int, int, int, int],
        dropout: float,
    ) -> None:
        super().__init__()
        if len(stage_channels) != 4:
            raise ValueError("decoder_stage_channels must contain exactly four widths")
        width10, width20, width40, width_full = (int(value) for value in stage_channels)
        if min(width10, width20, width40, width_full) <= 0:
            raise ValueError("decoder_stage_channels must be positive")
        self.stage_channels = (width10, width20, width40, width_full)
        self.bottleneck_proj = ConvNormMish(latent_channels, width10, kernel_size=1)
        self.up20 = BilinearUpProject(width10, width20)
        self.lateral20 = ConvNormMish(skip20_channels, width20, kernel_size=1)
        self.refine20 = LightRefinementBlock(width20, dropout)
        self.up40 = BilinearUpProject(width20, width40)
        self.lateral40 = ConvNormMish(skip40_channels, width40, kernel_size=1)
        # v2a widens the decoder modestly and doubles only the 40x40 and
        # 160x160 refinements. That adds capacity where localization detail is
        # recovered while keeping the decoder far below a full U-Net.
        self.refine40 = nn.Sequential(
            LightRefinementBlock(width40, dropout),
            LightRefinementBlock(width40, dropout),
        )
        # The auxiliary 40x40 head gives an early supervised signal to the
        # top-down path. It is intentionally tiny and used only for location.
        self.aux_head = nn.Conv2d(width40, 1, kernel_size=1)
        self.up80 = BilinearUpProject(width40, width_full)
        self.refine80 = LightRefinementBlock(width_full, dropout)
        self.up_full = BilinearUpProject(width_full, width_full)
        self.refine_full = nn.Sequential(
            LightRefinementBlock(width_full, dropout),
            LightRefinementBlock(width_full, dropout),
        )
        self.center_heatmap_head = nn.Conv2d(width_full, 1, kernel_size=1)
        self.offset_head = nn.Conv2d(width_full, 2, kernel_size=1)
        # v4 drops the pooled scalar count head. Density stays dense at the
        # patch grid so overlap-stitched decoding can stay grid-based end to end.
        self.density_logits_head = nn.Conv2d(width_full, 1, kernel_size=1)

    def forward(
        self,
        *,
        latent: torch.Tensor,
        skip20: torch.Tensor,
        skip40: torch.Tensor,
        output_size: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        x = self.bottleneck_proj(latent)
        x = self.up20(x)
        x = self._match_spatial(x, skip20.shape[-2:])
        x = self.refine20(x + self.lateral20(skip20))
        x = self.up40(x)
        x = self._match_spatial(x, skip40.shape[-2:])
        x = self.refine40(x + self.lateral40(skip40))
        aux_logits = self.aux_head(x)
        aux_logits = F.interpolate(aux_logits, size=output_size, mode="bilinear", align_corners=False)
        x = self.refine80(self.up80(x))
        x = self.refine_full(self.up_full(x))
        x = self._match_spatial(x, output_size)
        return {
            "center_heatmap_logits": self.center_heatmap_head(x),
            "offset_preds": self.offset_head(x),
            "density_logits": self.density_logits_head(x),
            "aux_logits": aux_logits,
        }

    @staticmethod
    def _match_spatial(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        if x.shape[-2:] == size:
            return x
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


@dataclass(frozen=True)
class EncoderFeatureMaps:
    skip40: torch.Tensor
    skip20: torch.Tensor
    latent: torch.Tensor


class AutoencoderBackboneLocationModelV4(nn.Module):
    """V5 autoencoder encoder plus a compact supervised skip decoder."""

    def __init__(
        self,
        *,
        feature_channels: int,
        base_channels: int,
        latent_channels: int,
        depth: int,
        encoder_channel_multiplier: float,
        decoder_stage_channels: tuple[int, int, int, int],
        dropout: float,
    ) -> None:
        super().__init__()
        if feature_channels <= 0:
            raise ValueError("feature_channels must be positive")
        if depth < 2:
            raise ValueError("depth must be at least 2 for 40x40 and 20x20 skip taps")
        self.feature_channels = int(feature_channels)
        self.depth = int(depth)
        self.encoder_channels = [
            max(1, int(round(base_channels * float(encoder_channel_multiplier) * (2**level))))
            for level in range(depth)
        ]
        skip40_channels = self.encoder_channels[depth - 2]
        skip20_channels = self.encoder_channels[depth - 1]
        self.architecture_kwargs = {
            "feature_channels": int(feature_channels),
            "base_channels": int(base_channels),
            "latent_channels": int(latent_channels),
            "depth": int(depth),
            "encoder_channel_multiplier": float(encoder_channel_multiplier),
            "decoder_stage_channels": tuple(int(value) for value in decoder_stage_channels),
            "dropout": float(dropout),
        }
        self.encoder = FarmGridEncoder(
            input_channels=self.feature_channels * 2 + 1,
            base_channels=base_channels,
            latent_channels=latent_channels,
            depth=depth,
            channel_multiplier=encoder_channel_multiplier,
            dropout=dropout,
        )
        self.decoder = SkipLocationDecoderV4(
            latent_channels=latent_channels,
            skip20_channels=skip20_channels,
            skip40_channels=skip40_channels,
            stage_channels=tuple(int(value) for value in decoder_stage_channels),
            dropout=dropout,
        )

    def forward(
        self,
        features: torch.Tensor,
        observed_mask: torch.Tensor,
        *,
        return_aux: bool = True,
    ) -> dict[str, torch.Tensor] | torch.Tensor:
        if features.ndim != 4:
            raise ValueError(f"features must be [B, C, H, W], got {tuple(features.shape)}")
        if features.shape[1] != self.feature_channels:
            raise ValueError(
                f"Expected {self.feature_channels} feature channels, got {features.shape[1]}"
            )
        if observed_mask.ndim == 3:
            observed_mask = observed_mask.unsqueeze(1)
        observed_mask = observed_mask.to(dtype=features.dtype)
        known_feature_mask = observed_mask.expand(-1, self.feature_channels, -1, -1)
        model_input = torch.cat([features * known_feature_mask, known_feature_mask, observed_mask], dim=1)
        maps = self.encode_features(model_input, observed_mask)
        outputs = self.decoder(
            latent=maps.latent,
            skip20=maps.skip20,
            skip40=maps.skip40,
            output_size=features.shape[-2:],
        )
        if not return_aux:
            outputs.pop("aux_logits", None)
        return outputs

    def encode_features(self, model_input: torch.Tensor, mask: torch.Tensor) -> EncoderFeatureMaps:
        x = model_input
        skip40: torch.Tensor | None = None
        skip20: torch.Tensor | None = None
        for level, (stage, downsample) in enumerate(zip(self.encoder.stages, self.encoder.downsamples, strict=False)):
            x, mask = stage(x, mask)
            if level == self.depth - 2:
                skip40 = x
            if level == self.depth - 1:
                skip20 = x
            x, mask = downsample["conv"](x, mask)
            x = F.mish(downsample["norm"](x)) * mask
        latent, _ = self.encoder.final_stage(x, mask)
        if skip40 is None or skip20 is None:
            raise RuntimeError("Encoder skip taps were not produced; check encoder depth")
        return EncoderFeatureMaps(skip40=skip40, skip20=skip20, latent=latent)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def make_gaussian_center_weight(patch_size: int, sigma_fraction: float) -> np.ndarray:
    """Return center-emphasized weights with average weight close to 1.

    The corners keep non-zero weight, so every observed cell contributes to the
    loss. The same map is reused for overlap stitching: central predictions
    receive more trust while edge predictions still participate in blending.
    """

    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    sigma = max(float(patch_size) * float(sigma_fraction), 1e-6)
    coords = np.arange(int(patch_size), dtype=np.float32)
    center = (float(patch_size) - 1.0) / 2.0
    row, col = np.meshgrid(coords, coords, indexing="ij")
    radius2 = (row - center) ** 2 + (col - center) ** 2
    weights = np.exp(-0.5 * radius2 / (sigma * sigma)).astype(np.float32)
    weights /= max(float(weights.mean()), 1e-6)
    return weights.astype(np.float32, copy=False)


def make_valid_cell_mask(shape: tuple[int, int], rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Build a reusable valid-cell mask from sparse row/col indices."""

    mask = np.zeros(shape, dtype=bool)
    if len(rows) == 0:
        return mask
    mask[np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)] = True
    return mask


def masked_gaussian_smooth(prob_map: np.ndarray, valid_mask: np.ndarray | None, sigma_cells: float) -> np.ndarray:
    """Smooth probabilities without leaking support into invalid geography."""

    values = np.asarray(prob_map, dtype=np.float32).copy()
    if valid_mask is not None:
        values[~valid_mask] = 0.0
    if sigma_cells <= 0.0:
        return values
    if valid_mask is None:
        return scipy.ndimage.gaussian_filter(values, sigma=float(sigma_cells), mode="nearest").astype(np.float32)

    maskf = valid_mask.astype(np.float32, copy=False)
    num = scipy.ndimage.gaussian_filter(values * maskf, sigma=float(sigma_cells), mode="nearest")
    den = scipy.ndimage.gaussian_filter(maskf, sigma=float(sigma_cells), mode="nearest")
    smoothed = np.divide(num, np.maximum(den, 1e-6), out=np.zeros_like(num), where=den > 1e-6)
    smoothed[~valid_mask] = 0.0
    return smoothed.astype(np.float32, copy=False)


def filter_candidates_to_valid_mask(candidates: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Keep refined candidates only when their nearest grid cell remains valid."""

    if len(candidates) == 0:
        return candidates
    h, w = valid_mask.shape
    rr = np.rint(candidates[:, 0]).astype(np.int64)
    cc = np.rint(candidates[:, 1]).astype(np.int64)
    in_bounds = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    rr_clip = np.clip(rr, 0, h - 1)
    cc_clip = np.clip(cc, 0, w - 1)
    keep = in_bounds & valid_mask[rr_clip, cc_clip]
    return candidates[keep]


def density_from_logits(
    density_logits: torch.Tensor,
    *,
    beta: float,
    clamp_min: float,
    clamp_max: float,
) -> torch.Tensor:
    clamped = density_logits.clamp(min=float(clamp_min), max=float(clamp_max))
    return F.softplus(clamped, beta=float(beta))


def effective_patch_mass_loss_weight(config: LocationBackboneConfig, epoch: int) -> float:
    warmup_epochs = max(0, int(config.patch_mass_warmup_epochs))
    base_weight = float(config.patch_mass_loss_weight)
    if warmup_epochs <= 0:
        return base_weight
    progress = min(max(float(epoch), 0.0), float(warmup_epochs)) / float(warmup_epochs)
    return base_weight * progress


def format_metric_value(x: float | int | None) -> str:
    if x is None:
        return "n/a"
    value = float(x)
    if not math.isfinite(value):
        return "nan"
    abs_value = abs(value)
    if abs_value == 0.0:
        return "0"
    if abs_value >= 1e4 or abs_value < 1e-3:
        return f"{value:.3e}"
    if abs_value >= 100.0:
        return f"{value:.2f}"
    if abs_value >= 1.0:
        return f"{value:.4f}"
    return f"{value:.6f}"


def format_learning_rates(lrs: dict[str, float]) -> str:
    if not lrs:
        return "n/a"
    parts = []
    for key in sorted(lrs):
        label = key.removeprefix("lr_")
        parts.append(f"{label}={format_metric_value(lrs[key])}")
    return ", ".join(parts)


def max_valid_patch_count(config: LocationBackboneConfig) -> int:
    return int(config.patch_size) * int(config.patch_size)


def _count_array_stats(values: np.ndarray) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return math.nan, math.nan, math.nan
    return float(finite.min()), float(np.median(finite)), float(finite.max())


def _offending_count_examples(values: np.ndarray, invalid_mask: np.ndarray, max_examples: int = 5) -> str:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    bad = arr[np.asarray(invalid_mask, dtype=bool).reshape(-1)]
    if bad.size == 0:
        return "[]"
    shown = ", ".join(format_metric_value(x) for x in bad[:max_examples])
    suffix = ", ..." if bad.size > max_examples else ""
    return f"[{shown}{suffix}]"


def assert_valid_count_targets(
    values: torch.Tensor | np.ndarray | float,
    *,
    config: LocationBackboneConfig,
    context: str,
) -> None:
    arr = np.asarray(values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else values, dtype=np.float64).reshape(-1)
    max_valid_count = float(max_valid_patch_count(config))
    invalid_mask = (~np.isfinite(arr)) | (arr < 0.0) | (arr > max_valid_count)
    if not bool(invalid_mask.any()):
        return
    vmin, vmed, vmax = _count_array_stats(arr)
    raise RuntimeError(
        f"Invalid patch-count target detected in {context}: "
        f"min={format_metric_value(vmin)} median={format_metric_value(vmed)} max={format_metric_value(vmax)} "
        f"max_valid_count={format_metric_value(max_valid_count)} invalid_values={int(invalid_mask.sum())} "
        f"examples={_offending_count_examples(arr, invalid_mask)}"
    )


def log_epoch_summary(
    *,
    epoch: int,
    holdout_fold: int,
    stage: str | None,
    frozen: bool,
    train_metrics: dict[str, float],
    validation_metrics: dict[str, float],
    learning_rates: dict[str, float],
) -> None:
    LOGGER.info(
        "\n".join(
            [
                (
                    f"epoch={epoch} holdout_fold={holdout_fold} stage={stage or 'n/a'} "
                    f"frozen={'yes' if frozen else 'no'} "
                    f"skipped_batches={format_metric_value(train_metrics.get('train_skipped_batches'))} "
                    f"nonfinite_batches={format_metric_value(train_metrics.get('train_nonfinite_batches'))} "
                    f"patch_mass_wt={format_metric_value(train_metrics.get('train_effective_patch_mass_weight'))}"
                ),
                (
                    "train losses: "
                    f"total={format_metric_value(train_metrics.get('train_total'))}, "
                    f"heatmap={format_metric_value(train_metrics.get('train_heatmap'))}, "
                    f"offset={format_metric_value(train_metrics.get('train_offset'))}, "
                    f"density={format_metric_value(train_metrics.get('train_density'))}, "
                    f"patch_mass={format_metric_value(train_metrics.get('train_patch_mass'))}, "
                    f"tile_mass={format_metric_value(train_metrics.get('train_tile_mass'))}, "
                    f"consistency={format_metric_value(train_metrics.get('train_consistency'))}, "
                    f"aux={format_metric_value(train_metrics.get('train_aux'))}"
                ),
                (
                    "density diagnostics: "
                    f"pred_patch_mass_mean={format_metric_value(train_metrics.get('train_pred_patch_mass_mean'))}, "
                    f"pred_patch_mass_median={format_metric_value(train_metrics.get('train_pred_patch_mass_median'))}, "
                    f"pred_patch_mass_max={format_metric_value(train_metrics.get('train_pred_patch_mass_max'))}, "
                    f"true_patch_mass_min={format_metric_value(train_metrics.get('train_true_patch_mass_min'))}, "
                    f"true_patch_mass_mean={format_metric_value(train_metrics.get('train_true_patch_mass_mean'))}, "
                    f"true_patch_mass_median={format_metric_value(train_metrics.get('train_true_patch_mass_median'))}, "
                    f"true_patch_mass_max={format_metric_value(train_metrics.get('train_true_patch_mass_max'))}, "
                    f"density_logits_min={format_metric_value(train_metrics.get('train_density_logits_min'))}, "
                    f"density_logits_max={format_metric_value(train_metrics.get('train_density_logits_max'))}, "
                    f"pred_density_min={format_metric_value(train_metrics.get('train_pred_density_min'))}, "
                    f"pred_density_max={format_metric_value(train_metrics.get('train_pred_density_max'))}"
                ),
                (
                    "validation: "
                    f"val_score={format_metric_value(validation_metrics.get('v4_model_selection_score', validation_metrics.get('val_score')))}, "
                    f"val_ap={format_metric_value(validation_metrics.get('location_average_precision', validation_metrics.get('val_ap')))}, "
                    f"weighted_f1_1000={format_metric_value(validation_metrics.get('weighted_f1_1000m'))}, "
                    f"weighted_f1_2000={format_metric_value(validation_metrics.get('weighted_f1_2000m'))}, "
                    f"dist_med={format_metric_value(validation_metrics.get('site_nearest_dist_median', validation_metrics.get('dist_med')))}"
                ),
                (
                    "validation counts: "
                    f"predicted_density_mass={format_metric_value(validation_metrics.get('predicted_density_mass'))}, "
                    f"decoded_candidate_count={format_metric_value(validation_metrics.get('decoded_candidate_count'))}, "
                    f"actual_positive_cell_count={format_metric_value(validation_metrics.get('actual_positive_cell_count'))}, "
                    f"density_count_calibration_ratio={format_metric_value(validation_metrics.get('density_count_calibration_ratio'))}"
                ),
                f"learning_rates: {format_learning_rates(learning_rates)}",
            ]
        )
    )


def emit_epoch_warnings(
    *,
    epoch: int,
    holdout_fold: int,
    train_metrics: dict[str, float],
    validation_metrics: dict[str, float],
    config: LocationBackboneConfig,
    zero_decode_streak: int,
) -> None:
    train_heatmap = float(train_metrics.get("train_heatmap", math.nan))
    train_patch_mass = float(train_metrics.get("train_patch_mass", math.nan))
    if math.isfinite(train_heatmap) and train_heatmap > 0.0 and math.isfinite(train_patch_mass):
        if train_patch_mass > 100.0 * train_heatmap:
            LOGGER.warning(
                "epoch=%s holdout_fold=%s patch_mass_loss dominates heatmap loss: patch_mass=%s heatmap=%s",
                epoch,
                holdout_fold,
                format_metric_value(train_patch_mass),
                format_metric_value(train_heatmap),
            )

    pred_patch_mass_max = float(train_metrics.get("train_pred_patch_mass_max", math.nan))
    true_patch_mass_max = float(train_metrics.get("train_true_patch_mass_max", math.nan))
    if math.isfinite(pred_patch_mass_max) and math.isfinite(true_patch_mass_max) and true_patch_mass_max > 0.0:
        if pred_patch_mass_max > 10.0 * true_patch_mass_max:
            LOGGER.warning(
                "epoch=%s holdout_fold=%s predicted patch mass is far above target: pred_max=%s true_max=%s",
                epoch,
                holdout_fold,
                format_metric_value(pred_patch_mass_max),
                format_metric_value(true_patch_mass_max),
            )

    clamp_hit_fraction = float(train_metrics.get("train_density_logits_ceiling_fraction", 0.0))
    if math.isfinite(clamp_hit_fraction) and clamp_hit_fraction >= 0.01:
        LOGGER.warning(
            "epoch=%s holdout_fold=%s density logits are hitting the clamp ceiling often: hit_fraction=%s clamp_max=%s",
            epoch,
            holdout_fold,
            format_metric_value(clamp_hit_fraction),
            format_metric_value(config.density_logit_clamp_max),
        )

    if zero_decode_streak >= 2:
        LOGGER.warning(
            "epoch=%s holdout_fold=%s decoded_candidate_count has been zero for %s consecutive epochs",
            epoch,
            holdout_fold,
            zero_decode_streak,
        )

    nonfinite_batches = float(train_metrics.get("train_nonfinite_batches", 0.0))
    total_batches = max(
        float(train_metrics.get("train_batches", 0.0)) + float(train_metrics.get("train_skipped_batches", 0.0)),
        1.0,
    )
    if nonfinite_batches > 0.0 and nonfinite_batches / total_batches >= 0.1:
        LOGGER.warning(
            "epoch=%s holdout_fold=%s too many batches had non-finite losses: nonfinite=%s total=%s",
            epoch,
            holdout_fold,
            format_metric_value(nonfinite_batches),
            format_metric_value(total_batches),
        )


def blur_heatmap_prob_torch(prob: torch.Tensor, sigma_cells: float) -> torch.Tensor:
    if sigma_cells <= 0.0:
        return prob
    kernel = max(1, int(round(float(sigma_cells) * 2.0)))
    kernel = kernel * 2 + 1
    return F.avg_pool2d(prob, kernel_size=kernel, stride=1, padding=kernel // 2)


def build_regular_tile_slices(height: int, width: int, tile_grid: tuple[int, int]) -> tuple[tuple[slice, slice], ...]:
    tile_rows = max(1, int(tile_grid[0]))
    tile_cols = max(1, int(tile_grid[1]))
    row_edges = np.linspace(0, height, tile_rows + 1, dtype=np.int32)
    col_edges = np.linspace(0, width, tile_cols + 1, dtype=np.int32)
    tiles: list[tuple[slice, slice]] = []
    for ridx in range(tile_rows):
        for cidx in range(tile_cols):
            r0, r1 = int(row_edges[ridx]), int(row_edges[ridx + 1])
            c0, c1 = int(col_edges[cidx]), int(col_edges[cidx + 1])
            if r1 > r0 and c1 > c0:
                tiles.append((slice(r0, r1), slice(c0, c1)))
    return tuple(tiles)


def aggregate_tile_masses_torch(values: torch.Tensor, tiles: tuple[tuple[slice, slice], ...]) -> torch.Tensor:
    if values.ndim != 4:
        raise ValueError(f"Expected [B, C, H, W] tensor, got {tuple(values.shape)}")
    masses = [values[:, :, rs, cs].sum(dim=(-2, -1)) for rs, cs in tiles]
    if not masses:
        return values.new_zeros((values.shape[0], values.shape[1], 0))
    return torch.stack(masses, dim=-1)


@dataclass(frozen=True)
class DenseLocationLossOutput:
    total_loss: torch.Tensor
    heatmap_loss: torch.Tensor
    offset_loss: torch.Tensor
    density_map_loss: torch.Tensor
    patch_mass_loss: torch.Tensor
    tile_mass_loss: torch.Tensor
    consistency_loss: torch.Tensor
    aux_loss: torch.Tensor
    predicted_patch_mass: torch.Tensor
    true_patch_mass: torch.Tensor
    density_logits_min: torch.Tensor
    density_logits_max: torch.Tensor
    pred_density_min: torch.Tensor
    pred_density_max: torch.Tensor
    effective_patch_mass_weight: torch.Tensor


def compute_dense_location_loss_v4(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    observed_mask: torch.Tensor,
    center_weight: torch.Tensor,
    *,
    config: LocationBackboneConfig,
    epoch: int,
) -> DenseLocationLossOutput:
    logits = outputs["center_heatmap_logits"]
    density_logits = outputs["density_logits"]
    offset_preds = outputs["offset_preds"]
    tgt_heatmap = targets["center_heatmap"]
    tgt_density = targets["density"]
    tgt_offset = targets["offset"]
    heatmap_wt = targets["heatmap_weight"]
    offset_wt = targets["offset_weight"]
    true_count = targets["count"]

    if logits.ndim == 3:
        logits = logits.unsqueeze(1)
    if density_logits.ndim == 3:
        density_logits = density_logits.unsqueeze(1)
    if tgt_heatmap.ndim == 3:
        tgt_heatmap = tgt_heatmap.unsqueeze(1)
    if tgt_density.ndim == 3:
        tgt_density = tgt_density.unsqueeze(1)
    if heatmap_wt.ndim == 3:
        heatmap_wt = heatmap_wt.unsqueeze(1)
    if offset_wt.ndim == 3:
        offset_wt = offset_wt.unsqueeze(1)
    if observed_mask.ndim == 3:
        observed_mask = observed_mask.unsqueeze(1)

    obs = observed_mask.to(device=logits.device, dtype=logits.dtype)
    cw = center_weight
    if cw.ndim == 2:
        cw = cw.unsqueeze(0).unsqueeze(0)
    elif cw.ndim == 3:
        cw = cw.unsqueeze(1)
    cw = cw.to(device=logits.device, dtype=logits.dtype)

    tgt_heatmap = tgt_heatmap.to(device=logits.device, dtype=logits.dtype)
    tgt_density = tgt_density.to(device=logits.device, dtype=logits.dtype)
    tgt_offset = tgt_offset.to(device=offset_preds.device, dtype=offset_preds.dtype)
    heatmap_wt = heatmap_wt.to(device=logits.device, dtype=logits.dtype)
    offset_wt = offset_wt.to(device=offset_preds.device, dtype=offset_preds.dtype)
    true_count = true_count.to(device=logits.device, dtype=logits.dtype)

    combined_heatmap_weight = obs * cw * heatmap_wt
    pos_weight_tensor = None
    if config.pos_weight is not None:
        pos_weight_tensor = torch.as_tensor([float(config.pos_weight)], dtype=logits.dtype, device=logits.device)
    heatmap_bce = F.binary_cross_entropy_with_logits(
        logits,
        tgt_heatmap,
        reduction="none",
        pos_weight=pos_weight_tensor,
    )
    pt = torch.exp(-heatmap_bce)
    focal = config.focal_alpha * ((1.0 - pt) ** config.focal_gamma) * heatmap_bce
    heatmap_loss = (focal * combined_heatmap_weight).sum() / combined_heatmap_weight.sum().clamp_min(1.0)

    offset_combined_weight = obs.to(dtype=offset_preds.dtype) * cw.to(dtype=offset_preds.dtype) * offset_wt
    offset_huber = F.smooth_l1_loss(offset_preds, tgt_offset, reduction="none", beta=1.0)
    offset_weight_full = offset_combined_weight.expand_as(offset_huber)
    offset_loss = (offset_huber * offset_weight_full).sum() / offset_weight_full.sum().clamp_min(1.0)

    pred_density = density_from_logits(
        density_logits,
        beta=config.density_softplus_beta,
        clamp_min=config.density_logit_clamp_min,
        clamp_max=config.density_logit_clamp_max,
    )
    density_weight = obs * cw
    density_residual = F.smooth_l1_loss(pred_density, tgt_density, reduction="none", beta=1.0)
    density_map_loss = (density_residual * density_weight).sum() / density_weight.sum().clamp_min(1.0)

    masked_pred_density = pred_density * obs
    masked_tgt_density = tgt_density * obs
    pred_patch_mass = masked_pred_density.sum(dim=(1, 2, 3))
    true_patch_mass = true_count
    pred_patch_mass_for_loss = pred_patch_mass
    if config.max_patch_mass_for_loss is not None:
        pred_patch_mass_for_loss = pred_patch_mass_for_loss.clamp(max=float(config.max_patch_mass_for_loss))
    patch_mass_loss = F.smooth_l1_loss(pred_patch_mass_for_loss, true_patch_mass, reduction="mean", beta=1.0)

    coarse_tiles = build_regular_tile_slices(
        int(pred_density.shape[-2]),
        int(pred_density.shape[-1]),
        config.coarse_tile_grid,
    )
    pred_tile_mass = aggregate_tile_masses_torch(masked_pred_density, coarse_tiles)
    true_tile_mass = aggregate_tile_masses_torch(masked_tgt_density, coarse_tiles)
    tile_mass_loss = F.smooth_l1_loss(pred_tile_mass, true_tile_mass, reduction="mean", beta=1.0)

    heatmap_prob = torch.sigmoid(logits)
    blurred_prob = blur_heatmap_prob_torch(heatmap_prob, config.consistency_blur_sigma_cells) * obs
    prob_tile_mass = aggregate_tile_masses_torch(blurred_prob, coarse_tiles)
    prob_total = prob_tile_mass.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    density_total = pred_tile_mass.sum(dim=-1, keepdim=True).detach()
    prob_mass_like = prob_tile_mass * (density_total / prob_total)
    consistency_loss = F.smooth_l1_loss(prob_mass_like, pred_tile_mass, reduction="mean", beta=1.0)

    if config.use_aux_head:
        aux_logits = outputs["aux_logits"]
        aux_bce = F.binary_cross_entropy_with_logits(aux_logits, tgt_heatmap, reduction="none")
        aux_pt = torch.exp(-aux_bce)
        aux_focal = config.focal_alpha * ((1.0 - aux_pt) ** config.focal_gamma) * aux_bce
        aux_loss = (aux_focal * combined_heatmap_weight).sum() / combined_heatmap_weight.sum().clamp_min(1.0)
    else:
        aux_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)

    effective_patch_mass_weight = effective_patch_mass_loss_weight(config, epoch)
    total_loss = (
        config.heatmap_loss_weight * heatmap_loss
        + config.offset_loss_weight * offset_loss
        + config.density_loss_weight * density_map_loss
        + effective_patch_mass_weight * patch_mass_loss
        + config.tile_mass_loss_weight * tile_mass_loss
        + config.consistency_loss_weight * consistency_loss
        + config.aux_heatmap_weight * aux_loss
    )
    return DenseLocationLossOutput(
        total_loss=total_loss,
        heatmap_loss=heatmap_loss,
        offset_loss=offset_loss,
        density_map_loss=density_map_loss,
        patch_mass_loss=patch_mass_loss,
        tile_mass_loss=tile_mass_loss,
        consistency_loss=consistency_loss,
        aux_loss=aux_loss,
        predicted_patch_mass=pred_patch_mass.detach().mean(),
        true_patch_mass=true_patch_mass.detach().mean(),
        density_logits_min=density_logits.detach().amin(),
        density_logits_max=density_logits.detach().amax(),
        pred_density_min=pred_density.detach().amin(),
        pred_density_max=pred_density.detach().amax(),
        effective_patch_mass_weight=torch.as_tensor(
            effective_patch_mass_weight,
            device=logits.device,
            dtype=logits.dtype,
        ),
    )

def make_origin_values(n_cells: int, patch_size: int, stride: int) -> np.ndarray:
    max_origin = max(int(n_cells) - int(patch_size), 0)
    values = list(range(0, max_origin + 1, int(stride)))
    if not values or values[-1] != max_origin:
        values.append(max_origin)
    return np.asarray(sorted(set(values)), dtype=np.int32)


def covered_origin_values(coord: int, origin_values: np.ndarray, patch_size: int) -> np.ndarray:
    lower = int(coord) - int(patch_size) + 1
    upper = int(coord)
    left = int(np.searchsorted(origin_values, lower, side="left"))
    right = int(np.searchsorted(origin_values, upper, side="right"))
    return origin_values[left:right]


def patch_origins_for_cells(
    grid_rows: np.ndarray,
    grid_cols: np.ndarray,
    *,
    patch_size: int,
    stride: int,
    n_rows: int,
    n_cols: int,
) -> tuple[tuple[int, int], ...]:
    if patch_size <= 0 or stride <= 0:
        raise ValueError("patch_size and stride must be positive")
    row_origins = make_origin_values(n_rows, patch_size, stride)
    col_origins = make_origin_values(n_cols, patch_size, stride)
    origins: set[tuple[int, int]] = set()
    for row, col in zip(grid_rows.tolist(), grid_cols.tolist(), strict=False):
        for row0 in covered_origin_values(int(row), row_origins, patch_size):
            for col0 in covered_origin_values(int(col), col_origins, patch_size):
                origins.add((int(row0), int(col0)))
    return tuple(sorted(origins))


def build_overlap_patch_groups(
    grid_rows: np.ndarray,
    grid_cols: np.ndarray,
    *,
    origins: tuple[tuple[int, int], ...],
    patch_size: int,
    stride: int,
    n_rows: int,
    n_cols: int,
) -> PatchGroups:
    origin_set = set(origins)
    row_origins = make_origin_values(n_rows, patch_size, stride)
    col_origins = make_origin_values(n_cols, patch_size, stride)
    groups: dict[tuple[int, int], list[int]] = {}
    for idx, (row, col) in enumerate(zip(grid_rows.tolist(), grid_cols.tolist(), strict=False)):
        for row0 in covered_origin_values(int(row), row_origins, patch_size):
            for col0 in covered_origin_values(int(col), col_origins, patch_size):
                key = (int(row0), int(col0))
                if key in origin_set:
                    groups.setdefault(key, []).append(idx)
    array_groups = {
        key: np.asarray(indices, dtype=np.int64)
        for key, indices in groups.items()
        if len(indices) > 0
    }
    kept_origins = tuple(origin for origin in origins if origin in array_groups)
    return PatchGroups(origins=kept_origins, groups=array_groups)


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
    if len(indices) == 0:
        return patch, observed
    local_rows = grid_rows[indices] - int(row0)
    local_cols = grid_cols[indices] - int(col0)
    inside = (
        (local_rows >= 0)
        & (local_rows < int(patch_size))
        & (local_cols >= 0)
        & (local_cols < int(patch_size))
    )
    if inside.any():
        use_indices = indices[inside]
        local_rows = local_rows[inside]
        local_cols = local_cols[inside]
        patch[:, local_rows, local_cols] = features[use_indices].T.astype(np.float32, copy=False)
        observed[local_rows, local_cols] = True
    return patch, observed



def classify_size_bins(sizes: np.ndarray, config: LocationBackboneConfig) -> np.ndarray:
    bins = np.zeros(len(sizes), dtype=np.int64)
    bins[sizes >= float(config.small_size_threshold)] = 1
    bins[sizes >= float(config.medium_size_threshold)] = 2
    bins[sizes >= float(config.large_size_threshold)] = 3
    return bins


def compute_size_weights(sizes: np.ndarray, config: LocationBackboneConfig) -> np.ndarray:
    if not config.size_weighting_enabled:
        return np.ones_like(sizes, dtype=np.float32)
    bins = classify_size_bins(np.asarray(sizes, dtype=np.float32), config)
    lut = np.asarray(
        [
            config.small_loss_weight,
            config.medium_loss_weight,
            config.large_loss_weight,
            config.huge_loss_weight,
        ],
        dtype=np.float32,
    )
    return lut[bins]


def compute_size_sigmas(sizes: np.ndarray, config: LocationBackboneConfig) -> np.ndarray:
    bins = classify_size_bins(np.asarray(sizes, dtype=np.float32), config)
    lut = np.asarray(
        [
            config.small_heatmap_sigma_cells,
            config.medium_heatmap_sigma_cells,
            config.large_heatmap_sigma_cells,
            config.huge_heatmap_sigma_cells,
        ],
        dtype=np.float32,
    )
    return lut[bins]


def compute_size_offset_radii(sizes: np.ndarray, config: LocationBackboneConfig) -> np.ndarray:
    bins = classify_size_bins(np.asarray(sizes, dtype=np.float32), config)
    lut = np.asarray(
        [
            config.small_offset_radius_cells,
            config.medium_offset_radius_cells,
            config.large_offset_radius_cells,
            config.huge_offset_radius_cells,
        ],
        dtype=np.float32,
    )
    return lut[bins]


def size_bucket_name(size_value: float, config: LocationBackboneConfig) -> str:
    if size_value < float(config.small_size_threshold):
        return "small"
    if size_value < float(config.medium_size_threshold):
        return "medium"
    if size_value < float(config.large_size_threshold):
        return "large"
    return "huge"

def extract_positive_sites(
    df_split: pd.DataFrame,
    topology: SpatialTopology,
    config: LocationBackboneConfig
) -> np.ndarray:
    positive_mask = df_split["herd_type_label"].ne(NEGATIVE_LABEL)
    positive_df = df_split.loc[positive_mask].copy()
    if positive_df.empty:
        return np.zeros((0, 6), dtype=np.float32)

    pos_positions = topology.subset_positions(positive_df.index)
    positive_df["grid_row"] = pos_positions["grid_row"].to_numpy(dtype=np.int32)
    positive_df["grid_col"] = pos_positions["grid_col"].to_numpy(dtype=np.int32)

    agg = config.site_size_aggregation
    if agg == "sum":
        grouped = positive_df.groupby(["grid_row", "grid_col"])["herd_size"].sum().reset_index()
    elif agg == "max":
        grouped = positive_df.groupby(["grid_row", "grid_col"])["herd_size"].max().reset_index()
    elif agg == "mean":
        grouped = positive_df.groupby(["grid_row", "grid_col"])["herd_size"].mean().reset_index()
    else:
        grouped = positive_df.groupby(["grid_row", "grid_col"])["herd_size"].sum().reset_index()

    sizes = grouped["herd_size"].to_numpy(dtype=np.float32)
    weights = compute_size_weights(sizes, config)
    sigmas = compute_size_sigmas(sizes, config)
    radii = compute_size_offset_radii(sizes, config)

    return np.column_stack([
        grouped["grid_row"].to_numpy(dtype=np.float32),
        grouped["grid_col"].to_numpy(dtype=np.float32),
        weights,
        sizes,
        sigmas,
        radii,
    ])


def make_target_patch(
    row0: int,
    col0: int,
    patch_size: int,
    positive_sites: np.ndarray,
    config: LocationBackboneConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Build v4 targets.

    Heatmap stays sharp for candidate peaks, while density is additive and
    normalized so its patch sum approximates the number of positive cells.
    """

    if len(positive_sites) > 0:
        max_radius = float(np.max(positive_sites[:, 5]))
        max_sigma = float(np.max(positive_sites[:, 4]))
        local_mask = (
            (positive_sites[:, 0] >= row0 - max_radius - config.density_target_truncate_sigmas * max_sigma) &
            (positive_sites[:, 0] < row0 + patch_size + max_radius + config.density_target_truncate_sigmas * max_sigma) &
            (positive_sites[:, 1] >= col0 - max_radius - config.density_target_truncate_sigmas * max_sigma) &
            (positive_sites[:, 1] < col0 + patch_size + max_radius + config.density_target_truncate_sigmas * max_sigma)
        )
        local_sites = positive_sites[local_mask]
    else:
        local_sites = np.zeros((0, 6), dtype=np.float32)

    heatmap = np.zeros((patch_size, patch_size), dtype=np.float32)
    density = np.zeros((patch_size, patch_size), dtype=np.float32)
    offset = np.zeros((2, patch_size, patch_size), dtype=np.float32)
    offset_weight = np.zeros((patch_size, patch_size), dtype=np.float32)
    heatmap_weight = np.ones((patch_size, patch_size), dtype=np.float32)

    in_patch_sites = np.zeros((0, 6), dtype=np.float32)
    if len(local_sites) > 0:
        in_patch = (
            (local_sites[:, 0] >= row0) & (local_sites[:, 0] < row0 + patch_size) &
            (local_sites[:, 1] >= col0) & (local_sites[:, 1] < col0 + patch_size)
        )
        in_patch_sites = local_sites[in_patch]
        count = float(len(in_patch_sites))

        pr, pc = np.meshgrid(np.arange(patch_size) + row0, np.arange(patch_size) + col0, indexing="ij")
        pr = pr[..., np.newaxis]
        pc = pc[..., np.newaxis]

        sr = local_sites[:, 0].reshape(1, 1, -1)
        sc = local_sites[:, 1].reshape(1, 1, -1)
        sw = local_sites[:, 2].reshape(1, 1, -1)
        ss = local_sites[:, 4].reshape(1, 1, -1)
        rr = local_sites[:, 5].reshape(1, 1, -1)

        dr = sr - pr
        dc = sc - pc
        dist2 = dr**2 + dc**2
        dist = np.sqrt(dist2)

        bumps = np.exp(-0.5 * dist2 / np.maximum(ss**2, 1e-6))
        heatmap = bumps.max(axis=-1)

        nearest_idx = np.argmin(dist2, axis=-1)
        nearest_dist = np.take_along_axis(dist, np.expand_dims(nearest_idx, axis=-1), axis=-1).squeeze(-1)
        nearest_dr = np.take_along_axis(dr, np.expand_dims(nearest_idx, axis=-1), axis=-1).squeeze(-1)
        nearest_dc = np.take_along_axis(dc, np.expand_dims(nearest_idx, axis=-1), axis=-1).squeeze(-1)
        nearest_sw = np.take_along_axis(sw, np.expand_dims(nearest_idx, axis=-1), axis=-1).squeeze(-1)
        nearest_rr = np.take_along_axis(rr, np.expand_dims(nearest_idx, axis=-1), axis=-1).squeeze(-1)

        offset[0] = nearest_dr
        offset[1] = nearest_dc

        mask = nearest_dist <= nearest_rr
        offset_weight[mask] = nearest_sw[mask]
        heatmap_weight[mask] = nearest_sw[mask]
    else:
        count = 0.0

    if len(in_patch_sites) > 0:
        pr2, pc2 = np.meshgrid(np.arange(patch_size, dtype=np.float32), np.arange(patch_size, dtype=np.float32), indexing="ij")
        for site in in_patch_sites:
            local_r = float(site[0]) - float(row0)
            local_c = float(site[1]) - float(col0)
            sigma = max(float(site[4]), 1e-3)
            radius = max(1.0, float(config.density_target_truncate_sigmas) * sigma)
            dr = pr2 - local_r
            dc = pc2 - local_c
            dist2 = dr**2 + dc**2
            kernel = np.exp(-0.5 * dist2 / (sigma * sigma))
            kernel[dist2 > radius * radius] = 0.0
            kernel_sum = float(kernel.sum())
            if kernel_sum > 0.0:
                density += (kernel / kernel_sum).astype(np.float32, copy=False)

    suspicious_count = (not math.isfinite(float(count))) or float(count) < 0.0 or float(count) > float(patch_size * patch_size)
    if config.debug_count_targets and suspicious_count:
        local_rows = local_sites[:, 0] if len(local_sites) else np.asarray([], dtype=np.float32)
        local_cols = local_sites[:, 1] if len(local_sites) else np.asarray([], dtype=np.float32)
        LOGGER.warning(
            "Suspicious make_target_patch count: row0=%s col0=%s patch_size=%s in_patch_sites=%s count=%r "
            "local_row_min=%s local_row_max=%s local_col_min=%s local_col_max=%s first_in_patch=%s",
            row0,
            col0,
            patch_size,
            len(in_patch_sites),
            count,
            float(local_rows.min()) if len(local_rows) else math.nan,
            float(local_rows.max()) if len(local_rows) else math.nan,
            float(local_cols.min()) if len(local_cols) else math.nan,
            float(local_cols.max()) if len(local_cols) else math.nan,
            in_patch_sites[:5].tolist() if len(in_patch_sites) else [],
        )

    return heatmap, density, offset, offset_weight, count, heatmap_weight

def apply_augmentations(features: torch.Tensor, observed: torch.Tensor, config: LocationBackboneConfig, epoch: int) -> tuple[torch.Tensor, torch.Tensor]:
    if config.gaussian_noise_std > 0:
        features = features + torch.randn_like(features) * config.gaussian_noise_std
    if config.feature_dropout_probability > 0:
        drop_mask = torch.rand((features.size(0), features.size(1), 1, 1), device=features.device) > config.feature_dropout_probability
        features = features * drop_mask.float()
    if config.cell_dropout > 0:
        drop_mask = torch.rand((observed.size(0), observed.size(1), observed.size(2)), device=observed.device) > config.cell_dropout
        observed = observed * drop_mask
    if config.block_mask_ratio_max > 0:
        warmup = min(1.0, epoch / max(1, config.block_mask_warmup_epochs))
        ratio = config.block_mask_ratio_max * warmup
        if ratio > 0:
            B, _, H, W = features.shape
            block_size = int(math.sqrt(ratio * H * W))
            if block_size > 0:
                r0 = torch.randint(0, max(1, H - block_size), (B,), device=features.device)
                c0 = torch.randint(0, max(1, W - block_size), (B,), device=features.device)
                for i in range(B):
                    features[i, :, r0[i]:r0[i]+block_size, c0[i]:c0[i]+block_size] = 0.0
                    observed[i, r0[i]:r0[i]+block_size, c0[i]:c0[i]+block_size] = False
    return features, observed


def select_feature_columns(
    df: pd.DataFrame,
    *,
    config: LocationBackboneConfig,
    checkpoint: dict[str, Any] | None,
) -> tuple[str, ...]:
    checkpoint_columns = None
    if checkpoint is not None and checkpoint.get("feature_columns") is not None:
        checkpoint_columns = tuple(str(column) for column in checkpoint["feature_columns"])
    if checkpoint_columns:
        missing = [column for column in checkpoint_columns if column not in df.columns]
        if missing:
            raise ValueError(
                "Pretrained checkpoint feature columns are missing from the training table: "
                f"{missing[:20]} (n={len(missing)})"
            )
        non_numeric = [
            column
            for column in checkpoint_columns
            if not pd.api.types.is_numeric_dtype(df[column])
        ]
        if non_numeric:
            raise TypeError(f"Checkpoint feature columns are not numeric in the table: {non_numeric[:20]}")
        leaked = sorted(set(checkpoint_columns).intersection(FORBIDDEN_FEATURE_COLUMNS | {config.group_column}))
        if leaked:
            raise ValueError(f"Checkpoint feature columns include leakage-sensitive columns: {leaked}")
        return checkpoint_columns

    excluded = FORBIDDEN_FEATURE_COLUMNS | {config.group_column}
    columns = [
        column
        for column in df.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(df[column])
    ]
    if not columns:
        raise ValueError("No usable numeric feature columns remain after forbidden-column filtering")
    return tuple(columns)


def fit_feature_normalizer(
    train_features: pd.DataFrame,
    *,
    checkpoint: dict[str, Any] | None,
    use_checkpoint_normalization: bool,
) -> FeatureNormalizer:
    feature_count = train_features.shape[1]
    if use_checkpoint_normalization and checkpoint is not None:
        mean = checkpoint.get("feature_mean")
        scale = checkpoint.get("feature_scale")
        if mean is not None and scale is not None:
            mean_array = np.asarray(mean, dtype=np.float32)
            scale_array = np.asarray(scale, dtype=np.float32)
            if len(mean_array) == feature_count and len(scale_array) == feature_count:
                scale_array = scale_array.copy()
                scale_array[~np.isfinite(scale_array) | (np.abs(scale_array) < 1e-6)] = 1.0
                fill_values = np.nan_to_num(mean_array, nan=0.0, posinf=0.0, neginf=0.0)
                return FeatureNormalizer(
                    feature_mean=np.nan_to_num(mean_array, nan=0.0, posinf=0.0, neginf=0.0),
                    feature_scale=scale_array,
                    fill_values=fill_values,
                    source="pretrained_checkpoint",
                )
            LOGGER.warning(
                "Ignoring checkpoint normalization because feature count differs: checkpoint=%s fold=%s",
                len(mean_array),
                feature_count,
            )

    raw = train_features.to_numpy(dtype=np.float32, copy=True)
    finite_raw = np.where(np.isfinite(raw), raw, np.nan)
    fill_values = np.nanmedian(finite_raw, axis=0).astype(np.float32)
    fill_values = np.nan_to_num(fill_values, nan=0.0, posinf=0.0, neginf=0.0)
    bad_rows, bad_cols = np.where(~np.isfinite(raw))
    if len(bad_rows):
        raw[bad_rows, bad_cols] = fill_values[bad_cols]
    mean = raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = raw.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
    return FeatureNormalizer(
        feature_mean=mean,
        feature_scale=scale,
        fill_values=fill_values,
        source="fold_train",
    )


def transform_features(features: pd.DataFrame, normalizer: FeatureNormalizer) -> np.ndarray:
    raw = features.to_numpy(dtype=np.float32, copy=True)
    bad_rows, bad_cols = np.where(~np.isfinite(raw))
    if len(bad_rows):
        raw[bad_rows, bad_cols] = normalizer.fill_values[bad_cols]
    transformed = (raw - normalizer.feature_mean) / normalizer.feature_scale
    return transformed.astype(np.float32, copy=False)


def model_kwargs_from_config(
    config: LocationBackboneConfig,
    *,
    feature_channels: int,
    checkpoint: dict[str, Any] | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "feature_channels": int(feature_channels),
        "base_channels": config.base_channels,
        "latent_channels": config.latent_channels,
        "depth": config.depth,
        "encoder_channel_multiplier": config.encoder_channel_multiplier,
        "decoder_stage_channels": config.decoder_stage_channels,
        "dropout": config.dropout,
    }
    if checkpoint is not None and checkpoint.get("model_kwargs") is not None:
        checkpoint_kwargs = dict(checkpoint["model_kwargs"])
        checkpoint_feature_channels = int(checkpoint_kwargs.get("feature_channels", feature_channels))
        if checkpoint_feature_channels != feature_channels:
            raise ValueError(
                "Pretrained checkpoint feature channel count does not match selected features: "
                f"checkpoint={checkpoint_feature_channels} selected={feature_channels}"
            )
        for key in ("base_channels", "latent_channels", "depth", "encoder_channel_multiplier", "dropout"):
            if key in checkpoint_kwargs:
                kwargs[key] = checkpoint_kwargs[key]
    return kwargs


def load_pretrained_encoder(
    model: AutoencoderBackboneLocationModelV4,
    checkpoint: dict[str, Any],
    *,
    checkpoint_path: Path,
) -> dict[str, Any]:
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint does not contain model_state_dict: {checkpoint_path}")
    state = checkpoint["model_state_dict"]
    encoder_state = {
        key.removeprefix("encoder."): value
        for key, value in state.items()
        if key.startswith("encoder.")
    }
    if not encoder_state:
        encoder_keys = set(model.encoder.state_dict())
        encoder_state = {key: value for key, value in state.items() if key in encoder_keys}
    if not encoder_state:
        raise ValueError(f"No encoder weights found in checkpoint: {checkpoint_path}")
    model.encoder.load_state_dict(encoder_state, strict=True)
    return {
        "loaded": True,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_format": checkpoint.get("format"),
        "checkpoint_best_epoch": checkpoint.get("best_epoch"),
        "checkpoint_best_validation_loss": checkpoint.get("best_validation_loss"),
    }


def set_backbone_frozen(model: AutoencoderBackboneLocationModelV4, frozen: bool) -> None:
    for parameter in model.encoder.parameters():
        parameter.requires_grad = not frozen


def make_optimizer(
    model: AutoencoderBackboneLocationModelV4,
    config: LocationBackboneConfig,
    *,
    include_encoder: bool,
) -> torch.optim.Optimizer:
    decoder_params = [parameter for name, parameter in model.named_parameters() if not name.startswith("encoder.")]
    parameter_groups: list[dict[str, Any]] = [
        {"params": decoder_params, "lr": config.learning_rate, "name": "decoder_head"},
    ]
    if include_encoder:
        parameter_groups.insert(
            0,
            {"params": list(model.encoder.parameters()), "lr": config.encoder_learning_rate, "name": "encoder"},
        )
    name = config.optimizer.lower()
    if name == "adamw":
        return torch.optim.AdamW(parameter_groups, weight_decay=config.weight_decay)
    if name == "adam":
        return torch.optim.Adam(parameter_groups, weight_decay=config.weight_decay)
    if name == "radam":
        return torch.optim.RAdam(parameter_groups, weight_decay=config.weight_decay)
    raise ValueError(f"Unsupported optimizer {config.optimizer!r}")


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    config: LocationBackboneConfig,
    *,
    total_steps: int,
    include_encoder: bool,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    name = config.scheduler.lower()
    if name in {"", "none", "constant"}:
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_steps),
            eta_min=min(config.encoder_learning_rate, config.learning_rate) * 0.01,
        )
    if name == "onecycle":
        max_lr = [config.encoder_learning_rate, config.learning_rate] if include_encoder else [config.learning_rate]
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=max(1, total_steps),
            pct_start=0.25,
            anneal_strategy="cos",
            cycle_momentum=False,
            div_factor=10.0,
            final_div_factor=100.0,
        )
    raise ValueError(f"Unsupported scheduler {config.scheduler!r}")


def optimizer_learning_rates(optimizer: torch.optim.Optimizer | None) -> dict[str, float]:
    if optimizer is None:
        return {}
    rates: dict[str, float] = {}
    for index, group in enumerate(optimizer.param_groups):
        name = str(group.get("name", f"group_{index}"))
        rates[f"lr_{name}"] = float(group["lr"])
    return rates


def apply_epoch_learning_rates(
    optimizer: torch.optim.Optimizer,
    *,
    config: LocationBackboneConfig,
    epoch: int,
    backbone_frozen: bool,
) -> None:
    if backbone_frozen:
        factor = 1.0
    else:
        joint_epoch = max(1, int(epoch) - int(config.freeze_backbone_epochs))
        if config.scheduler_tail.lower() in {"", "none", "constant"}:
            factor = 1.0
        elif joint_epoch <= max(0, int(config.joint_constant_epochs)):
            factor = 1.0
        elif config.scheduler_tail.lower() == "cosine":
            total_joint_epochs = max(1, int(config.epochs) - max(0, int(config.freeze_backbone_epochs)))
            tail_epochs = max(1, total_joint_epochs - max(0, int(config.joint_constant_epochs)))
            tail_epoch = max(1, joint_epoch - max(0, int(config.joint_constant_epochs)))
            progress = (tail_epoch - 1) / max(1, tail_epochs - 1)
            factor = 0.01 + 0.5 * (1.0 - 0.01) * (1.0 + math.cos(math.pi * min(1.0, progress)))
        else:
            raise ValueError(f"Unsupported scheduler_tail {config.scheduler_tail!r}")

    for group in optimizer.param_groups:
        name = str(group.get("name", "decoder_head"))
        base_lr = config.encoder_learning_rate if name == "encoder" else config.learning_rate
        group["lr"] = float(base_lr) * float(factor)


def run_train_epoch(
    model: AutoencoderBackboneLocationModelV4,
    loader: DataLoader,
    *,
    epoch: int,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    center_weight: torch.Tensor,
    config: LocationBackboneConfig,
    backbone_frozen: bool,
) -> dict[str, float]:
    model.train(True)
    if backbone_frozen:
        model.encoder.eval()
    use_amp = bool(config.use_amp and device.type == "cuda")
    totals = {
        "total_loss": 0.0,
        "heatmap_loss": 0.0,
        "offset_loss": 0.0,
        "density_loss": 0.0,
        "patch_mass_loss": 0.0,
        "tile_mass_loss": 0.0,
        "consistency_loss": 0.0,
        "aux_loss": 0.0,
        "pred_patch_mass": 0.0,
        "true_patch_mass": 0.0,
        "observed_cells": 0.0,
        "positive_cells": 0.0,
        "batches": 0.0,
        "nonfinite_batches": 0.0,
        "skipped_batches": 0.0,
        "density_logits_min": math.inf,
        "density_logits_max": -math.inf,
        "pred_density_min": math.inf,
        "pred_density_max": -math.inf,
        "density_logits_ceiling_hits": 0.0,
        "density_logits_total": 0.0,
    }
    pred_patch_mass_values: list[np.ndarray] = []
    true_patch_mass_values: list[np.ndarray] = []
    for batch_idx, (features, observed, targets) in enumerate(loader):
        features = features.to(device, non_blocking=True)
        observed = observed.to(device, non_blocking=True)
        targets = {k: v.to(device=device, dtype=torch.float32, non_blocking=True) for k, v in targets.items()}
        assert_valid_count_targets(
            targets["count"],
            config=config,
            context=(
                f"run_train_epoch(epoch={epoch}, batch_idx={batch_idx}, "
                f"stage={'decoder_only' if backbone_frozen else 'joint'}, frozen={backbone_frozen})"
            ),
        )
        optimizer.zero_grad(set_to_none=True)
        if model.training:
            features, observed = apply_augmentations(features, observed, config, epoch)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            outputs = model(features, observed, return_aux=True)
            losses = compute_dense_location_loss_v4(
                outputs,
                targets,
                observed,
                center_weight,
                config=config,
                epoch=epoch,
            )
        raw_density_logits = outputs["density_logits"].detach()
        pred_density = density_from_logits(
            raw_density_logits,
            beta=config.density_softplus_beta,
            clamp_min=config.density_logit_clamp_min,
            clamp_max=config.density_logit_clamp_max,
        ).detach()
        pred_patch_mass_batch = (pred_density * observed.unsqueeze(1)).sum(dim=(1, 2, 3)).detach().cpu().numpy()
        true_patch_mass_batch = targets["count"].detach().cpu().numpy()
        finite_pred_patch_mass = pred_patch_mass_batch[np.isfinite(pred_patch_mass_batch)]
        finite_true_patch_mass = true_patch_mass_batch[np.isfinite(true_patch_mass_batch)]
        if len(finite_pred_patch_mass):
            pred_patch_mass_values.append(finite_pred_patch_mass.astype(np.float64, copy=False))
        if len(finite_true_patch_mass):
            true_patch_mass_values.append(finite_true_patch_mass.astype(np.float64, copy=False))
        finite_density_logits = raw_density_logits[torch.isfinite(raw_density_logits)]
        if finite_density_logits.numel() > 0:
            totals["density_logits_min"] = min(totals["density_logits_min"], float(finite_density_logits.amin().detach().cpu()))
            totals["density_logits_max"] = max(totals["density_logits_max"], float(finite_density_logits.amax().detach().cpu()))
        finite_pred_density = pred_density[torch.isfinite(pred_density)]
        if finite_pred_density.numel() > 0:
            totals["pred_density_min"] = min(totals["pred_density_min"], float(finite_pred_density.amin().detach().cpu()))
            totals["pred_density_max"] = max(totals["pred_density_max"], float(finite_pred_density.amax().detach().cpu()))
        totals["density_logits_ceiling_hits"] += float(
            (raw_density_logits >= float(config.density_logit_clamp_max)).sum().detach().cpu()
        )
        totals["density_logits_total"] += float(raw_density_logits.numel())
        if not torch.isfinite(losses.total_loss):
            totals["nonfinite_batches"] += 1.0
            totals["skipped_batches"] += 1.0
            optimizer.zero_grad(set_to_none=True)
            continue
        if scaler.is_enabled():
            scaler.scale(losses.total_loss).backward()
            if config.gradient_clip_norm > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            losses.total_loss.backward()
            if config.gradient_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        totals["total_loss"] += float(losses.total_loss.detach().cpu())
        totals["heatmap_loss"] += float(losses.heatmap_loss.detach().cpu())
        totals["offset_loss"] += float(losses.offset_loss.detach().cpu())
        totals["density_loss"] += float(losses.density_map_loss.detach().cpu())
        totals["patch_mass_loss"] += float(losses.patch_mass_loss.detach().cpu())
        totals["tile_mass_loss"] += float(losses.tile_mass_loss.detach().cpu())
        totals["consistency_loss"] += float(losses.consistency_loss.detach().cpu())
        totals["aux_loss"] += float(losses.aux_loss.detach().cpu())
        totals["pred_patch_mass"] += float(losses.predicted_patch_mass.detach().cpu())
        totals["true_patch_mass"] += float(losses.true_patch_mass.detach().cpu())
        totals["observed_cells"] += float(observed.sum().detach().cpu())
        totals["positive_cells"] += float(targets["count"].sum().detach().cpu())
        totals["batches"] += 1.0
    batches = max(1.0, totals["batches"])
    if pred_patch_mass_values:
        pred_patch_mass_concat = np.concatenate(pred_patch_mass_values)
        true_patch_mass_concat = np.concatenate(true_patch_mass_values)
        pred_patch_mass_mean = float(np.mean(pred_patch_mass_concat))
        pred_patch_mass_median = float(np.median(pred_patch_mass_concat))
        pred_patch_mass_max = float(np.max(pred_patch_mass_concat))
        true_patch_mass_min = float(np.min(true_patch_mass_concat))
        true_patch_mass_mean = float(np.mean(true_patch_mass_concat))
        true_patch_mass_median = float(np.median(true_patch_mass_concat))
        true_patch_mass_max = float(np.max(true_patch_mass_concat))
    else:
        pred_patch_mass_mean = math.nan
        pred_patch_mass_median = math.nan
        pred_patch_mass_max = math.nan
        true_patch_mass_min = math.nan
        true_patch_mass_mean = math.nan
        true_patch_mass_median = math.nan
        true_patch_mass_max = math.nan
    return {
        "train_total": totals["total_loss"] / batches,
        "train_heatmap": totals["heatmap_loss"] / batches,
        "train_offset": totals["offset_loss"] / batches,
        "train_density": totals["density_loss"] / batches,
        "train_patch_mass": totals["patch_mass_loss"] / batches,
        "train_tile_mass": totals["tile_mass_loss"] / batches,
        "train_consistency": totals["consistency_loss"] / batches,
        "train_aux": totals["aux_loss"] / batches,
        "train_pred_patch_mass": totals["pred_patch_mass"] / batches,
        "train_pred_patch_mass_mean": pred_patch_mass_mean,
        "train_pred_patch_mass_median": pred_patch_mass_median,
        "train_pred_patch_mass_max": pred_patch_mass_max,
        "train_true_patch_mass_min": true_patch_mass_min,
        "train_true_patch_mass_mean": true_patch_mass_mean,
        "train_true_patch_mass_median": true_patch_mass_median,
        "train_true_patch_mass_max": true_patch_mass_max,
        "train_density_logits_min": totals["density_logits_min"] if math.isfinite(totals["density_logits_min"]) else math.nan,
        "train_density_logits_max": totals["density_logits_max"] if math.isfinite(totals["density_logits_max"]) else math.nan,
        "train_pred_density_min": totals["pred_density_min"] if math.isfinite(totals["pred_density_min"]) else math.nan,
        "train_pred_density_max": totals["pred_density_max"] if math.isfinite(totals["pred_density_max"]) else math.nan,
        "train_density_logits_ceiling_fraction": (
            totals["density_logits_ceiling_hits"] / totals["density_logits_total"]
            if totals["density_logits_total"] > 0.0
            else math.nan
        ),
        "train_effective_patch_mass_weight": effective_patch_mass_loss_weight(config, epoch),
        "train_observed_cells": totals["observed_cells"],
        "train_positive_cells": totals["positive_cells"],
        "train_batches": totals["batches"],
        "train_nonfinite_batches": totals["nonfinite_batches"],
        "train_skipped_batches": totals["skipped_batches"],
    }


def predict_validation_stitched_v4(
    model: AutoencoderBackboneLocationModelV4,
    *,
    all_features: np.ndarray,
    all_rows: np.ndarray,
    all_cols: np.ndarray,
    validation_rows: np.ndarray,
    validation_cols: np.ndarray,
    topology: SpatialTopology,
    config: LocationBackboneConfig,
    center_weight: np.ndarray,
    val_positive_sites: np.ndarray,
    valid_mask: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    origins = patch_origins_for_cells(
        validation_rows,
        validation_cols,
        patch_size=config.patch_size,
        stride=config.inference_patch_stride,
        n_rows=topology.n_rows,
        n_cols=topology.n_cols,
    )
    all_groups = build_overlap_patch_groups(
        all_rows,
        all_cols,
        origins=origins,
        patch_size=config.patch_size,
        stride=config.inference_patch_stride,
        n_rows=topology.n_rows,
        n_cols=topology.n_cols,
    ).groups
    dense_logit_sum = np.zeros((topology.n_rows, topology.n_cols), dtype=np.float32)
    dense_offset_sum = np.zeros((2, topology.n_rows, topology.n_cols), dtype=np.float32)
    dense_density_sum = np.zeros((topology.n_rows, topology.n_cols), dtype=np.float32)
    dense_weight_sum = np.zeros((topology.n_rows, topology.n_cols), dtype=np.float32)
    empty_indices = np.asarray([], dtype=np.int64)
    batch_size = max(1, int(config.inference_batch_size or config.batch_size))
    model.eval()
    patch_preds = []
    patch_trues = []
    with torch.inference_mode():
        for batch_start in range(0, len(origins), batch_size):
            batch_origins = origins[batch_start : batch_start + batch_size]
            patch_features: list[np.ndarray] = []
            patch_observed: list[np.ndarray] = []
            for row0, col0 in batch_origins:
                features_patch, observed = make_feature_patch(
                    features=all_features,
                    grid_rows=all_rows,
                    grid_cols=all_cols,
                    indices=all_groups.get((row0, col0), empty_indices),
                    row0=row0,
                    col0=col0,
                    patch_size=config.patch_size,
                )
                patch_features.append(features_patch)
                patch_observed.append(observed.astype(np.float32, copy=False))
            features_tensor = torch.from_numpy(np.stack(patch_features)).to(device, non_blocking=True)
            observed_tensor = torch.from_numpy(np.stack(patch_observed)).to(device, non_blocking=True)
            outputs = model(features_tensor, observed_tensor, return_aux=False)
            logits_np = outputs["center_heatmap_logits"].squeeze(1).detach().cpu().numpy()
            offsets_np = outputs["offset_preds"].detach().cpu().numpy()
            density_np = density_from_logits(
                outputs["density_logits"],
                beta=config.density_softplus_beta,
                clamp_min=config.density_logit_clamp_min,
                clamp_max=config.density_logit_clamp_max,
            ).squeeze(1).detach().cpu().numpy()
            for patch_idx, (row0, col0) in enumerate(batch_origins):
                r1, c1 = row0 + config.patch_size, col0 + config.patch_size
                r1_valid, c1_valid = min(r1, topology.n_rows), min(c1, topology.n_cols)
                pr1, pc1 = r1_valid - row0, c1_valid - col0
                if pr1 <= 0 or pc1 <= 0:
                    continue
                wt = center_weight[:pr1, :pc1]
                dense_logit_sum[row0:r1_valid, col0:c1_valid] += logits_np[patch_idx, :pr1, :pc1] * wt
                dense_offset_sum[0, row0:r1_valid, col0:c1_valid] += offsets_np[patch_idx, 0, :pr1, :pc1] * wt
                dense_offset_sum[1, row0:r1_valid, col0:c1_valid] += offsets_np[patch_idx, 1, :pr1, :pc1] * wt
                dense_density_sum[row0:r1_valid, col0:c1_valid] += density_np[patch_idx, :pr1, :pc1] * wt
                dense_weight_sum[row0:r1_valid, col0:c1_valid] += wt

                _, tgt_density, _, _, true_cnt, _ = make_target_patch(
                    row0,
                    col0,
                    config.patch_size,
                    val_positive_sites,
                    config,
                )
                assert_valid_count_targets(
                    np.asarray([true_cnt], dtype=np.float64),
                    config=config,
                    context=(
                        f"predict_validation_stitched_v4(batch_start={batch_start}, patch_idx={patch_idx}, "
                        f"row0={row0}, col0={col0})"
                    ),
                )
                valid_patch_mask = valid_mask[row0:r1_valid, col0:c1_valid]
                patch_preds.append(
                    float(
                        density_np[patch_idx, :pr1, :pc1][valid_patch_mask].sum()
                    )
                )
                patch_trues.append(float(tgt_density[:pr1, :pc1][valid_patch_mask].sum()))

    mask = dense_weight_sum > 0
    final_logits = np.full_like(dense_logit_sum, -30.0)
    final_logits[mask] = dense_logit_sum[mask] / dense_weight_sum[mask]
    final_offsets = np.zeros_like(dense_offset_sum)
    final_offsets[0, mask] = dense_offset_sum[0, mask] / dense_weight_sum[mask]
    final_offsets[1, mask] = dense_offset_sum[1, mask] / dense_weight_sum[mask]
    final_density = np.zeros_like(dense_density_sum)
    final_density[mask] = dense_density_sum[mask] / dense_weight_sum[mask]
    final_prob = sigmoid_np(final_logits)
    final_prob[~valid_mask] = 0.0
    final_density[~valid_mask] = 0.0
    final_offsets[:, ~valid_mask] = 0.0

    return {
        "dense_logits": final_logits,
        "dense_prob": final_prob,
        "dense_offsets": final_offsets,
        "dense_density": final_density,
        "patch_preds": np.array(patch_preds),
        "patch_trues": np.array(patch_trues),
        "validation_logits": final_logits[validation_rows, validation_cols],
        "validation_prob": final_prob[validation_rows, validation_cols],
        "predicted_density_mass": float(final_density[valid_mask].sum()),
    }


def sigmoid_np(values: np.ndarray) -> np.ndarray:
    values = np.clip(values.astype(np.float32, copy=False), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-values))).astype(np.float32, copy=False)


def evaluate_location_predictions(
    validation: pd.DataFrame,
    *,
    location_probability: np.ndarray,
    config: LocationBackboneConfig,
) -> dict[str, float]:
    y_location = validation["herd_type_label"].ne(NEGATIVE_LABEL).to_numpy(dtype=bool)
    y_score = np.asarray(location_probability, dtype=float)
    metrics: dict[str, float] = {
        "location_average_precision": average_precision(y_location, y_score),
        "location_positive_rate": float(y_location.mean()) if len(y_location) else math.nan,
        "location_observed_positives": float(y_location.sum()),
        "location_score_sum": float(np.nansum(y_score)),
        "location_count_calibration_ratio": float(np.nansum(y_score) / max(y_location.sum(), 1)),
    }
    for n in config.top_n:
        metrics[f"location_recall_at_{int(n)}"] = recall_at_n(y_location, y_score, int(n))
    metrics["location_recall_at_num_positives"] = recall_at_n(
        y_location,
        y_score,
        int(max(y_location.sum(), 1)),
    )
    nearest_top_n = int(max(y_location.sum(), 1))
    metrics.update(nearest_prediction_distances(validation, y_location, y_score, top_n=nearest_top_n))
    metrics["location_nearest_distance_score"] = exp_score(metrics["nearest_pred_dist_mean_m"], config.tau_loc_m)
    metrics["location_score_component"] = weighted_score(
        {
            "ap": metrics["location_average_precision"],
            "recall_at_p": metrics["location_recall_at_num_positives"],
            "nearest_distance": metrics["location_nearest_distance_score"],
        },
        config.location_score_weights,
    )
    metrics.update(validation_ranking_diagnostics(y_location, y_score))
    return metrics


def validation_ranking_diagnostics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=bool)
    y_score = np.asarray(y_score, dtype=float)
    positives = y_score[y_true]
    negatives = y_score[~y_true]
    metrics = {
        "mean_pred_positive": float(np.mean(positives)) if len(positives) else math.nan,
        "mean_pred_negative": float(np.mean(negatives)) if len(negatives) else math.nan,
        "p95_pred_negative": float(np.quantile(negatives, 0.95)) if len(negatives) else math.nan,
        "p99_pred_negative": float(np.quantile(negatives, 0.99)) if len(negatives) else math.nan,
        "fraction_positives_above_median_negative": math.nan,
    }
    if len(positives) and len(negatives):
        median_negative = float(np.median(negatives))
        metrics["fraction_positives_above_median_negative"] = float(np.mean(positives > median_negative))
    return metrics


def binary_focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    observed_mask: torch.Tensor,
    center_weight: torch.Tensor,
    *,
    alpha: float,
    gamma: float,
    pos_weight: float | None,
) -> torch.Tensor:
    if logits.ndim == 3:
        logits = logits.unsqueeze(1)
    if targets.ndim == 3:
        targets = targets.unsqueeze(1)
    if observed_mask.ndim == 3:
        observed_mask = observed_mask.unsqueeze(1)
    if center_weight.ndim == 2:
        center_weight = center_weight.unsqueeze(0).unsqueeze(0)
    pos_weight_tensor = None
    if pos_weight is not None:
        pos_weight_tensor = torch.as_tensor([float(pos_weight)], dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pos_weight_tensor)
    pt = torch.exp(-bce)
    focal = alpha * ((1.0 - pt) ** gamma) * bce
    weights = observed_mask.to(dtype=logits.dtype) * center_weight.to(device=logits.device, dtype=logits.dtype)
    return (focal * weights).sum() / weights.sum().clamp_min(1.0)


def legacy_validation_cell_loss_from_logits(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    config: LocationBackboneConfig,
    device: torch.device,
) -> float:
    logits_tensor = torch.from_numpy(logits.astype(np.float32, copy=False)).view(1, 1, -1, 1).to(device)
    target_tensor = torch.from_numpy(targets.astype(np.float32, copy=False)).view(1, 1, -1, 1).to(device)
    observed = torch.ones_like(target_tensor)
    center_weight = torch.ones_like(target_tensor)
    with torch.inference_mode():
        loss = binary_focal_loss_with_logits(
            logits_tensor,
            target_tensor,
            observed,
            center_weight,
            alpha=config.focal_alpha,
            gamma=config.focal_gamma,
            pos_weight=config.pos_weight,
        )
    return float(loss.detach().cpu())


def make_training_loader(
    dataset: DenseLocationPatchDatasetV4,
    *,
    config: LocationBackboneConfig,
    fold_id: int,
    device: torch.device,
) -> DataLoader:
    sampler: Sampler[int] | None = None
    shuffle = True
    if config.patch_sampling.lower() in {"center_aware", "center-aware", "site_aware", "site-aware"}:
        sampler = CenterAwarePatchSampler(
            center_positive_flags=dataset.center_positive_flags,
            context_positive_flags=dataset.context_positive_flags,
            general_negative_flags=dataset.general_negative_flags,
            fractions=(
                config.center_positive_fraction,
                config.context_positive_fraction,
                config.general_negative_fraction,
            ),
            seed=config.random_seed + fold_id * 10_007,
            num_samples=len(dataset),
        )
        shuffle = False
    elif config.patch_sampling.lower() in {"positive_aware", "positive-aware", "balanced"}:
        sampler = PositiveAwarePatchSampler(
            dataset.positive_flags,
            positive_fraction=config.positive_patch_fraction,
            seed=config.random_seed + fold_id * 10_007,
            num_samples=len(dataset),
        )
        shuffle = False
    elif config.patch_sampling.lower() not in {"uniform", "shuffle"}:
        raise ValueError(f"Unsupported patch_sampling {config.patch_sampling!r}")
    return DataLoader(
        dataset,
        batch_size=max(1, int(config.batch_size)),
        shuffle=shuffle,
        sampler=sampler,
        generator=torch.Generator().manual_seed(config.random_seed + fold_id * 1009),
        num_workers=max(0, int(config.num_workers)),
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
    )


def prepare_fold_data(
    *,
    df: pd.DataFrame,
    folds: pd.DataFrame,
    feature_columns: tuple[str, ...],
    checkpoint: dict[str, Any] | None,
    config: LocationBackboneConfig,
    fold_id: int,
) -> FoldPreparedData:
    benchmark_config = make_benchmark_config(config)
    masks = make_fold_masks(df, folds, benchmark_config, fold_id)
    train = df.loc[masks.train_mask].copy()
    validation = df.loc[masks.validation_mask].copy()
    if train.empty or validation.empty:
        raise RuntimeError(f"Fold {fold_id} has empty train or validation split")
    topology = build_spatial_topology(df, masks, benchmark_config)
    if topology is None:
        raise RuntimeError("Spatial topology was not created")

    normalizer = fit_feature_normalizer(
        train.loc[:, feature_columns],
        checkpoint=checkpoint,
        use_checkpoint_normalization=config.use_checkpoint_normalization,
    )
    X_train = transform_features(train.loc[:, feature_columns], normalizer)
    X_validation = transform_features(validation.loc[:, feature_columns], normalizer)
    train_positions = topology.subset_positions(train.index)
    validation_positions = topology.subset_positions(validation.index)
    train_rows = train_positions["grid_row"].to_numpy(dtype=np.int32)
    train_cols = train_positions["grid_col"].to_numpy(dtype=np.int32)
    validation_rows = validation_positions["grid_row"].to_numpy(dtype=np.int32)
    validation_cols = validation_positions["grid_col"].to_numpy(dtype=np.int32)
    train_origins = patch_origins_for_cells(
        train_rows,
        train_cols,
        patch_size=config.patch_size,
        stride=config.train_patch_stride,
        n_rows=topology.n_rows,
        n_cols=topology.n_cols,
    )
    train_groups = build_overlap_patch_groups(
        train_rows,
        train_cols,
        origins=train_origins,
        patch_size=config.patch_size,
        stride=config.train_patch_stride,
        n_rows=topology.n_rows,
        n_cols=topology.n_cols,
    )
    train_positive_sites = extract_positive_sites(train, topology, config)
    validation_positive_sites = extract_positive_sites(validation, topology, config)
    valid_mask = make_valid_cell_mask((int(topology.n_rows), int(topology.n_cols)), validation_rows, validation_cols)
    return FoldPreparedData(
        fold_id=int(fold_id),
        masks=masks,
        topology=topology,
        train=train,
        validation=validation,
        normalizer=normalizer,
        train_features=X_train,
        validation_features=X_validation,
        all_features=np.vstack([X_train, X_validation]).astype(np.float32, copy=False),
        train_rows=train_rows,
        train_cols=train_cols,
        validation_rows=validation_rows,
        validation_cols=validation_cols,
        valid_mask=valid_mask,
        train_positive_sites=train_positive_sites,
        validation_positive_sites=validation_positive_sites,
        train_groups=train_groups,
        center_weight=make_gaussian_center_weight(config.patch_size, config.center_weight_sigma_fraction),
        coarse_train_tiles=build_regular_tile_slices(config.patch_size, config.patch_size, config.coarse_tile_grid),
        coarse_decode_tiles=build_decoding_tiles_for_shape(
            (int(topology.n_rows), int(topology.n_cols)),
            config.decoding_tile_size_cells,
            valid_mask,
        ),
    )


def build_dataset_from_prepared(prepared: FoldPreparedData, config: LocationBackboneConfig) -> DenseLocationPatchDatasetV4:
    return DenseLocationPatchDatasetV4(
        features=prepared.train_features,
        grid_rows=prepared.train_rows,
        grid_cols=prepared.train_cols,
        positive_sites=prepared.train_positive_sites,
        config=config,
        origins=prepared.train_groups.origins,
        groups=prepared.train_groups.groups,
    )


def validate_prepared_fold(
    *,
    model: AutoencoderBackboneLocationModelV4,
    prepared: FoldPreparedData,
    config: LocationBackboneConfig,
    device: torch.device,
    epoch_seed: int,
) -> tuple[dict[str, float], dict[str, Any], np.ndarray, pd.DataFrame]:
    validation_outputs = predict_validation_stitched_v4(
        model,
        all_features=prepared.all_features,
        all_rows=np.concatenate([prepared.train_rows, prepared.validation_rows]).astype(np.int32, copy=False),
        all_cols=np.concatenate([prepared.train_cols, prepared.validation_cols]).astype(np.int32, copy=False),
        validation_rows=prepared.validation_rows,
        validation_cols=prepared.validation_cols,
        topology=prepared.topology,
        config=config,
        center_weight=prepared.center_weight,
        val_positive_sites=prepared.validation_positive_sites,
        valid_mask=prepared.valid_mask,
        device=device,
    )
    validation_logits = validation_outputs["validation_logits"]
    validation_probability = validation_outputs["validation_prob"]
    validation_metrics = evaluate_location_predictions(
        prepared.validation,
        location_probability=validation_probability,
        config=config,
    )
    candidates, decode_debug = decode_candidates_with_density_budgets(
        dense_prob=validation_outputs["dense_prob"],
        dense_offsets=validation_outputs["dense_offsets"],
        dense_density=validation_outputs["dense_density"],
        valid_mask=prepared.valid_mask,
        config=config,
        decode_tiles=prepared.coarse_decode_tiles,
        rng=np.random.default_rng(epoch_seed),
    )
    site_metrics = evaluate_site_metrics(
        candidates,
        prepared.validation_positive_sites,
        config,
        validation_outputs["patch_preds"],
        validation_outputs["patch_trues"],
        predicted_density_mass=validation_outputs["predicted_density_mass"],
        valid_mask=prepared.valid_mask,
        dense_density=validation_outputs["dense_density"],
        decode_tiles=prepared.coarse_decode_tiles,
    )
    validation_metrics.update(decode_debug)
    validation_metrics.update(site_metrics)
    pred_frame = make_prediction_frame(
        validation=prepared.validation,
        fold_id=prepared.fold_id,
        logits=validation_logits,
        probability=validation_probability,
    )
    return validation_metrics, validation_outputs, candidates, pred_frame


def train_one_fold(
    *,
    df: pd.DataFrame,
    folds: pd.DataFrame,
    feature_columns: tuple[str, ...],
    checkpoint: dict[str, Any] | None,
    config: LocationBackboneConfig,
    fold_id: int,
    device: torch.device,
    run_dir: Path,
) -> FoldTrainingResult:
    fold_dir = run_dir / f"fold_{fold_id}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    set_random_seed(config.random_seed + fold_id * 1009)
    benchmark_config = make_benchmark_config(config)
    masks = make_fold_masks(df, folds, benchmark_config, fold_id)
    train = df.loc[masks.train_mask].copy()
    validation = df.loc[masks.validation_mask].copy()
    if train.empty or validation.empty:
        raise RuntimeError(f"Fold {fold_id} has empty train or validation split")
    topology = build_spatial_topology(df, masks, benchmark_config)
    if topology is None:
        raise RuntimeError("Spatial topology was not created")

    normalizer = fit_feature_normalizer(
        train.loc[:, feature_columns],
        checkpoint=checkpoint,
        use_checkpoint_normalization=config.use_checkpoint_normalization,
    )
    X_train = transform_features(train.loc[:, feature_columns], normalizer)
    X_validation = transform_features(validation.loc[:, feature_columns], normalizer)
    train_positions = topology.subset_positions(train.index)
    validation_positions = topology.subset_positions(validation.index)
    train_rows = train_positions["grid_row"].to_numpy(dtype=np.int32)
    train_cols = train_positions["grid_col"].to_numpy(dtype=np.int32)
    validation_rows = validation_positions["grid_row"].to_numpy(dtype=np.int32)
    validation_cols = validation_positions["grid_col"].to_numpy(dtype=np.int32)
    y_train = train["herd_type_label"].ne(NEGATIVE_LABEL).to_numpy(dtype=np.float32)

    train_origins = patch_origins_for_cells(
        train_rows,
        train_cols,
        patch_size=config.patch_size,
        stride=config.train_patch_stride,
        n_rows=topology.n_rows,
        n_cols=topology.n_cols,
    )
    train_groups = build_overlap_patch_groups(
        train_rows,
        train_cols,
        origins=train_origins,
        patch_size=config.patch_size,
        stride=config.train_patch_stride,
        n_rows=topology.n_rows,
        n_cols=topology.n_cols,
    )
    train_positive_sites = extract_positive_sites(train, topology, config)
    val_positive_sites = extract_positive_sites(validation, topology, config)
    valid_mask = make_valid_cell_mask((int(topology.n_rows), int(topology.n_cols)), validation_rows, validation_cols)
    decode_tiles = build_decoding_tiles_for_shape(
        (int(topology.n_rows), int(topology.n_cols)),
        config.decoding_tile_size_cells,
        valid_mask,
    )
    y_validation = validation["herd_type_label"].ne(NEGATIVE_LABEL).to_numpy(dtype=np.float32)
    dataset = DenseLocationPatchDatasetV4(
        features=X_train,
        grid_rows=train_rows,
        grid_cols=train_cols,
        positive_sites=train_positive_sites,
        config=config,
        origins=train_groups.origins,
        groups=train_groups.groups,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"Fold {fold_id} produced no training patches")

    model_kwargs = model_kwargs_from_config(config, feature_channels=len(feature_columns), checkpoint=checkpoint)
    model = AutoencoderBackboneLocationModelV4(**model_kwargs).to(device)
    pretrained_metadata = {"loaded": False, "checkpoint_path": None}
    if checkpoint is not None and config.pretrained_checkpoint is not None:
        pretrained_metadata = load_pretrained_encoder(
            model,
            checkpoint,
            checkpoint_path=config.pretrained_checkpoint,
        )
        LOGGER.info("Fold %s loaded pretrained encoder from %s", fold_id, config.pretrained_checkpoint)

    loader = make_training_loader(dataset, config=config, fold_id=fold_id, device=device)
    use_amp = bool(config.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    center_weight_np = make_gaussian_center_weight(config.patch_size, config.center_weight_sigma_fraction)
    center_weight = torch.from_numpy(center_weight_np).to(device)

    start_epoch = 1
    best_epoch = -1
    best_validation_score = -math.inf
    best_validation_ap = -math.inf
    best_validation_loss = math.inf
    best_metrics: dict[str, float] | None = None
    best_predictions: pd.DataFrame | None = None
    history: list[dict[str, float]] = []
    resume_path = resolve_resume_path(config.resume_from, fold_id)
    if resume_path is not None and resume_path.exists():
        resume_state = load_trusted_checkpoint(resume_path, map_location=device)
        if tuple(resume_state.get("feature_columns", ())) != tuple(feature_columns):
            raise ValueError(f"Resume checkpoint feature columns do not match fold features: {resume_path}")
        model.load_state_dict(resume_state["model_state_dict"], strict=True)
        start_epoch = int(resume_state.get("epoch", 0)) + 1
        best_epoch = int(resume_state.get("best_epoch", -1))
        best_validation_score = float(resume_state.get("best_validation_score", -math.inf))
        best_validation_ap = float(resume_state.get("best_validation_ap", -math.inf))
        best_validation_loss = float(resume_state.get("best_validation_loss", math.inf))
        history = list(resume_state.get("history", []))
        LOGGER.info(
            "Fold %s resumed model weights from %s at epoch %s; optimizer is rebuilt for the active freeze stage",
            fold_id,
            resume_path,
            start_epoch,
        )

    all_features = np.vstack([X_train, X_validation]).astype(np.float32, copy=False)
    all_rows = np.concatenate([train_rows, validation_rows]).astype(np.int32, copy=False)
    all_cols = np.concatenate([train_cols, validation_cols]).astype(np.int32, copy=False)
    positive_patch_count = int(dataset.positive_flags.sum())
    center_positive_patch_count = int(dataset.center_positive_flags.sum())
    context_positive_patch_count = int(dataset.context_positive_flags.sum())
    general_negative_patch_count = int(dataset.general_negative_flags.sum())
    LOGGER.info(
        (
            "Fold %s dense location training: train_rows=%s val_rows=%s positives=%s/%s "
            "features=%s patches=%s positive_patches=%s patch_size=%s train_stride=%s "
            "inference_stride=%s sampler=%s buckets(center/context/negative)=%s/%s/%s "
            "device=%s epochs=%s batch_size=%s pretrained=%s norm=%s"
        ),
        fold_id,
        len(train),
        len(validation),
        int(y_train.sum()),
        int(y_validation.sum()),
        len(feature_columns),
        len(dataset),
        positive_patch_count,
        config.patch_size,
        config.train_patch_stride,
        config.inference_patch_stride,
        config.patch_sampling,
        center_positive_patch_count,
        context_positive_patch_count,
        general_negative_patch_count,
        device,
        config.epochs,
        config.batch_size,
        pretrained_metadata.get("loaded"),
        normalizer.source,
    )

    epochs_without_improvement = 0
    zero_decode_streak = 0
    fold_start_time = time.time()
    optimizer: torch.optim.Optimizer | None = None
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    optimizer_stage: str | None = None
    for epoch in range(start_epoch, max(1, config.epochs) + 1):
        backbone_frozen = epoch <= max(0, int(config.freeze_backbone_epochs))
        desired_stage = "decoder_only" if backbone_frozen else "joint"
        if optimizer_stage != desired_stage:
            include_encoder = not backbone_frozen
            set_backbone_frozen(model, backbone_frozen)
            optimizer = make_optimizer(model, config, include_encoder=include_encoder)
            scheduler = None
            optimizer_stage = desired_stage
            LOGGER.info(
                "Fold %s optimizer stage=%s epoch=%s lrs=%s",
                fold_id,
                optimizer_stage,
                epoch,
                optimizer_learning_rates(optimizer),
            )
        set_backbone_frozen(model, backbone_frozen)
        if optimizer is None:
            raise RuntimeError("Optimizer was not initialized")
        apply_epoch_learning_rates(
            optimizer,
            config=config,
            epoch=epoch,
            backbone_frozen=backbone_frozen,
        )
        train_metrics = run_train_epoch(
            model,
            loader,
            epoch=epoch,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            center_weight=center_weight,
            config=config,
            backbone_frozen=backbone_frozen,
        )
        validation_outputs = predict_validation_stitched_v4(
            model,
            all_features=all_features,
            all_rows=all_rows,
            all_cols=all_cols,
            validation_rows=validation_rows,
            validation_cols=validation_cols,
            topology=topology,
            config=config,
            center_weight=center_weight_np,
            val_positive_sites=val_positive_sites,
            valid_mask=valid_mask,
            device=device,
        )
        validation_logits = validation_outputs["validation_logits"]
        validation_probability = validation_outputs["validation_prob"]
        validation_metrics = evaluate_location_predictions(
            validation,
            location_probability=validation_probability,
            config=config,
        )
        cands, decode_debug = decode_candidates_with_density_budgets(
            dense_prob=validation_outputs["dense_prob"],
            dense_offsets=validation_outputs["dense_offsets"],
            dense_density=validation_outputs["dense_density"],
            valid_mask=valid_mask,
            config=config,
            decode_tiles=decode_tiles,
            rng=np.random.default_rng(config.random_seed + fold_id * 1009 + epoch),
        )
        site_metrics = evaluate_site_metrics(
            cands,
            val_positive_sites,
            config,
            validation_outputs["patch_preds"],
            validation_outputs["patch_trues"],
            predicted_density_mass=validation_outputs["predicted_density_mass"],
            valid_mask=valid_mask,
            dense_density=validation_outputs["dense_density"],
            decode_tiles=decode_tiles,
        )
        validation_metrics.update(decode_debug)
        validation_metrics.update(site_metrics)
        validation_score = float(validation_metrics.get("v4_model_selection_score", 0.0))
        validation_ap = float(validation_metrics["location_average_precision"])
        epoch_metrics: dict[str, float] = {
            "epoch": float(epoch),
            "fold_id": float(fold_id),
            "holdout_fold_id": float(fold_id),
            "backbone_frozen": float(backbone_frozen),
            "validation_ap": float(validation_metrics["location_average_precision"]),
            "val_score": float(validation_score),
            "val_ap": float(validation_ap),
            "weighted_f1_1000m": float(validation_metrics.get("weighted_f1_1000m", math.nan)),
            "weighted_f1_2000m": float(validation_metrics.get("weighted_f1_2000m", math.nan)),
            "f1_2000m": float(validation_metrics.get("site_f1_2000m", math.nan)),
            "dist_med": float(validation_metrics.get("site_nearest_dist_median", math.nan)),
            "pred_density_mass": float(validation_metrics.get("predicted_density_mass", math.nan)),
            "decoded_count": float(validation_metrics.get("decoded_candidate_count", math.nan)),
            "true_count": float(validation_metrics.get("actual_positive_cell_count", math.nan)),
            "count_calib": float(validation_metrics.get("density_count_calibration_ratio", math.nan)),
            "optimizer_stage": optimizer_stage,
            **train_metrics,
            **optimizer_learning_rates(optimizer),
            **validation_metrics,
        }
        history.append(epoch_metrics)
        decoded_candidate_count = int(validation_metrics.get("decoded_candidate_count", 0.0))
        zero_decode_streak = zero_decode_streak + 1 if decoded_candidate_count == 0 else 0

        improved = is_validation_improved(
            validation_score=validation_score,
            validation_loss=-validation_score,
            best_validation_score=best_validation_score,
            best_validation_loss=best_validation_loss,
        )
        if improved:
            best_epoch = epoch
            best_validation_score = validation_score
            best_validation_ap = validation_ap
            best_validation_loss = -validation_score
            epochs_without_improvement = 0
            best_metrics = dict(validation_metrics)
            best_predictions = make_prediction_frame(
                validation=validation,
                fold_id=fold_id,
                logits=validation_logits,
                probability=validation_probability,
            )
            if config.save_validation_artifacts:
                save_validation_artifacts(
                    fold_dir,
                    dense_prob=validation_outputs["dense_prob"],
                    dense_density=validation_outputs["dense_density"],
                    valid_mask=valid_mask,
                    candidates=cands,
                    positives=val_positive_sites,
                    grid_resolution_m=config.grid_resolution_m,
                    match_radius_m=2000.0,
                    top_n=500,
                )
            save_supervised_checkpoint(
                fold_dir / "best_by_validation_score.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                optimizer_stage=optimizer_stage,
                config=config,
                feature_columns=feature_columns,
                normalizer=normalizer,
                fold_id=fold_id,
                epoch=epoch,
                best_epoch=best_epoch,
                best_validation_score=best_validation_score,
                best_validation_ap=best_validation_ap,
                best_validation_loss=best_validation_loss,
                history=history,
                metrics=validation_metrics,
                pretrained_metadata=pretrained_metadata,
                topology=topology,
                masks_metadata={
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    "buffer_excluded_rows": int(masks.buffer_excluded_mask.sum()),
                },
            )
        else:
            epochs_without_improvement += 1

        save_supervised_checkpoint(
            fold_dir / "latest_checkpoint.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            optimizer_stage=optimizer_stage,
            config=config,
            feature_columns=feature_columns,
            normalizer=normalizer,
            fold_id=fold_id,
            epoch=epoch,
            best_epoch=best_epoch,
            best_validation_score=best_validation_score,
            best_validation_ap=best_validation_ap,
            best_validation_loss=best_validation_loss,
            history=history,
            metrics=validation_metrics,
            pretrained_metadata=pretrained_metadata,
            topology=topology,
            masks_metadata={
                "train_rows": len(train),
                "validation_rows": len(validation),
                "buffer_excluded_rows": int(masks.buffer_excluded_mask.sum()),
            },
        )
        if config.save_epoch_checkpoints:
            save_supervised_checkpoint(
                fold_dir / f"epoch_{epoch:03d}.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                optimizer_stage=optimizer_stage,
                config=config,
                feature_columns=feature_columns,
                normalizer=normalizer,
                fold_id=fold_id,
                epoch=epoch,
                best_epoch=best_epoch,
                best_validation_score=best_validation_score,
                best_validation_ap=best_validation_ap,
                best_validation_loss=best_validation_loss,
                history=history,
                metrics=validation_metrics,
                pretrained_metadata=pretrained_metadata,
                topology=topology,
                masks_metadata={
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    "buffer_excluded_rows": int(masks.buffer_excluded_mask.sum()),
                },
            )
        save_fold_training_artifacts(
            fold_dir,
            history=history,
            best_epoch=best_epoch,
            best_validation_score=best_validation_score,
            best_validation_ap=best_validation_ap,
            best_validation_loss=best_validation_loss,
        )

        if config.log_every > 0 and epoch % config.log_every == 0:
            log_epoch_summary(
                epoch=epoch,
                holdout_fold=fold_id,
                stage=optimizer_stage,
                frozen=backbone_frozen,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                learning_rates=optimizer_learning_rates(optimizer),
            )
            emit_epoch_warnings(
                epoch=epoch,
                holdout_fold=fold_id,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                config=config,
                zero_decode_streak=zero_decode_streak,
            )
        if epochs_without_improvement >= max(1, int(config.early_stopping_patience)):
            LOGGER.info(
                "Fold %s early stopping after epoch %s; best epoch=%s best_score=%s",
                fold_id,
                epoch,
                best_epoch,
                best_validation_score,
            )
            break

    if best_metrics is None:
        validation_outputs = predict_validation_stitched_v4(
            model,
            all_features=all_features,
            all_rows=all_rows,
            all_cols=all_cols,
            validation_rows=validation_rows,
            validation_cols=validation_cols,
            topology=topology,
            config=config,
            center_weight=center_weight_np,
            val_positive_sites=val_positive_sites,
            valid_mask=valid_mask,
            device=device,
        )
        validation_logits = validation_outputs["validation_logits"]
        validation_probability = validation_outputs["validation_prob"]
        best_metrics = evaluate_location_predictions(
            validation,
            location_probability=validation_probability,
            config=config,
        )
        cands, decode_debug = decode_candidates_with_density_budgets(
            dense_prob=validation_outputs["dense_prob"],
            dense_offsets=validation_outputs["dense_offsets"],
            dense_density=validation_outputs["dense_density"],
            valid_mask=valid_mask,
            config=config,
            decode_tiles=decode_tiles,
            rng=np.random.default_rng(config.random_seed + fold_id * 1009 + start_epoch),
        )
        site_metrics = evaluate_site_metrics(
            cands,
            val_positive_sites,
            config,
            validation_outputs["patch_preds"],
            validation_outputs["patch_trues"],
            predicted_density_mass=validation_outputs["predicted_density_mass"],
            valid_mask=valid_mask,
            dense_density=validation_outputs["dense_density"],
            decode_tiles=decode_tiles,
        )
        best_metrics.update(decode_debug)
        best_metrics.update(site_metrics)
        best_predictions = make_prediction_frame(
            validation=validation,
            fold_id=fold_id,
            logits=validation_logits,
            probability=validation_probability,
        )
        if config.save_validation_artifacts:
            save_validation_artifacts(
                fold_dir,
                dense_prob=validation_outputs["dense_prob"],
                dense_density=validation_outputs["dense_density"],
                valid_mask=valid_mask,
                candidates=cands,
                positives=val_positive_sites,
                grid_resolution_m=config.grid_resolution_m,
                match_radius_m=2000.0,
                top_n=500,
            )

    elapsed_s = time.time() - fold_start_time
    best_metrics.update(
        {
            "fold_id": float(fold_id),
            "best_epoch": float(best_epoch),
            "best_validation_score": float(best_validation_score),
        "best_validation_ap": float(best_validation_ap),
            "best_validation_loss": float(best_validation_loss),
            "train_rows": float(len(train)),
            "validation_rows": float(len(validation)),
            "buffer_excluded_rows": float(masks.buffer_excluded_mask.sum()),
            "train_patches": float(len(dataset)),
            "positive_train_patches": float(positive_patch_count),
            "center_positive_train_patches": float(center_positive_patch_count),
            "context_positive_train_patches": float(context_positive_patch_count),
            "general_negative_train_patches": float(general_negative_patch_count),
            "elapsed_s": float(elapsed_s),
        }
    )
    write_metrics_artifacts(fold_dir, "fold_metrics", best_metrics)
    if config.save_validation_predictions and best_predictions is not None:
        write_validation_predictions(fold_dir / "validation_predictions.parquet", best_predictions)
    return FoldTrainingResult(
        fold_id=fold_id,
        metrics=best_metrics,
        history=history,
        best_epoch=best_epoch,
        best_validation_score=best_validation_score,
        best_validation_ap=best_validation_ap,
        fold_dir=fold_dir,
    )


def is_validation_improved(
    *,
    validation_score: float,
    validation_loss: float,
    best_validation_score: float,
    best_validation_loss: float,
) -> bool:
    if math.isfinite(validation_score):
        return (not math.isfinite(best_validation_score)) or validation_score > best_validation_score + 1e-12
    if not math.isfinite(best_validation_score):
        return validation_loss < best_validation_loss
    return False



def build_decoding_tiles_for_shape(
    shape: tuple[int, int],
    tile_size_cells: int,
    valid_mask: np.ndarray | None,
) -> tuple[tuple[slice, slice], ...]:
    height, width = int(shape[0]), int(shape[1])
    tile = max(1, int(tile_size_cells))
    tiles: list[tuple[slice, slice]] = []
    for r0 in range(0, height, tile):
        for c0 in range(0, width, tile):
            rs = slice(r0, min(height, r0 + tile))
            cs = slice(c0, min(width, c0 + tile))
            if valid_mask is not None and not bool(valid_mask[rs, cs].any()):
                continue
            tiles.append((rs, cs))
    return tuple(tiles)


def round_density_budget(value: float, mode: str, *, rng: np.random.Generator | None = None) -> int:
    value = max(0.0, float(value))
    lowered = mode.strip().lower()
    if lowered == "floor":
        return int(math.floor(value))
    if lowered == "ceil":
        return int(math.ceil(value))
    if lowered == "stochastic":
        if rng is None:
            rng = np.random.default_rng(0)
        base = math.floor(value)
        frac = value - base
        return int(base + (rng.random() < frac))
    return int(np.rint(value))


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return math.nan
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cdf = np.cumsum(sorted_weights)
    cutoff = 0.5 * float(sorted_weights.sum())
    idx = int(np.searchsorted(cdf, cutoff, side="left"))
    idx = min(idx, len(sorted_values) - 1)
    return float(sorted_values[idx])


def extract_candidate_pool(
    *,
    dense_prob: np.ndarray,
    dense_offsets: np.ndarray,
    valid_mask: np.ndarray,
    threshold: float,
    peak_window_size: int,
) -> np.ndarray:
    decode_prob = np.asarray(dense_prob, dtype=np.float32).copy()
    decode_prob[~valid_mask] = -1.0
    local_max = scipy.ndimage.maximum_filter(decode_prob, size=max(1, int(peak_window_size)))
    is_peak = (decode_prob == local_max) & (decode_prob >= float(threshold)) & valid_mask
    peak_rows, peak_cols = np.where(is_peak)
    if len(peak_rows) == 0:
        return np.zeros((0, 5), dtype=np.float32)

    candidates = np.zeros((len(peak_rows), 5), dtype=np.float32)
    candidates[:, 0] = peak_rows.astype(np.float32)
    candidates[:, 1] = peak_cols.astype(np.float32)
    candidates[:, 2] = dense_prob[peak_rows, peak_cols].astype(np.float32)
    candidates[:, 3] = candidates[:, 0] + dense_offsets[0, peak_rows, peak_cols].astype(np.float32)
    candidates[:, 4] = candidates[:, 1] + dense_offsets[1, peak_rows, peak_cols].astype(np.float32)
    return candidates


def nms_candidates(candidates: np.ndarray, min_distance_cells: float) -> np.ndarray:
    if len(candidates) == 0:
        return candidates
    ordered = candidates[np.argsort(-candidates[:, 2])]
    kept: list[np.ndarray] = []
    min_distance = float(min_distance_cells)
    for cand in ordered:
        if not kept:
            kept.append(cand)
            continue
        kept_arr = np.asarray(kept, dtype=np.float32)
        dist = np.sqrt(((kept_arr[:, :2] - cand[:2]) ** 2).sum(axis=1))
        if float(dist.min()) >= min_distance:
            kept.append(cand)
    return np.asarray(kept, dtype=np.float32)


def augment_candidates_to_budget(
    selected: np.ndarray,
    ranked_pool: np.ndarray,
    *,
    target_budget: int,
    min_distance_cells: float,
) -> np.ndarray:
    """Try to fill a global density budget while still respecting final NMS."""

    if target_budget <= 0:
        return np.zeros((0, ranked_pool.shape[1] if ranked_pool.ndim == 2 else 6), dtype=np.float32)
    if len(selected) >= target_budget:
        return selected[np.argsort(-selected[:, 2])][:target_budget]

    kept: list[np.ndarray] = [row.copy() for row in np.asarray(selected, dtype=np.float32)]
    for cand in ranked_pool[np.argsort(-ranked_pool[:, 2])]:
        if len(kept) >= target_budget:
            break
        if not kept:
            kept.append(cand.copy())
            continue
        kept_arr = np.asarray(kept, dtype=np.float32)
        # Avoid exact duplicates and keep the same min-distance rule as final NMS.
        if np.any(np.all(np.isclose(kept_arr[:, :2], cand[:2], atol=1e-4), axis=1)):
            continue
        dist = np.sqrt(((kept_arr[:, :2] - cand[:2]) ** 2).sum(axis=1))
        if float(dist.min()) >= float(min_distance_cells):
            kept.append(cand.copy())
    return np.asarray(kept, dtype=np.float32)


def decode_candidates_with_density_budgets(
    *,
    dense_prob: np.ndarray,
    dense_offsets: np.ndarray,
    dense_density: np.ndarray,
    valid_mask: np.ndarray,
    config: LocationBackboneConfig,
    decode_tiles: tuple[tuple[slice, slice], ...] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Decode peaks by letting density decide how many survive per tile.

    Heatmap remains responsible for which local maxima enter the candidate pool.
    Density only budgets how many of those candidates are allowed to survive in
    each decoding tile. Offsets then control where the surviving coordinates land.
    """

    smoothed_prob = masked_gaussian_smooth(
        dense_prob,
        valid_mask,
        sigma_cells=config.candidate_pool_smoothing_sigma_cells,
    )
    raw_candidates = extract_candidate_pool(
        dense_prob=smoothed_prob,
        dense_offsets=dense_offsets,
        valid_mask=valid_mask,
        threshold=config.candidate_floor_threshold,
        peak_window_size=config.candidate_peak_window_size,
    )
    if len(raw_candidates) == 0:
        return np.zeros((0, 6), dtype=np.float32), {
            "raw_candidate_count_before_mask": 0.0,
            "candidate_count_after_mask": 0.0,
            "density_budget_total": float(np.rint(dense_density[valid_mask].sum())),
            "decoded_count_after_tile_budget": 0.0,
        }

    refined = np.column_stack([
        raw_candidates[:, 3],
        raw_candidates[:, 4],
        raw_candidates[:, 2],
        raw_candidates[:, 2],
        np.zeros(len(raw_candidates), dtype=np.float32),
        np.zeros(len(raw_candidates), dtype=np.float32),
    ]).astype(np.float32, copy=False)
    refined = filter_candidates_to_valid_mask(refined, valid_mask)

    if len(refined) == 0:
        return np.zeros((0, 6), dtype=np.float32), {
            "raw_candidate_count_before_mask": float(len(raw_candidates)),
            "candidate_count_after_mask": 0.0,
            "density_budget_total": float(np.rint(dense_density[valid_mask].sum())),
            "decoded_count_after_tile_budget": 0.0,
        }

    support_radius = max(1, int(config.decode_local_density_window_cells) // 2)
    for idx in range(len(refined)):
        rr = int(np.rint(refined[idx, 0]))
        cc = int(np.rint(refined[idx, 1]))
        r0 = max(0, rr - support_radius)
        r1 = min(valid_mask.shape[0], rr + support_radius + 1)
        c0 = max(0, cc - support_radius)
        c1 = min(valid_mask.shape[1], cc + support_radius + 1)
        local_mask = valid_mask[r0:r1, c0:c1]
        local_density = dense_density[r0:r1, c0:c1]
        refined[idx, 4] = float(local_density[local_mask].sum()) if local_mask.any() else 0.0
        refined[idx, 2] = float(refined[idx, 3] * math.sqrt(refined[idx, 4] + 1e-6))

    if decode_tiles is None:
        decode_tiles = build_decoding_tiles_for_shape(
            valid_mask.shape,
            config.decoding_tile_size_cells,
            valid_mask,
        )

    kept_by_budget: list[np.ndarray] = []
    density_budget_total = 0
    for rs, cs in decode_tiles:
        tile_mask = valid_mask[rs, cs]
        if not bool(tile_mask.any()):
            continue
        tile_mass = float(dense_density[rs, cs][tile_mask].sum())
        tile_budget = round_density_budget(tile_mass, config.decoding_budget_rounding, rng=rng)
        density_budget_total += tile_budget
        if tile_budget <= 0:
            continue
        rr = refined[:, 0]
        cc = refined[:, 1]
        in_tile = (
            (rr >= rs.start)
            & (rr < rs.stop)
            & (cc >= cs.start)
            & (cc < cs.stop)
        )
        if not bool(in_tile.any()):
            continue
        tile_candidates = refined[in_tile].copy()
        tile_candidates[:, 5] = float(tile_budget)
        tile_candidates = tile_candidates[np.argsort(-tile_candidates[:, 2])]
        kept_by_budget.append(tile_candidates[:tile_budget])

    if kept_by_budget:
        candidates = np.concatenate(kept_by_budget, axis=0)
    else:
        candidates = np.zeros((0, 6), dtype=np.float32)

    candidates = nms_candidates(candidates, config.candidate_final_min_distance_cells)

    global_budget_value = round_density_budget(
        float(dense_density[valid_mask].sum()),
        config.decoding_budget_rounding,
        rng=rng,
    )
    if config.decode_global_reconcile_to_density_mass:
        global_budget = global_budget_value
        global_budget = max(0, global_budget + int(config.decode_global_reconcile_slack))
        if len(candidates) > global_budget:
            candidates = candidates[np.argsort(-candidates[:, 2])][:global_budget]
        elif len(candidates) < global_budget and len(refined) > 0:
            candidates = augment_candidates_to_budget(
                candidates,
                refined,
                target_budget=global_budget,
                min_distance_cells=config.candidate_final_min_distance_cells,
            )

    debug = {
        "raw_candidate_count_before_mask": float(len(raw_candidates)),
        "candidate_count_after_mask": float(len(refined)),
        "density_budget_total": float(density_budget_total),
        "decoded_count_after_tile_budget": float(len(candidates)),
        "global_density_budget": float(global_budget_value),
    }
    return candidates.astype(np.float32, copy=False), debug


def evaluate_site_metrics(
    candidates: np.ndarray,
    val_positive_sites: np.ndarray,
    config: LocationBackboneConfig,
    patch_preds: np.ndarray,
    patch_trues: np.ndarray,
    *,
    predicted_density_mass: float,
    valid_mask: np.ndarray,
    dense_density: np.ndarray,
    decode_tiles: tuple[tuple[slice, slice], ...],
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if len(patch_preds) > 0:
        err = patch_preds - patch_trues
        metrics["patch_count_mae"] = float(np.abs(err).mean())
        metrics["patch_count_rmse"] = float(np.sqrt((err**2).mean()))
        if np.std(patch_preds) > 0 and np.std(patch_trues) > 0:
            metrics["patch_count_corr"] = float(np.corrcoef(patch_preds, patch_trues)[0, 1])
        else:
            metrics["patch_count_corr"] = float('nan')
    else:
        metrics["patch_count_mae"] = float("nan")
        metrics["patch_count_rmse"] = float("nan")
        metrics["patch_count_corr"] = float("nan")

    true_count = len(val_positive_sites)
    decoded_count = len(candidates)
    metrics["predicted_density_mass"] = float(predicted_density_mass)
    metrics["decoded_candidate_count"] = float(decoded_count)
    metrics["actual_positive_cell_count"] = float(true_count)
    metrics["density_count_calibration_ratio"] = float(predicted_density_mass / max(true_count, 1))
    metrics["decoded_count_calibration_ratio"] = float(decoded_count / max(true_count, 1))
    metrics["val_predicted_count"] = float(decoded_count)
    metrics["val_actual_count"] = float(true_count)
    metrics["val_count_abs_error"] = float(abs(decoded_count - true_count))
    metrics["val_count_rel_error"] = float(metrics["val_count_abs_error"] / max(1, true_count))
    metrics["val_count_calib_ratio"] = float(metrics["decoded_count_calibration_ratio"])

    tile_true_counts: list[float] = []
    tile_pred_masses: list[float] = []
    for rs, cs in decode_tiles:
        tile_mask = valid_mask[rs, cs]
        tile_pred_masses.append(float(dense_density[rs, cs][tile_mask].sum()) if tile_mask.any() else 0.0)
        if true_count:
            in_tile = (
                (val_positive_sites[:, 0] >= rs.start)
                & (val_positive_sites[:, 0] < rs.stop)
                & (val_positive_sites[:, 1] >= cs.start)
                & (val_positive_sites[:, 1] < cs.stop)
            )
            tile_true_counts.append(float(in_tile.sum()))
        else:
            tile_true_counts.append(0.0)
    if tile_true_counts:
        tile_err = np.abs(np.asarray(tile_pred_masses) - np.asarray(tile_true_counts))
        metrics["coarse_tile_count_mae"] = float(tile_err.mean())
    else:
        metrics["coarse_tile_count_mae"] = float("nan")

    if len(val_positive_sites) > 0 and len(candidates) > 0:
        true_rc = val_positive_sites[:, :2]
        cand_rc = candidates[:, :2]
        dist_matrix = cdist(true_rc, cand_rc, metric="euclidean")
        dist_m = dist_matrix * config.grid_resolution_m
        min_dists = dist_m.min(axis=1)
        metrics["site_nearest_dist_mean"] = float(min_dists.mean())
        metrics["site_nearest_dist_median"] = float(np.median(min_dists))
        metrics["site_nearest_dist_p90"] = float(np.percentile(min_dists, 90))

        site_weights = val_positive_sites[:, 2].astype(np.float64)
        site_sizes = val_positive_sites[:, 3].astype(np.float64)
        metrics["weighted_site_nearest_dist_median"] = weighted_median(min_dists.astype(np.float64), site_weights)

        for r in config.validation_match_radii_m:
            cost = dist_m.copy()
            cost[cost > r] = 1e9
            row_ind, col_ind = linear_sum_assignment(cost)
            valid_matches = cost[row_ind, col_ind] <= r
            matched_rows = row_ind[valid_matches]
            matched_cols = col_ind[valid_matches]
            num_matches = float(valid_matches.sum())

            recall = float(num_matches / len(true_rc))
            precision = float(num_matches / len(cand_rc))
            f1 = float(2 * precision * recall / max(1e-6, precision + recall))
            metrics[f"site_recall_{r}m"] = recall
            metrics[f"site_precision_{r}m"] = precision
            metrics[f"site_f1_{r}m"] = f1
            matched_true_mask = np.zeros(len(true_rc), dtype=bool)
            matched_true_mask[matched_rows] = True
            matched_weight = float(site_weights[matched_rows].sum()) if len(matched_rows) else 0.0
            weighted_recall = float(matched_weight / max(1e-6, site_weights.sum()))
            # Weighting is applied on the true-site side only so larger farms
            # matter more without mixing weighted matches with unweighted false
            # positives inside a pseudo-precision denominator.
            weighted_precision = precision
            weighted_f1 = float(
                2.0 * weighted_precision * weighted_recall / max(1e-6, weighted_precision + weighted_recall)
            )
            metrics[f"weighted_recall_{r}m"] = weighted_recall
            metrics[f"weighted_precision_{r}m"] = weighted_precision
            metrics[f"weighted_f1_{r}m"] = weighted_f1

            for bucket in ("small", "medium", "large", "huge"):
                bucket_mask = np.asarray(
                    [size_bucket_name(float(size_value), config) == bucket for size_value in site_sizes],
                    dtype=bool,
                )
                n_bucket = int(bucket_mask.sum())
                if n_bucket == 0:
                    metrics[f"{bucket}_site_recall_{r}m"] = float("nan")
                    metrics[f"{bucket}_site_f1_{r}m"] = float("nan")
                    continue
                bucket_true_idx = np.flatnonzero(bucket_mask)
                bucket_cost = dist_m[bucket_true_idx]
                bucket_work = bucket_cost.copy()
                bucket_work[bucket_work > r] = 1e9
                b_row, b_col = linear_sum_assignment(bucket_work)
                b_valid = bucket_work[b_row, b_col] <= r
                bucket_matches = int(b_valid.sum())
                bucket_recall = float(bucket_matches / n_bucket)
                bucket_precision = float(bucket_matches / max(1, len(cand_rc)))
                bucket_f1 = float(
                    2.0 * bucket_precision * bucket_recall / max(1e-6, bucket_precision + bucket_recall)
                )
                metrics[f"{bucket}_site_recall_{r}m"] = bucket_recall
                metrics[f"{bucket}_site_f1_{r}m"] = bucket_f1
    else:
        metrics["site_nearest_dist_mean"] = float("nan")
        metrics["site_nearest_dist_median"] = float("nan")
        metrics["site_nearest_dist_p90"] = float("nan")
        metrics["weighted_site_nearest_dist_median"] = float("nan")
        for r in config.validation_match_radii_m:
            metrics[f"site_recall_{r}m"] = float("nan")
            metrics[f"site_precision_{r}m"] = float("nan")
            metrics[f"site_f1_{r}m"] = float("nan")
            metrics[f"weighted_recall_{r}m"] = float("nan")
            metrics[f"weighted_precision_{r}m"] = float("nan")
            metrics[f"weighted_f1_{r}m"] = float("nan")
            for bucket in ("small", "medium", "large", "huge"):
                metrics[f"{bucket}_site_recall_{r}m"] = float("nan")
                metrics[f"{bucket}_site_f1_{r}m"] = float("nan")

    weighted_f1_1000 = metrics.get("weighted_f1_1000m", 0.0)
    weighted_f1_2000 = metrics.get("weighted_f1_2000m", 0.0)
    weighted_median_distance = metrics.get("weighted_site_nearest_dist_median", math.inf)
    density_ratio_term = math.exp(
        -abs(
            math.log(
                (float(predicted_density_mass) + 1e-6)
                / (float(len(val_positive_sites)) + 1e-6)
            )
        )
    )
    tile_mae = metrics.get("coarse_tile_count_mae", math.inf)
    metrics["v4_model_selection_score"] = (
        0.35 * (0.0 if math.isnan(weighted_f1_1000) else weighted_f1_1000)
        + 0.20 * (0.0 if math.isnan(weighted_f1_2000) else weighted_f1_2000)
        + 0.20 * math.exp(-(0.0 if math.isnan(weighted_median_distance) else weighted_median_distance) / 1000.0)
        + 0.15 * density_ratio_term
        + 0.10 * math.exp(-(0.0 if math.isnan(tile_mae) else tile_mae) / max(config.model_selection_tile_mae_scale, 1e-6))
    )
    return metrics


def make_prediction_frame(
    *,
    validation: pd.DataFrame,
    fold_id: int,
    logits: np.ndarray,
    probability: np.ndarray,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_id": validation.index.to_numpy(),
            "fold_id": int(fold_id),
            "location_logit": logits.astype(np.float32, copy=False),
            "location_probability": probability.astype(np.float32, copy=False),
            "ground_truth_location": validation["herd_type_label"].ne(NEGATIVE_LABEL).to_numpy(dtype=np.int8),
        }
    )


def write_validation_predictions(path: Path, predictions: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        predictions.to_parquet(temporary_path, index=False)
        temporary_path.replace(path)
    except Exception as exc:
        LOGGER.warning("Could not write parquet predictions to %s: %s; writing CSV fallback", path, exc)
        if temporary_path.exists():
            temporary_path.unlink()
        predictions.to_csv(path.with_suffix(".csv"), index=False)


def one_to_one_matches(
    *,
    candidates: np.ndarray,
    positives: np.ndarray,
    grid_resolution_m: float,
    radius_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(candidates) == 0 or len(positives) == 0:
        return (
            np.zeros((0, 2), dtype=np.int64),
            np.arange(len(candidates), dtype=np.int64),
            np.arange(len(positives), dtype=np.int64),
        )
    cand_rc = candidates[:, :2].astype(np.float64)
    true_rc = positives[:, :2].astype(np.float64)
    dist_m = cdist(cand_rc, true_rc, metric="euclidean") * float(grid_resolution_m)
    cost = dist_m.copy()
    cost[cost > radius_m] = 1e12
    row_ind, col_ind = linear_sum_assignment(cost)
    valid = cost[row_ind, col_ind] <= radius_m
    if valid.any():
        pairs = np.column_stack([row_ind[valid], col_ind[valid]]).astype(np.int64)
    else:
        pairs = np.zeros((0, 2), dtype=np.int64)
    matched_pred = pairs[:, 0] if len(pairs) else np.asarray([], dtype=np.int64)
    matched_true = pairs[:, 1] if len(pairs) else np.asarray([], dtype=np.int64)
    unmatched_pred = np.setdiff1d(np.arange(len(candidates), dtype=np.int64), matched_pred, assume_unique=False)
    unmatched_true = np.setdiff1d(np.arange(len(positives), dtype=np.int64), matched_true, assume_unique=False)
    return pairs, unmatched_pred, unmatched_true


def _scatter_xy(ax: Any, rows: np.ndarray, cols: np.ndarray, grid_resolution_m: float, **kwargs: Any) -> None:
    ax.scatter(
        cols.astype(np.float64) * float(grid_resolution_m) / 1000.0,
        rows.astype(np.float64) * float(grid_resolution_m) / 1000.0,
        **kwargs,
    )


def save_plot_heatmap(
    out_path: Path,
    *,
    dense_map: np.ndarray,
    valid_mask: np.ndarray,
    grid_resolution_m: float,
    title: str,
    colorbar_label: str,
) -> None:
    if not MATPLOTLIB_AVAILABLE:
        return
    masked = np.full_like(dense_map, np.nan, dtype=np.float32)
    masked[valid_mask] = dense_map[valid_mask]
    fig, ax = plt.subplots(figsize=(10, 10))
    extent = (
        0.0,
        dense_map.shape[1] * float(grid_resolution_m) / 1000.0,
        0.0,
        dense_map.shape[0] * float(grid_resolution_m) / 1000.0,
    )
    im = ax.imshow(masked, origin="lower", cmap="viridis", extent=extent, interpolation="nearest")
    fig.colorbar(im, ax=ax, label=colorbar_label)
    ax.set_title(title)
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_plot_points_only(
    out_path: Path,
    *,
    rows: np.ndarray,
    cols: np.ndarray,
    grid_resolution_m: float,
    title: str,
    label: str,
    color: str,
    marker: str,
    size: float,
) -> None:
    if not MATPLOTLIB_AVAILABLE:
        return
    fig, ax = plt.subplots(figsize=(10, 10))
    if len(rows):
        _scatter_xy(ax, rows, cols, grid_resolution_m, s=size, alpha=0.7, marker=marker, c=color, label=label)
    ax.set_title(title)
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_aspect("equal", adjustable="box")
    if len(rows):
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_plot_overlay(
    out_path: Path,
    *,
    pred_rows: np.ndarray,
    pred_cols: np.ndarray,
    true_rows: np.ndarray,
    true_cols: np.ndarray,
    grid_resolution_m: float,
    title: str,
) -> None:
    if not MATPLOTLIB_AVAILABLE:
        return
    fig, ax = plt.subplots(figsize=(10, 10))
    if len(true_rows):
        _scatter_xy(ax, true_rows, true_cols, grid_resolution_m, s=9.0, alpha=0.5, marker="o", c="tab:blue", label="Actual")
    if len(pred_rows):
        _scatter_xy(ax, pred_rows, pred_cols, grid_resolution_m, s=20.0, alpha=0.7, marker="x", c="tab:red", label="Predicted")
    ax.set_title(title)
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_aspect("equal", adjustable="box")
    if len(true_rows) or len(pred_rows):
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_plot_matched_unmatched(
    out_path: Path,
    *,
    candidates: np.ndarray,
    positives: np.ndarray,
    pair_indices: np.ndarray,
    unmatched_pred: np.ndarray,
    unmatched_true: np.ndarray,
    grid_resolution_m: float,
    match_radius_m: float,
) -> None:
    if not MATPLOTLIB_AVAILABLE:
        return
    fig, ax = plt.subplots(figsize=(10, 10))
    if len(pair_indices):
        matched_pred = candidates[pair_indices[:, 0], :2]
        _scatter_xy(ax, matched_pred[:, 0], matched_pred[:, 1], grid_resolution_m, s=20.0, alpha=0.8, marker="x", c="tab:green", label="Matched predictions")
    if len(unmatched_pred):
        local = candidates[unmatched_pred, :2]
        _scatter_xy(ax, local[:, 0], local[:, 1], grid_resolution_m, s=18.0, alpha=0.8, marker="x", c="tab:red", label="Unmatched predictions")
    if len(unmatched_true):
        local = positives[unmatched_true, :2]
        _scatter_xy(ax, local[:, 0], local[:, 1], grid_resolution_m, s=10.0, alpha=0.6, marker="o", c="tab:blue", label="Unmatched actual")
    ax.set_title(f"Matched vs unmatched (radius={match_radius_m:.0f} m)")
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_aspect("equal", adjustable="box")
    if len(pair_indices) or len(unmatched_pred) or len(unmatched_true):
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_plot_top_peaks(
    out_path: Path,
    *,
    candidates: np.ndarray,
    positives: np.ndarray,
    grid_resolution_m: float,
    top_n: int,
) -> None:
    if not MATPLOTLIB_AVAILABLE:
        return
    ordered = candidates[np.argsort(-candidates[:, 2])][:max(1, int(top_n))] if len(candidates) else candidates
    fig, ax = plt.subplots(figsize=(10, 10))
    if len(positives):
        _scatter_xy(ax, positives[:, 0], positives[:, 1], grid_resolution_m, s=8.0, alpha=0.4, marker="o", c="tab:blue", label="Actual")
    if len(ordered):
        _scatter_xy(ax, ordered[:, 0], ordered[:, 1], grid_resolution_m, s=20.0, alpha=0.8, marker="x", c="tab:orange", label="Top decoded peaks")
    ax.set_title(f"Top {max(1, int(top_n))} decoded peaks vs actual")
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_aspect("equal", adjustable="box")
    if len(positives) or len(ordered):
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_validation_artifacts(
    output_dir: Path,
    *,
    dense_prob: np.ndarray,
    dense_density: np.ndarray,
    valid_mask: np.ndarray,
    candidates: np.ndarray,
    positives: np.ndarray,
    grid_resolution_m: float,
    match_radius_m: float = 2000.0,
    top_n: int = 500,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cand_df = pd.DataFrame(
        {
            "grid_row": candidates[:, 0] if len(candidates) else np.asarray([], dtype=np.float32),
            "grid_col": candidates[:, 1] if len(candidates) else np.asarray([], dtype=np.float32),
            "score": candidates[:, 2] if len(candidates) else np.asarray([], dtype=np.float32),
            "peak_probability": candidates[:, 3] if len(candidates) else np.asarray([], dtype=np.float32),
            "local_density_support": candidates[:, 4] if len(candidates) else np.asarray([], dtype=np.float32),
            "tile_budget": candidates[:, 5] if len(candidates) else np.asarray([], dtype=np.float32),
        }
    )
    cand_df.to_csv(output_dir / "predicted_candidates.csv", index=False)
    truth_df = pd.DataFrame(
        {
            "grid_row": positives[:, 0] if len(positives) else np.asarray([], dtype=np.float32),
            "grid_col": positives[:, 1] if len(positives) else np.asarray([], dtype=np.float32),
            "site_weight": positives[:, 2] if len(positives) else np.asarray([], dtype=np.float32),
            "site_size": positives[:, 3] if len(positives) else np.asarray([], dtype=np.float32),
        }
    )
    truth_df.to_csv(output_dir / "actual_positive_cells.csv", index=False)

    pairs, unmatched_pred, unmatched_true = one_to_one_matches(
        candidates=candidates,
        positives=positives,
        grid_resolution_m=grid_resolution_m,
        radius_m=match_radius_m,
    )
    save_plot_heatmap(
        output_dir / "heldout_probability_heatmap.png",
        dense_map=dense_prob,
        valid_mask=valid_mask,
        grid_resolution_m=grid_resolution_m,
        title="Held-out probability heatmap",
        colorbar_label="Probability",
    )
    save_plot_heatmap(
        output_dir / "heldout_density_heatmap.png",
        dense_map=dense_density,
        valid_mask=valid_mask,
        grid_resolution_m=grid_resolution_m,
        title="Held-out density heatmap",
        colorbar_label="Density mass",
    )
    save_plot_points_only(
        output_dir / "heldout_actual_positive_cells.png",
        rows=positives[:, 0] if len(positives) else np.asarray([], dtype=np.float32),
        cols=positives[:, 1] if len(positives) else np.asarray([], dtype=np.float32),
        grid_resolution_m=grid_resolution_m,
        title="Held-out actual positive cells",
        label="Actual positive cells",
        color="tab:blue",
        marker="o",
        size=10.0,
    )
    save_plot_points_only(
        output_dir / "heldout_predicted_candidates.png",
        rows=candidates[:, 0] if len(candidates) else np.asarray([], dtype=np.float32),
        cols=candidates[:, 1] if len(candidates) else np.asarray([], dtype=np.float32),
        grid_resolution_m=grid_resolution_m,
        title="Held-out predicted candidates",
        label="Masked decoded candidates",
        color="tab:red",
        marker="x",
        size=20.0,
    )
    save_plot_overlay(
        output_dir / "heldout_predicted_vs_actual.png",
        pred_rows=candidates[:, 0] if len(candidates) else np.asarray([], dtype=np.float32),
        pred_cols=candidates[:, 1] if len(candidates) else np.asarray([], dtype=np.float32),
        true_rows=positives[:, 0] if len(positives) else np.asarray([], dtype=np.float32),
        true_cols=positives[:, 1] if len(positives) else np.asarray([], dtype=np.float32),
        grid_resolution_m=grid_resolution_m,
        title="Held-out predicted vs actual",
    )
    save_plot_matched_unmatched(
        output_dir / "heldout_matched_vs_unmatched.png",
        candidates=candidates,
        positives=positives,
        pair_indices=pairs,
        unmatched_pred=unmatched_pred,
        unmatched_true=unmatched_true,
        grid_resolution_m=grid_resolution_m,
        match_radius_m=match_radius_m,
    )
    save_plot_top_peaks(
        output_dir / "heldout_top_peaks_vs_actual.png",
        candidates=candidates,
        positives=positives,
        grid_resolution_m=grid_resolution_m,
        top_n=top_n,
    )


def save_fold_training_artifacts(
    fold_dir: Path,
    *,
    history: list[dict[str, float]],
    best_epoch: int,
    best_validation_score: float,
    best_validation_ap: float,
    best_validation_loss: float,
) -> None:
    payload = {
        "best_epoch": best_epoch,
        "best_validation_ap": best_validation_ap,
        "best_validation_loss": best_validation_loss,
        "history": history,
    }
    write_text_atomic(fold_dir / "training_history.json", json.dumps(to_jsonable(payload), indent=2, sort_keys=True))
    write_rows_csv(fold_dir / "training_history.csv", history)


def save_supervised_checkpoint(
    path: Path,
    *,
    model: AutoencoderBackboneLocationModelV4,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    optimizer_stage: str | None,
    config: LocationBackboneConfig,
    feature_columns: tuple[str, ...],
    normalizer: FeatureNormalizer,
    fold_id: int,
    epoch: int,
    best_epoch: int,
    best_validation_score: float,
    best_validation_ap: float,
    best_validation_loss: float,
    history: list[dict[str, float]],
    metrics: dict[str, float],
    pretrained_metadata: dict[str, Any],
    topology: SpatialTopology,
    masks_metadata: dict[str, Any],
) -> None:
    payload = {
        "format": "farmguessr_cnn_autoencode_backbone_spatial_v4",
        "model_state_dict": snapshot_model_state(model),
        "model_kwargs": dict(model.architecture_kwargs),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "config": serialize_config(config),
        "fold_id": int(fold_id),
        "epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_validation_score": float(best_validation_score),
        "best_validation_ap": float(best_validation_ap),
        "best_validation_loss": float(best_validation_loss),
        "optimizer_stage": optimizer_stage,
        "current_learning_rates": optimizer_learning_rates(optimizer),
        "decoder_stage_channels": list(config.decoder_stage_channels),
        "train_patch_stride": config.train_patch_stride,
        "inference_patch_stride": config.inference_patch_stride,
        "center_sampling_fraction": config.center_sampling_fraction,
        "center_positive_fraction": config.center_positive_fraction,
        "context_positive_fraction": config.context_positive_fraction,
        "general_negative_fraction": config.general_negative_fraction,
        "use_aux_head": config.use_aux_head,
        "aux_heatmap_weight": config.aux_heatmap_weight,
        "rotating_holdout_enabled": config.rotating_holdout_enabled,
        "joint_constant_epochs": config.joint_constant_epochs,
        "scheduler_tail": config.scheduler_tail,
        "feature_columns": list(feature_columns),
        "feature_mean": normalizer.feature_mean,
        "feature_scale": normalizer.feature_scale,
        "feature_fill_values": normalizer.fill_values,
        "normalization_source": normalizer.source,
        "metrics": metrics,
        "history": history,
        "pretrained_encoder": pretrained_metadata,
        "topology": {
            "grid_resolution_m": topology.grid_resolution_m,
            "n_rows": topology.n_rows,
            "n_cols": topology.n_cols,
        },
        "fold_metadata": masks_metadata,
        "architecture_notes": {
            "task": "grid_based_dense_location_density_budgeting",
            "backbone": "farmguessr_representation.torch_cnn_autoencoder_v5.FarmGridEncoder",
            "input_layout": "normalized_features + all-observed feature masks + observed_cell_mask",
            "effective_backbone_architecture": "v5 gated residual CNN encoder with bottleneck self-attention",
            "decoder": "compact_v3a_family_decoder_with_heatmap_offset_density_heads",
            "decoder_stage_channels": list(config.decoder_stage_channels),
            "pretrained_initialization": "encoder_only_from_autoencoder_checkpoint",
            "loss": "heatmap focal + offset huber + dense density + patch/tile mass + weak coarse consistency",
            "auxiliary_head": "40x40 decoder feature 1x1 head upsampled to patch resolution",
            "use_aux_head": config.use_aux_head,
            "why_keep_heatmap": "Heatmap stays peak-oriented so decoding can build a rich candidate pool without blurring local maxima into count mass.",
            "why_replace_scalar_count": "Density keeps counting spatially distributed so local tile budgets can decide how many peaks survive without a raw global threshold.",
            "stitching": "Overlapping patches are blended by center-weighted averaging so central predictions dominate while edges still contribute.",
            "masking": "Valid-mask filtering is enforced during smoothing, candidate extraction, offset-refined filtering, matching, metrics, model selection, and plot artifacts.",
            "decoding": "Density budgets how many candidates survive per tile; heatmap ranking decides which peaks survive; offsets decide the final coordinates.",
            "rotating_holdout_mode": "When enabled, one run rotates the held-out fold each epoch and checkpointing uses cycle-average validation metrics.",
            "freeze_backbone_epochs": config.freeze_backbone_epochs,
            "joint_constant_epochs": config.joint_constant_epochs,
            "scheduler_tail": config.scheduler_tail,
            "encoder_learning_rate": config.encoder_learning_rate,
            "decoder_head_learning_rate": config.learning_rate,
            "no_raw_coordinate_feature_channels": True,
            "ssl_losses_during_supervised_training": False,
            "supervised_location_only_model": True,
        },
    }
    atomic_torch_save(payload, path)


def snapshot_model_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def atomic_torch_save(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(output_path)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(text, encoding="utf-8")
    temporary_path.replace(path)


def write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        write_text_atomic(path, "")
        return
    keys = list(dict.fromkeys(["epoch", *sorted(key for row in rows for key in row if key != "epoch")]))
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.parent.mkdir(parents=True, exist_ok=True)
    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows([{key: row.get(key, "") for key in keys} for row in rows])
    temporary_path.replace(path)


def write_metrics_artifacts(directory: Path, stem: str, metrics: dict[str, float]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_text_atomic(directory / f"{stem}.json", json.dumps(to_jsonable(metrics), indent=2, sort_keys=True))
    pd.DataFrame([metrics]).to_csv(directory / f"{stem}.csv", index=False)


def run_rotating_holdout_training(
    *,
    df: pd.DataFrame,
    folds: pd.DataFrame,
    feature_columns: tuple[str, ...],
    checkpoint: dict[str, Any] | None,
    config: LocationBackboneConfig,
    device: torch.device,
    run_dir: Path,
) -> dict[str, Any]:
    rotating_dir = run_dir / "rotating_holdout"
    rotating_dir.mkdir(parents=True, exist_ok=True)
    fold_ids = folds_to_run(config)
    prepared_by_fold: dict[int, FoldPreparedData] = {}
    loaders: dict[int, DataLoader] = {}
    for fold_id in fold_ids:
        prepared = prepare_fold_data(
            df=df,
            folds=folds,
            feature_columns=feature_columns,
            checkpoint=checkpoint,
            config=config,
            fold_id=fold_id,
        )
        prepared_by_fold[fold_id] = prepared
        dataset = build_dataset_from_prepared(prepared, config)
        loaders[fold_id] = make_training_loader(dataset, config=config, fold_id=fold_id, device=device)

    model_kwargs = model_kwargs_from_config(config, feature_channels=len(feature_columns), checkpoint=checkpoint)
    model = AutoencoderBackboneLocationModelV4(**model_kwargs).to(device)
    pretrained_metadata = {"loaded": False, "checkpoint_path": None}
    if checkpoint is not None and config.pretrained_checkpoint is not None:
        pretrained_metadata = load_pretrained_encoder(
            model,
            checkpoint,
            checkpoint_path=config.pretrained_checkpoint,
        )

    use_amp = bool(config.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    center_weight = torch.from_numpy(next(iter(prepared_by_fold.values())).center_weight).to(device)
    history: list[dict[str, float]] = []
    cycle_history: list[dict[str, float]] = []
    best_cycle_score = -math.inf
    best_cycle_index = -1
    cycles_without_improvement = 0
    zero_decode_streak = 0
    optimizer: torch.optim.Optimizer | None = None
    optimizer_stage: str | None = None

    for epoch in range(1, max(1, config.epochs) + 1):
        holdout_fold = fold_ids[(epoch - 1) % len(fold_ids)]
        prepared = prepared_by_fold[holdout_fold]
        loader = loaders[holdout_fold]
        backbone_frozen = epoch <= max(0, int(config.freeze_backbone_epochs))
        desired_stage = "decoder_only" if backbone_frozen else "joint"
        if optimizer_stage != desired_stage:
            include_encoder = not backbone_frozen
            set_backbone_frozen(model, backbone_frozen)
            optimizer = make_optimizer(model, config, include_encoder=include_encoder)
            optimizer_stage = desired_stage
        if optimizer is None:
            raise RuntimeError("Optimizer was not initialized")
        set_backbone_frozen(model, backbone_frozen)
        apply_epoch_learning_rates(
            optimizer,
            config=config,
            epoch=epoch,
            backbone_frozen=backbone_frozen,
        )
        train_metrics = run_train_epoch(
            model,
            loader,
            epoch=epoch,
            optimizer=optimizer,
            scheduler=None,
            scaler=scaler,
            device=device,
            center_weight=center_weight,
            config=config,
            backbone_frozen=backbone_frozen,
        )
        validation_metrics, validation_outputs, candidates, prediction_frame = validate_prepared_fold(
            model=model,
            prepared=prepared,
            config=config,
            device=device,
            epoch_seed=config.random_seed + epoch * 1009 + holdout_fold,
        )
        epoch_row = {
            "epoch": float(epoch),
            "holdout_fold_id": float(holdout_fold),
            "optimizer_stage": optimizer_stage,
            "backbone_frozen": float(backbone_frozen),
            "val_score": float(validation_metrics.get("v4_model_selection_score", math.nan)),
            "val_ap": float(validation_metrics.get("location_average_precision", math.nan)),
            "weighted_f1_1000m": float(validation_metrics.get("weighted_f1_1000m", math.nan)),
            "weighted_f1_2000m": float(validation_metrics.get("weighted_f1_2000m", math.nan)),
            "dist_med": float(validation_metrics.get("site_nearest_dist_median", math.nan)),
            "pred_density_mass": float(validation_metrics.get("predicted_density_mass", math.nan)),
            "decoded_count": float(validation_metrics.get("decoded_candidate_count", math.nan)),
            "true_count": float(validation_metrics.get("actual_positive_cell_count", math.nan)),
            "count_calib": float(validation_metrics.get("density_count_calibration_ratio", math.nan)),
            **train_metrics,
            **optimizer_learning_rates(optimizer),
            **validation_metrics,
        }
        history.append(epoch_row)
        decoded_candidate_count = int(validation_metrics.get("decoded_candidate_count", 0.0))
        zero_decode_streak = zero_decode_streak + 1 if decoded_candidate_count == 0 else 0

        if config.save_validation_predictions:
            write_validation_predictions(rotating_dir / f"fold_{holdout_fold}" / "validation_predictions.parquet", prediction_frame)
        if config.save_validation_artifacts:
            save_validation_artifacts(
                rotating_dir / f"fold_{holdout_fold}",
                dense_prob=validation_outputs["dense_prob"],
                dense_density=validation_outputs["dense_density"],
                valid_mask=prepared.valid_mask,
                candidates=candidates,
                positives=prepared.validation_positive_sites,
                grid_resolution_m=config.grid_resolution_m,
                match_radius_m=2000.0,
                top_n=500,
            )

        if config.log_every > 0 and epoch % config.log_every == 0:
            log_epoch_summary(
                epoch=epoch,
                holdout_fold=holdout_fold,
                stage=optimizer_stage,
                frozen=backbone_frozen,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                learning_rates=optimizer_learning_rates(optimizer),
            )
            emit_epoch_warnings(
                epoch=epoch,
                holdout_fold=holdout_fold,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                config=config,
                zero_decode_streak=zero_decode_streak,
            )

        if epoch % len(fold_ids) == 0:
            cycle_index = epoch // len(fold_ids)
            cycle_rows = history[-len(fold_ids):]
            cycle_avg = {
                "cycle_index": float(cycle_index),
                "cycle_avg_val_score": float(np.nanmean([row.get("val_score", math.nan) for row in cycle_rows])),
                "cycle_avg_val_ap": float(np.nanmean([row.get("val_ap", math.nan) for row in cycle_rows])),
                "cycle_avg_weighted_f1_1000m": float(np.nanmean([row.get("weighted_f1_1000m", math.nan) for row in cycle_rows])),
                "cycle_avg_weighted_f1_2000m": float(np.nanmean([row.get("weighted_f1_2000m", math.nan) for row in cycle_rows])),
                "cycle_avg_dist_med": float(np.nanmean([row.get("dist_med", math.nan) for row in cycle_rows])),
            }
            cycle_history.append(cycle_avg)
            LOGGER.info(
                "Rotation cycle %s avg: score=%.5f ap=%.4f wf1_1000=%.4f wf1_2000=%.4f dist_med=%.1f",
                cycle_index,
                cycle_avg["cycle_avg_val_score"],
                cycle_avg["cycle_avg_val_ap"],
                cycle_avg["cycle_avg_weighted_f1_1000m"],
                cycle_avg["cycle_avg_weighted_f1_2000m"],
                cycle_avg["cycle_avg_dist_med"],
            )
            if cycle_avg["cycle_avg_val_score"] > best_cycle_score + 1e-12:
                best_cycle_score = cycle_avg["cycle_avg_val_score"]
                best_cycle_index = cycle_index
                cycles_without_improvement = 0
                save_supervised_checkpoint(
                    rotating_dir / "best_by_cycle_average.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=None,
                    optimizer_stage=optimizer_stage,
                    config=config,
                    feature_columns=feature_columns,
                    normalizer=prepared.normalizer,
                    fold_id=holdout_fold,
                    epoch=epoch,
                    best_epoch=epoch,
                    best_validation_score=best_cycle_score,
                    best_validation_ap=float(cycle_avg["cycle_avg_val_ap"]),
                    best_validation_loss=-best_cycle_score,
                    history=history,
                    metrics=cycle_avg,
                    pretrained_metadata=pretrained_metadata,
                    topology=prepared.topology,
                    masks_metadata={"rotating_holdout": True, "cycle_index": cycle_index},
                )
            else:
                cycles_without_improvement += 1
            if cycles_without_improvement >= max(1, int(config.early_stopping_patience)):
                break

    write_rows_csv(rotating_dir / "training_history.csv", history)
    write_rows_csv(rotating_dir / "cycle_history.csv", cycle_history)
    summary = {
        "rotating_holdout_enabled": True,
        "fold_rotation_order": list(fold_ids),
        "best_cycle_index": float(best_cycle_index),
        "best_cycle_score": float(best_cycle_score),
        "cycles_completed": float(len(cycle_history)),
    }
    write_text_atomic(rotating_dir / "summary.json", json.dumps(to_jsonable(summary), indent=2, sort_keys=True))
    return {
        "run_dir": str(rotating_dir),
        "mode": "rotating_holdout",
        "best_cycle_index": best_cycle_index,
        "best_cycle_score": best_cycle_score,
        "fold_rotation_order": list(fold_ids),
    }


def run_cross_validation(config: LocationBackboneConfig) -> dict[str, Any]:
    validate_config(config)
    set_random_seed(config.random_seed)
    run_dir = config.output_dir / config.experiment_name if config.experiment_name else config.output_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    device = select_torch_device()
    checkpoint = None
    if config.pretrained_checkpoint is not None:
        checkpoint = load_trusted_checkpoint(config.pretrained_checkpoint, map_location=device)

    project_git = collect_git_metadata(
        PROJECT_ROOT,
        require_clean=config.require_clean_git,
        label="project",
    )
    model_git = collect_git_metadata(
        Path(__file__),
        require_clean=config.require_clean_git,
        label="model",
    )
    df = load_training_table(config.training_table)
    feature_columns = select_feature_columns(df, config=config, checkpoint=checkpoint)
    benchmark_config = make_benchmark_config(config)
    folds = get_or_create_fold_assignments(df, benchmark_config)
    fold_summary = summarize_folds(folds)
    fold_summary_path = run_dir / "fold_summary.csv"
    fold_summary.to_csv(fold_summary_path, index=False)
    fold_ids = folds_to_run(config)
    LOGGER.info("Selected folds: %s", fold_ids)
    LOGGER.info("Fold summary:\n%s", fold_summary.to_string(index=False))
    LOGGER.info("Training invariant: max_valid_patch_count=%s", max_valid_patch_count(config))

    metadata = {
        "config": serialize_config(config),
        "run_dir": str(run_dir),
        "device": str(device),
        "feature_count": len(feature_columns),
        "feature_columns": list(feature_columns),
        "fold_assignment_path": str(default_fold_assignment_path(benchmark_config)),
        "fold_summary": str(fold_summary_path),
        "selected_fold_ids": list(fold_ids),
        "pretrained_checkpoint_loaded": config.pretrained_checkpoint is not None,
        "git": {
            "label": config.git_label,
            "project": project_git,
            "model": model_git,
        },
    }
    write_text_atomic(run_dir / "run_metadata.json", json.dumps(to_jsonable(metadata), indent=2, sort_keys=True))
    write_text_atomic(run_dir / "config.json", json.dumps(to_jsonable(serialize_config(config)), indent=2, sort_keys=True))

    if config.rotating_holdout_enabled:
        result = run_rotating_holdout_training(
            df=df,
            folds=folds,
            feature_columns=feature_columns,
            checkpoint=checkpoint,
            config=config,
            device=device,
            run_dir=run_dir,
        )
        write_text_atomic(run_dir / "run_result.json", json.dumps(to_jsonable(result), indent=2, sort_keys=True))
        return result

    fold_results: list[FoldTrainingResult] = []
    for fold_id in fold_ids:
        LOGGER.info("Starting fold %s from scratch", fold_id)
        fold_results.append(
            train_one_fold(
                df=df,
                folds=folds,
                feature_columns=feature_columns,
                checkpoint=checkpoint,
                config=config,
                fold_id=fold_id,
                device=device,
                run_dir=run_dir,
            )
        )

    fold_metrics = [result.metrics for result in fold_results]
    metrics_df = pd.DataFrame(fold_metrics)
    metric_summary = summarize_metric_table(metrics_df)
    metrics_path = run_dir / "fold_metrics.csv"
    summary_path = run_dir / "aggregate_metrics.csv"
    metrics_json_path = run_dir / "fold_metrics.json"
    summary_json_path = run_dir / "aggregate_metrics.json"
    metrics_df.to_csv(metrics_path, index=False)
    metric_summary.to_csv(summary_path, index=False)
    write_text_atomic(metrics_json_path, json.dumps(to_jsonable(fold_metrics), indent=2, sort_keys=True))
    write_text_atomic(
        summary_json_path,
        json.dumps(to_jsonable(metric_summary.to_dict(orient="records")), indent=2, sort_keys=True),
    )

    result = {
        "run_dir": str(run_dir),
        "fold_metrics": str(metrics_path),
        "aggregate_metrics": str(summary_path),
        "fold_metrics_json": str(metrics_json_path),
        "aggregate_metrics_json": str(summary_json_path),
        "folds_run": list(fold_ids),
        "best_location_ap_mean": float(metrics_df["location_average_precision"].mean(skipna=True))
        if not metrics_df.empty
        else math.nan,
    }
    write_text_atomic(run_dir / "run_result.json", json.dumps(to_jsonable(result), indent=2, sort_keys=True))
    return result


def make_benchmark_config(config: LocationBackboneConfig) -> BenchmarkConfig:
    return BenchmarkConfig(
        training_table=config.training_table,
        output_dir=config.output_dir,
        experiment_name=config.experiment_name,
        group_column=config.group_column,
        n_folds=config.n_folds,
        patches_per_fold=config.patches_per_fold,
        fold_seed=config.fold_seed,
        boundary_buffer_m=config.boundary_buffer_m,
        grid_resolution_m=config.grid_resolution_m,
        provide_topology=True,
        top_n=config.top_n,
        location_score_weights=config.location_score_weights,
        tau_loc_m=config.tau_loc_m,
        fold_assignment_path=config.fold_assignment_path,
        model_factory=None,
        model_config_path=None,
        git_label=config.git_label,
        require_clean_git=config.require_clean_git,
        dry_run=False,
        no_save=False,
    )


def folds_to_run(config: LocationBackboneConfig) -> tuple[int, ...]:
    if config.selected_fold_ids is not None:
        fold_ids = tuple(int(fold_id) for fold_id in config.selected_fold_ids)
    elif config.num_folds_to_run is None or int(config.num_folds_to_run) <= 0:
        fold_ids = tuple(range(config.n_folds))
    else:
        fold_ids = tuple(range(min(int(config.num_folds_to_run), int(config.n_folds))))
    invalid = [fold_id for fold_id in fold_ids if fold_id < 0 or fold_id >= config.n_folds]
    if invalid:
        raise ValueError(f"selected fold IDs out of range for n_folds={config.n_folds}: {invalid}")
    if len(set(fold_ids)) != len(fold_ids):
        raise ValueError(f"selected fold IDs contain duplicates: {fold_ids}")
    return fold_ids


def resolve_resume_path(path: Path | None, fold_id: int) -> Path | None:
    if path is None:
        return None
    path = Path(path)
    if path.is_dir():
        return path / f"fold_{fold_id}" / "latest_checkpoint.pt"
    return path


def validate_config(config: LocationBackboneConfig) -> None:
    if not config.training_table.exists():
        raise FileNotFoundError(f"Training table not found: {config.training_table}")
    if config.pretrained_checkpoint is not None and not config.pretrained_checkpoint.exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {config.pretrained_checkpoint}")
    if config.patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if config.train_patch_stride <= 0 or config.inference_patch_stride <= 0:
        raise ValueError("patch strides must be positive")
    if config.train_patch_stride > config.patch_size or config.inference_patch_stride > config.patch_size:
        raise ValueError("patch strides must be <= patch_size")
    if config.depth <= 0 or config.patch_size < 2**config.depth:
        raise ValueError("patch_size must be at least 2 ** depth")
    if not 0.0 <= config.positive_patch_fraction <= 1.0:
        raise ValueError("positive_patch_fraction must be in [0, 1]")
    if not 0.0 < config.focal_alpha < 1.0:
        raise ValueError("focal_alpha must be in (0, 1)")
    if config.focal_gamma < 0.0:
        raise ValueError("focal_gamma must be non-negative")
    if config.pos_weight is not None and config.pos_weight <= 0:
        raise ValueError("pos_weight must be positive when supplied")
    if config.aux_loss_weight < 0.0:
        raise ValueError("aux_loss_weight must be non-negative")
    if config.aux_heatmap_weight < 0.0:
        raise ValueError("aux_heatmap_weight must be non-negative")
    if len(config.decoder_stage_channels) != 4 or min(config.decoder_stage_channels) <= 0:
        raise ValueError("decoder_stage_channels must contain four positive widths")
    if not 0.0 < config.center_sampling_fraction <= 1.0:
        raise ValueError("center_sampling_fraction must be in (0, 1]")
    sampler_fractions = (
        config.center_positive_fraction,
        config.context_positive_fraction,
        config.general_negative_fraction,
    )
    if min(sampler_fractions) < 0.0 or sum(sampler_fractions) <= 0.0:
        raise ValueError("center/context/general sampling fractions must be non-negative and sum positive")
    if config.scheduler_tail.lower() not in {"cosine", "constant", "none", ""}:
        raise ValueError("scheduler_tail must be 'cosine' or 'constant'")
    if config.joint_constant_epochs < 0:
        raise ValueError("joint_constant_epochs must be non-negative")
    if config.center_weight_sigma_fraction <= 0:
        raise ValueError("center_weight_sigma_fraction must be positive")
    if config.density_logit_clamp_min >= config.density_logit_clamp_max:
        raise ValueError("density_logit_clamp_min must be < density_logit_clamp_max")
    if config.patch_mass_warmup_epochs < 0:
        raise ValueError("patch_mass_warmup_epochs must be non-negative")
    if config.max_patch_mass_for_loss is not None and config.max_patch_mass_for_loss <= 0:
        raise ValueError("max_patch_mass_for_loss must be positive when set")
    if config.decoding_tile_size_cells <= 0:
        raise ValueError("decoding_tile_size_cells must be positive")
    if config.candidate_floor_threshold < 0.0:
        raise ValueError("candidate_floor_threshold must be non-negative")
    if config.candidate_final_min_distance_cells < 0.0:
        raise ValueError("candidate_final_min_distance_cells must be non-negative")
    if len(config.coarse_tile_grid) != 2 or min(config.coarse_tile_grid) <= 0:
        raise ValueError("coarse_tile_grid must contain two positive integers")
    if config.decoding_budget_rounding.lower() not in {"round", "floor", "ceil", "stochastic"}:
        raise ValueError("decoding_budget_rounding must be round, floor, ceil, or stochastic")
    if config.n_folds <= 0:
        raise ValueError("n_folds must be positive")
    if config.num_folds_to_run is not None and int(config.num_folds_to_run) < 0:
        raise ValueError("num_folds_to_run must be non-negative, or null/all for all folds")
    folds_to_run(config)


def set_random_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def serialize_config(config: LocationBackboneConfig) -> dict[str, Any]:
    values = asdict(config)
    return to_jsonable(values)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [to_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return to_jsonable(value.item())
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def parse_weights(value: str) -> dict[str, float]:
    weights: dict[str, float] = {}
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        name, raw = token.split("=", 1)
        weights[name.strip()] = float(raw)
    return weights


def parse_fold_ids(value: str | None) -> tuple[int, ...] | None:
    if value is None or not value.strip():
        return None
    return tuple(int(token.strip()) for token in value.split(",") if token.strip())


def parse_num_folds_to_run(value: str | None) -> int | None:
    if value is None:
        return None
    lowered = value.strip().lower()
    if lowered in {"all", "none", "full"}:
        return None
    return int(lowered)


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config file.")
    parser.add_argument("--training-table", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--group-column", default=None)
    parser.add_argument("--n-folds", type=int, default=None)
    parser.add_argument("--patches-per-fold", type=int, default=None)
    parser.add_argument("--fold-seed", type=int, default=None)
    parser.add_argument("--fold-assignment-path", type=Path, default=None)
    parser.add_argument("--boundary-buffer-m", type=float, default=None)
    parser.add_argument("--grid-resolution-m", type=float, default=None)
    parser.add_argument("--top-n", type=int, nargs="+", default=None)
    parser.add_argument("--location-score-weights", default=None)
    parser.add_argument("--tau-loc-m", type=float, default=None)
    parser.add_argument("--pretrained-checkpoint", type=Path, default=None)
    parser.add_argument("--random-init", action="store_true", help="Disable pretrained encoder loading.")
    parser.add_argument("--use-checkpoint-normalization", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--train-patch-stride", type=int, default=None)
    parser.add_argument("--inference-patch-stride", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--latent-channels", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--encoder-channel-multiplier", type=float, default=None)
    parser.add_argument("--decoder-stage-channels", type=int, nargs=4, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--encoder-learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--optimizer", choices=("adamw", "adam", "radam"), default=None)
    parser.add_argument("--scheduler", choices=("cosine", "onecycle", "constant", "none"), default=None)
    parser.add_argument("--scheduler-tail", choices=("cosine", "constant", "none"), default=None)
    parser.add_argument("--joint-constant-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--inference-batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--gradient-clip-norm", type=float, default=None)
    parser.add_argument("--focal-alpha", type=float, default=None)
    parser.add_argument("--focal-gamma", type=float, default=None)
    parser.add_argument("--use-aux-head", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--aux-loss-weight", type=float, default=None)
    parser.add_argument("--pos-weight", type=float, default=None)
    parser.add_argument("--center-weight-sigma-fraction", type=float, default=None)
    parser.add_argument("--density-loss-weight", type=float, default=None)
    parser.add_argument("--patch-mass-loss-weight", type=float, default=None)
    parser.add_argument("--patch-mass-warmup-epochs", type=int, default=None)
    parser.add_argument("--tile-mass-loss-weight", type=float, default=None)
    parser.add_argument("--consistency-loss-weight", type=float, default=None)
    parser.add_argument("--aux-heatmap-weight", type=float, default=None)
    parser.add_argument("--density-logit-clamp-min", type=float, default=None)
    parser.add_argument("--density-logit-clamp-max", type=float, default=None)
    parser.add_argument("--max-patch-mass-for-loss", type=float, default=None)
    parser.add_argument("--candidate-floor-threshold", type=float, default=None)
    parser.add_argument("--candidate-pool-smoothing-sigma-cells", type=float, default=None)
    parser.add_argument("--candidate-final-min-distance-cells", type=float, default=None)
    parser.add_argument("--decoding-tile-size-cells", type=int, default=None)
    parser.add_argument("--decoding-budget-rounding", choices=("round", "floor", "ceil", "stochastic"), default=None)
    parser.add_argument("--rotating-holdout-enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--patch-sampling", choices=("center_aware", "site_aware", "uniform"), default=None)
    parser.add_argument("--positive-patch-fraction", type=float, default=None)
    parser.add_argument("--center-sampling-fraction", type=float, default=None)
    parser.add_argument("--center-positive-fraction", type=float, default=None)
    parser.add_argument("--context-positive-fraction", type=float, default=None)
    parser.add_argument("--general-negative-fraction", type=float, default=None)
    parser.add_argument("--num-folds-to-run", default=None, help="Integer count, 0, or 'all'.")
    parser.add_argument("--selected-fold-ids", default=None, help="Comma-separated fold IDs, e.g. 0,2,4.")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--random-seed", type=int, default=None)
    parser.add_argument("--use-amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--save-epoch-checkpoints", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--save-validation-predictions", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--save-validation-artifacts", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--debug-count-targets", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--git-label", default=None)
    parser.add_argument("--require-clean-git", action=argparse.BooleanOptionalAction, default=None)
    return parser


def config_from_args(args: argparse.Namespace) -> LocationBackboneConfig:
    values = load_config(args.config)
    overrides = {
        "training_table": args.training_table,
        "output_dir": args.output_dir,
        "experiment_name": args.experiment_name,
        "group_column": args.group_column,
        "n_folds": args.n_folds,
        "patches_per_fold": args.patches_per_fold,
        "fold_seed": args.fold_seed,
        "fold_assignment_path": args.fold_assignment_path,
        "boundary_buffer_m": args.boundary_buffer_m,
        "grid_resolution_m": args.grid_resolution_m,
        "top_n": tuple(args.top_n) if args.top_n is not None else None,
        "location_score_weights": parse_weights(args.location_score_weights)
        if args.location_score_weights is not None
        else None,
        "tau_loc_m": args.tau_loc_m,
        "pretrained_checkpoint": args.pretrained_checkpoint,
        "use_checkpoint_normalization": args.use_checkpoint_normalization,
        "patch_size": args.patch_size,
        "train_patch_stride": args.train_patch_stride,
        "inference_patch_stride": args.inference_patch_stride,
        "base_channels": args.base_channels,
        "latent_channels": args.latent_channels,
        "depth": args.depth,
        "encoder_channel_multiplier": args.encoder_channel_multiplier,
        "decoder_stage_channels": tuple(args.decoder_stage_channels)
        if args.decoder_stage_channels is not None
        else None,
        "dropout": args.dropout,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "learning_rate": args.learning_rate,
        "encoder_learning_rate": args.encoder_learning_rate,
        "weight_decay": args.weight_decay,
        "optimizer": args.optimizer,
        "scheduler": args.scheduler,
        "scheduler_tail": args.scheduler_tail,
        "joint_constant_epochs": args.joint_constant_epochs,
        "batch_size": args.batch_size,
        "inference_batch_size": args.inference_batch_size,
        "epochs": args.epochs,
        "early_stopping_patience": args.early_stopping_patience,
        "gradient_clip_norm": args.gradient_clip_norm,
        "focal_alpha": args.focal_alpha,
        "focal_gamma": args.focal_gamma,
        "use_aux_head": args.use_aux_head,
        "aux_loss_weight": args.aux_loss_weight,
        "pos_weight": args.pos_weight,
        "center_weight_sigma_fraction": args.center_weight_sigma_fraction,
        "density_loss_weight": args.density_loss_weight,
        "patch_mass_loss_weight": args.patch_mass_loss_weight,
        "patch_mass_warmup_epochs": args.patch_mass_warmup_epochs,
        "tile_mass_loss_weight": args.tile_mass_loss_weight,
        "consistency_loss_weight": args.consistency_loss_weight,
        "aux_heatmap_weight": args.aux_heatmap_weight,
        "density_logit_clamp_min": args.density_logit_clamp_min,
        "density_logit_clamp_max": args.density_logit_clamp_max,
        "max_patch_mass_for_loss": args.max_patch_mass_for_loss,
        "candidate_floor_threshold": args.candidate_floor_threshold,
        "candidate_pool_smoothing_sigma_cells": args.candidate_pool_smoothing_sigma_cells,
        "candidate_final_min_distance_cells": args.candidate_final_min_distance_cells,
        "decoding_tile_size_cells": args.decoding_tile_size_cells,
        "decoding_budget_rounding": args.decoding_budget_rounding,
        "rotating_holdout_enabled": args.rotating_holdout_enabled,
        "patch_sampling": args.patch_sampling,
        "positive_patch_fraction": args.positive_patch_fraction,
        "center_sampling_fraction": args.center_sampling_fraction,
        "center_positive_fraction": args.center_positive_fraction,
        "context_positive_fraction": args.context_positive_fraction,
        "general_negative_fraction": args.general_negative_fraction,
        "num_folds_to_run": parse_num_folds_to_run(args.num_folds_to_run)
        if args.num_folds_to_run is not None
        else None,
        "selected_fold_ids": parse_fold_ids(args.selected_fold_ids),
        "num_workers": args.num_workers,
        "random_seed": args.random_seed,
        "use_amp": args.use_amp,
        "resume_from": args.resume_from,
        "save_epoch_checkpoints": args.save_epoch_checkpoints,
        "save_validation_predictions": args.save_validation_predictions,
        "save_validation_artifacts": args.save_validation_artifacts,
        "debug_count_targets": args.debug_count_targets,
        "log_every": args.log_every,
        "git_label": args.git_label,
        "require_clean_git": args.require_clean_git,
    }
    if args.random_init:
        overrides["pretrained_checkpoint"] = None
    for key, value in overrides.items():
        if value is not None:
            values[key] = value
    if args.random_init:
        values["pretrained_checkpoint"] = None
    if args.num_folds_to_run is not None:
        values["num_folds_to_run"] = parse_num_folds_to_run(args.num_folds_to_run)
    for key in (
        "training_table",
        "output_dir",
        "fold_assignment_path",
        "pretrained_checkpoint",
        "resume_from",
    ):
        if key in values and values[key] not in (None, ""):
            values[key] = Path(values[key]).expanduser()
        elif values.get(key) == "":
            values[key] = None
    if "top_n" in values and values["top_n"] is not None:
        values["top_n"] = tuple(int(value) for value in values["top_n"])
    if "selected_fold_ids" in values and values["selected_fold_ids"] is not None:
        if isinstance(values["selected_fold_ids"], str):
            values["selected_fold_ids"] = parse_fold_ids(values["selected_fold_ids"])
        else:
            values["selected_fold_ids"] = tuple(int(value) for value in values["selected_fold_ids"])
    if "num_folds_to_run" in values and isinstance(values["num_folds_to_run"], str):
        values["num_folds_to_run"] = parse_num_folds_to_run(values["num_folds_to_run"])
    if "decoder_stage_channels" in values and values["decoder_stage_channels"] is not None:
        values["decoder_stage_channels"] = tuple(int(value) for value in values["decoder_stage_channels"])
    return LocationBackboneConfig(**values)


# Example CLI usage:
#
# Development, one fold, pretrained SSL encoder:
#   python -m farmguessr_models.cnn_autoencode_backbone_spatial_v4 \
#     --experiment-name ssl_dense_dev --num-folds-to-run 1 \
#     --pretrained-checkpoint outputs/autoencoders/torch_cnn_autoencoder_v5.pt
#
# Full CV run:
#   python -m farmguessr_models.cnn_autoencode_backbone_spatial_v4 \
#     --experiment-name ssl_dense_full --num-folds-to-run all \
#     --epochs 60 --batch-size 4
#
# Rotating holdout run:
#   python -m farmguessr_models.cnn_autoencode_backbone_spatial_v4 \
#     --experiment-name ssl_dense_rotate --num-folds-to-run all \
#     --rotating-holdout-enabled
#
# Random-init ablation:
#   python -m farmguessr_models.cnn_autoencode_backbone_spatial_v4 \
#     --experiment-name dense_random_init --random-init --freeze-backbone-epochs 0


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args)
    result = run_cross_validation(config)
    print(json.dumps(to_jsonable(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        LOGGER.error("Interrupted")
        raise SystemExit(130)
