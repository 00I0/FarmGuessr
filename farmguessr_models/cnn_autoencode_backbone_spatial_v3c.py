"""Dense farm-site localization model (v3c) with size-bucket heads.

v3c keeps a single shared pretrained encoder and shared decoder trunk, then
branches into four parallel size-category heads (small/medium/large/huge).
This replaces v3b's single-head + sigmoid size-weighting approach with explicit
bucket-aware targets, losses, decoding, and metrics.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from farmguessr_ml.benchmark import (
    DEFAULT_TRAINING_TABLE,
    NEGATIVE_LABEL,
    average_precision,
    get_or_create_fold_assignments,
    load_training_table,
    recall_at_n,
    summarize_folds,
    summarize_metric_table,
)
from farmguessr_ml.model_interface import SpatialTopology
from farmguessr_representation.torch_cnn_autoencoder_v5 import (
    DEFAULT_OUTPUT_PATH as DEFAULT_AUTOENCODER_CHECKPOINT,
    FarmGridEncoder,
    load_trusted_checkpoint,
    select_torch_device,
)

from farmguessr_models import cnn_autoencode_backbone_spatial_v3b as v3b

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cnn_autoencode_backbone_spatial_v3c"
BUCKET_NAMES = ("small", "medium", "large", "huge")
N_BUCKETS = 4


@dataclass
class LocationBackboneConfig:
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
    train_patch_stride: int = 40
    inference_patch_stride: int = 80
    base_channels: int = 32
    latent_channels: int = 64
    depth: int = 4
    encoder_channel_multiplier: float = 1.0
    decoder_stage_channels: tuple[int, int, int, int] = (64, 48, 32, 24)
    dropout: float = 0.10

    freeze_backbone_epochs: int = 3
    learning_rate: float = 5e-4
    encoder_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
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
    pos_weight: float | None = None
    center_weight_sigma_fraction: float = 0.25
    decode_count_rounding: str = "round"
    decode_count_adjust_enabled: bool = False
    decode_calibration_enabled: bool = False
    # Safety cap used only right before expm1 at inference time.
    count_log_inference_max: float = 12.0
    validation_match_radii_m: tuple[int, ...] = (200, 400, 1000, 2000, 5000)

    # Explicit bucket definitions replace sigmoid size weighting.
    bucket_count_edges: tuple[float, float, float] = (50.0, 200.0, 1000.0)
    bucket_loss_weights: tuple[float, float, float, float] = (0.25, 1.0, 2.0, 4.0)
    bucket_metric_weights: tuple[float, float, float, float] = (0.25, 1.0, 2.0, 4.0)

    target_sigma_by_bucket_m: tuple[float, float, float, float] = (2000.0, 1500.0, 1000.0, 700.0)
    supervision_radius_by_bucket_m: tuple[float, float, float, float] = (2000.0, 1500.0, 1000.0, 700.0)

    decode_threshold_by_bucket: tuple[float, float, float, float] = (0.08, 0.08, 0.08, 0.08)
    decode_min_distance_by_bucket_cells: tuple[float, float, float, float] = (2.5, 3.0, 3.5, 4.0)
    decode_smoothing_sigma_by_bucket_cells: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    decode_peak_window_by_bucket: tuple[int, int, int, int] = (5, 5, 5, 5)
    decode_local_support_window_by_bucket_cells: tuple[int, int, int, int] = (7, 7, 7, 7)

    heatmap_loss_weight: float = 1.0
    offset_loss_weight: float = 0.25
    count_loss_weight: float = 0.02
    aux_heatmap_weight: float = 0.05
    # Backward-compatible alias used by v3b checkpoint serialization helpers.
    aux_loss_weight: float | None = None

    feature_dropout_probability: float = 0.05
    cell_dropout: float = 0.02
    block_mask_ratio_max: float = 0.05
    block_mask_warmup_epochs: int = 10
    gaussian_noise_std: float = 0.01

    patch_sampling: str = "site_aware"
    positive_patch_fraction: float = 0.50
    center_sampling_fraction: float = 0.50
    center_positive_fraction: float = 0.45
    context_positive_fraction: float = 0.30
    general_negative_fraction: float = 0.25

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
    log_every: int = 1
    git_label: str | None = None
    require_clean_git: bool = False

    def __post_init__(self) -> None:
        # Keep both names synchronized so v3c training code and v3b checkpoint
        # I/O helpers use the same effective auxiliary weight.
        if self.aux_loss_weight is None:
            self.aux_loss_weight = float(self.aux_heatmap_weight)
        else:
            self.aux_heatmap_weight = float(self.aux_loss_weight)


@dataclass(frozen=True)
class FoldPreparedDataV3C:
    fold_id: int
    masks: Any
    topology: SpatialTopology
    train: pd.DataFrame
    validation: pd.DataFrame
    normalizer: v3b.FeatureNormalizer
    train_features: np.ndarray
    validation_features: np.ndarray
    all_features: np.ndarray
    train_rows: np.ndarray
    train_cols: np.ndarray
    validation_rows: np.ndarray
    validation_cols: np.ndarray
    valid_mask: np.ndarray
    train_sites_by_bucket: dict[int, np.ndarray]
    validation_sites_by_bucket: dict[int, np.ndarray]
    train_groups: v3b.PatchGroups
    center_weight: np.ndarray


@dataclass(frozen=True)
class DenseLocationLossOutputV3C:
    total_loss: torch.Tensor
    heatmap_loss: torch.Tensor
    offset_loss: torch.Tensor
    count_loss: torch.Tensor
    aux_loss: torch.Tensor
    heatmap_per_bucket: torch.Tensor
    offset_per_bucket: torch.Tensor
    count_per_bucket: torch.Tensor


def size_to_bucket(size_value: float, config: LocationBackboneConfig) -> int:
    e0, e1, e2 = config.bucket_count_edges
    if size_value < e0:
        return 0
    if size_value < e1:
        return 1
    if size_value < e2:
        return 2
    return 3


def extract_positive_sites_by_bucket(
    df_split: pd.DataFrame,
    topology: SpatialTopology,
    config: LocationBackboneConfig,
) -> dict[int, np.ndarray]:
    pos_mask = df_split["herd_type_label"].ne(NEGATIVE_LABEL)
    positive_df = df_split.loc[pos_mask].copy()
    out: dict[int, np.ndarray] = {idx: np.zeros((0, 4), dtype=np.float32) for idx in range(N_BUCKETS)}
    if positive_df.empty:
        return out

    pos_positions = topology.subset_positions(positive_df.index)
    positive_df["grid_row"] = pos_positions["grid_row"].to_numpy(dtype=np.int32)
    positive_df["grid_col"] = pos_positions["grid_col"].to_numpy(dtype=np.int32)
    grouped = positive_df.groupby(["grid_row", "grid_col"], as_index=False)["herd_size"].sum()
    sizes = grouped["herd_size"].to_numpy(dtype=np.float32)
    rows = grouped["grid_row"].to_numpy(dtype=np.float32)
    cols = grouped["grid_col"].to_numpy(dtype=np.float32)

    for b in range(N_BUCKETS):
        mask = np.asarray([size_to_bucket(float(s), config) == b for s in sizes], dtype=bool)
        if not bool(mask.any()):
            continue
        # Site-level weight is intentionally uniform; bucket importance is now
        # explicit in bucket weights rather than implicit sigmoid weighting.
        out[b] = np.column_stack(
            [rows[mask], cols[mask], np.ones(mask.sum(), dtype=np.float32), sizes[mask]]
        ).astype(np.float32, copy=False)
    return out


def make_target_patch_single_bucket(
    row0: int,
    col0: int,
    patch_size: int,
    positive_sites: np.ndarray,
    sigma_cells: float,
    radius_cells: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    if len(positive_sites) == 0:
        zeros = np.zeros((patch_size, patch_size), dtype=np.float32)
        return zeros, np.zeros((2, patch_size, patch_size), dtype=np.float32), zeros, 0.0, zeros
    # Reuse v3b target builder for one bucket at a time.
    heatmap, offset, offset_w, count, heatmap_w = v3b.make_target_patch(
        row0=row0,
        col0=col0,
        patch_size=patch_size,
        positive_sites=positive_sites,
        sigma_cells=sigma_cells,
        radius_cells=radius_cells,
    )
    return heatmap, offset, offset_w, count, heatmap_w


class DenseLocationPatchDatasetV3C(Dataset):
    def __init__(
        self,
        *,
        features: np.ndarray,
        grid_rows: np.ndarray,
        grid_cols: np.ndarray,
        sites_by_bucket: dict[int, np.ndarray],
        config: LocationBackboneConfig,
        origins: tuple[tuple[int, int], ...],
        groups: dict[tuple[int, int], np.ndarray],
    ) -> None:
        self.features = features.astype(np.float32, copy=False)
        self.grid_rows = grid_rows.astype(np.int32, copy=False)
        self.grid_cols = grid_cols.astype(np.int32, copy=False)
        self.sites_by_bucket = {
            b: sites_by_bucket.get(b, np.zeros((0, 4), dtype=np.float32)).astype(np.float32, copy=False)
            for b in range(N_BUCKETS)
        }
        self.patch_size = int(config.patch_size)
        self.sigmas = [float(v / config.grid_resolution_m) for v in config.target_sigma_by_bucket_m]
        self.radii = [float(v / config.grid_resolution_m) for v in config.supervision_radius_by_bucket_m]
        self.origins = origins
        self.groups = groups

        # Bucket-aware positive flags for sampling compatibility.
        any_sites = []
        center_sites = []
        center_size = max(1, int(round(self.patch_size * float(config.center_sampling_fraction))))
        center_size = min(self.patch_size, center_size)
        row0_c = (self.patch_size - center_size) // 2
        col0_c = (self.patch_size - center_size) // 2
        row1_c = row0_c + center_size
        col1_c = col0_c + center_size
        all_sites = np.concatenate([self.sites_by_bucket[b] for b in range(N_BUCKETS)], axis=0) if any(
            len(self.sites_by_bucket[b]) for b in range(N_BUCKETS)
        ) else np.zeros((0, 4), dtype=np.float32)
        for row0, col0 in self.origins:
            local = all_sites[
                (all_sites[:, 0] >= row0)
                & (all_sites[:, 0] < row0 + self.patch_size)
                & (all_sites[:, 1] >= col0)
                & (all_sites[:, 1] < col0 + self.patch_size)
            ]
            any_pos = len(local) > 0
            any_sites.append(any_pos)
            if any_pos:
                lr = local[:, 0] - float(row0)
                lc = local[:, 1] - float(col0)
                center_sites.append(bool(((lr >= row0_c) & (lr < row1_c) & (lc >= col0_c) & (lc < col1_c)).any()))
            else:
                center_sites.append(False)
        self.center_positive_flags = np.asarray(center_sites, dtype=bool)
        self.context_positive_flags = np.asarray(any_sites, dtype=bool) & ~self.center_positive_flags
        self.general_negative_flags = ~np.asarray(any_sites, dtype=bool)
        self.positive_flags = self.center_positive_flags | self.context_positive_flags

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        row0, col0 = self.origins[item]
        indices = self.groups[(row0, col0)]
        features_patch, observed = v3b.make_feature_patch(
            features=self.features,
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            indices=indices,
            row0=row0,
            col0=col0,
            patch_size=self.patch_size,
        )

        heatmaps = np.zeros((N_BUCKETS, self.patch_size, self.patch_size), dtype=np.float32)
        offsets = np.zeros((N_BUCKETS, 2, self.patch_size, self.patch_size), dtype=np.float32)
        offset_weights = np.zeros((N_BUCKETS, self.patch_size, self.patch_size), dtype=np.float32)
        heatmap_weights = np.zeros((N_BUCKETS, self.patch_size, self.patch_size), dtype=np.float32)
        counts = np.zeros((N_BUCKETS,), dtype=np.float32)
        for b in range(N_BUCKETS):
            hm, off, off_w, _, hm_w = make_target_patch_single_bucket(
                row0,
                col0,
                self.patch_size,
                self.sites_by_bucket[b],
                self.sigmas[b],
                self.radii[b],
            )
            heatmaps[b] = hm
            offsets[b] = off
            offset_weights[b] = off_w
            heatmap_weights[b] = hm_w
            # Count target uses only observed support near borders (v3b fix).
            sites = self.sites_by_bucket[b]
            if len(sites):
                in_patch = (
                    (sites[:, 0] >= row0)
                    & (sites[:, 0] < row0 + self.patch_size)
                    & (sites[:, 1] >= col0)
                    & (sites[:, 1] < col0 + self.patch_size)
                )
                if bool(in_patch.any()):
                    local = sites[in_patch]
                    rr = np.clip(np.rint(local[:, 0] - float(row0)).astype(np.int64), 0, self.patch_size - 1)
                    cc = np.clip(np.rint(local[:, 1] - float(col0)).astype(np.int64), 0, self.patch_size - 1)
                    counts[b] = float((observed[rr, cc] > 0.5).sum())

        targets = {
            "center_heatmap": torch.from_numpy(heatmaps),           # [4,H,W]
            "offset": torch.from_numpy(offsets),                    # [4,2,H,W]
            "offset_weight": torch.from_numpy(offset_weights),      # [4,H,W]
            "count": torch.from_numpy(counts),                      # [4]
            "heatmap_weight": torch.from_numpy(heatmap_weights),    # [4,H,W]
        }
        return (
            torch.from_numpy(features_patch),
            torch.from_numpy(observed.astype(np.float32, copy=False)),
            targets,
        )


class SkipLocationDecoderV3C(nn.Module):
    """Shared decoder trunk with 4 bucket-specific output heads."""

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
        width20, width40, width80, width_full = [int(v) for v in stage_channels]
        self.bottleneck_proj = v3b.LightRefinementBlock(latent_channels, dropout)
        self.up20 = v3b.BilinearUpProject(latent_channels, width20)
        self.lateral20 = nn.Conv2d(skip20_channels, width20, kernel_size=1)
        self.refine20 = v3b.LightRefinementBlock(width20, dropout)
        self.up40 = v3b.BilinearUpProject(width20, width40)
        self.lateral40 = nn.Conv2d(skip40_channels, width40, kernel_size=1)
        self.refine40 = nn.Sequential(v3b.LightRefinementBlock(width40, dropout), v3b.LightRefinementBlock(width40, dropout))
        self.aux_head = nn.Conv2d(width40, N_BUCKETS, kernel_size=1)
        self.up80 = v3b.BilinearUpProject(width40, width_full)
        self.refine80 = v3b.LightRefinementBlock(width_full, dropout)
        self.up_full = v3b.BilinearUpProject(width_full, width_full)
        self.refine_full = nn.Sequential(v3b.LightRefinementBlock(width_full, dropout), v3b.LightRefinementBlock(width_full, dropout))
        self.center_heatmap_head = nn.Conv2d(width_full, N_BUCKETS, kernel_size=1)
        self.offset_head = nn.Conv2d(width_full, N_BUCKETS * 2, kernel_size=1)
        self.patch_count_pool = nn.AdaptiveAvgPool2d(1)
        self.patch_count_head = nn.Sequential(nn.Linear(width_full, 64), nn.Mish(), nn.Linear(64, N_BUCKETS))

    @staticmethod
    def _match(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return x if x.shape[-2:] == size else F.interpolate(x, size=size, mode="bilinear", align_corners=False)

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
        x = self._match(x, skip20.shape[-2:])
        x = self.refine20(x + self.lateral20(skip20))
        x = self.up40(x)
        x = self._match(x, skip40.shape[-2:])
        x = self.refine40(x + self.lateral40(skip40))
        aux_logits = F.interpolate(self.aux_head(x), size=output_size, mode="bilinear", align_corners=False)
        x = self.refine80(self.up80(x))
        x = self.refine_full(self.up_full(x))
        x = self._match(x, output_size)
        cnt = self.patch_count_head(self.patch_count_pool(x).flatten(1))
        return {
            "center_heatmap_logits": self.center_heatmap_head(x),  # [B,4,H,W]
            "offset_preds": self.offset_head(x),                   # [B,8,H,W]
            "patch_count": cnt,                                    # [B,4]
            "aux_logits": aux_logits,                              # [B,4,H,W]
        }


@dataclass(frozen=True)
class EncoderFeatureMaps:
    skip40: torch.Tensor
    skip20: torch.Tensor
    latent: torch.Tensor


class AutoencoderBackboneLocationModelV3C(nn.Module):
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
        self.feature_channels = int(feature_channels)
        self.depth = int(depth)
        self.encoder_channels = [
            max(1, int(round(base_channels * float(encoder_channel_multiplier) * (2 ** level))))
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
            "decoder_stage_channels": tuple(int(v) for v in decoder_stage_channels),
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
        self.decoder = SkipLocationDecoderV3C(
            latent_channels=latent_channels,
            skip20_channels=skip20_channels,
            skip40_channels=skip40_channels,
            stage_channels=tuple(int(v) for v in decoder_stage_channels),
            dropout=dropout,
        )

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
        if skip20 is None or skip40 is None:
            raise RuntimeError("Encoder skip taps were not produced")
        return EncoderFeatureMaps(skip40=skip40, skip20=skip20, latent=latent)

    def forward(self, features: torch.Tensor, observed_mask: torch.Tensor, *, return_aux: bool = True) -> dict[str, torch.Tensor]:
        if observed_mask.ndim == 3:
            observed_mask = observed_mask.unsqueeze(1)
        observed_mask = observed_mask.to(dtype=features.dtype)
        known = observed_mask.expand(-1, self.feature_channels, -1, -1)
        model_input = torch.cat([features * known, known, observed_mask], dim=1)
        maps = self.encode_features(model_input, observed_mask)
        out = self.decoder(latent=maps.latent, skip20=maps.skip20, skip40=maps.skip40, output_size=features.shape[-2:])
        if not return_aux:
            out.pop("aux_logits", None)
        return out


def configure_logging() -> None:
    v3b.configure_logging()


def model_kwargs_from_config(config: LocationBackboneConfig, *, feature_channels: int, checkpoint: dict[str, Any] | None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "feature_channels": int(feature_channels),
        "base_channels": int(config.base_channels),
        "latent_channels": int(config.latent_channels),
        "depth": int(config.depth),
        "encoder_channel_multiplier": float(config.encoder_channel_multiplier),
        "decoder_stage_channels": tuple(int(v) for v in config.decoder_stage_channels),
        "dropout": float(config.dropout),
    }
    if checkpoint is not None and checkpoint.get("model_kwargs") is not None:
        saved = dict(checkpoint["model_kwargs"])
        # Keep backward compatibility with older checkpoints that may include
        # keys not accepted by v3c (for example decoder_channel_multiplier).
        valid_keys = {
            k
            for k in inspect.signature(AutoencoderBackboneLocationModelV3C.__init__).parameters
            if k != "self"
        }
        sanitized = {k: v for k, v in saved.items() if k in valid_keys}
        sanitized["feature_channels"] = int(feature_channels)
        if "decoder_stage_channels" in sanitized:
            sanitized["decoder_stage_channels"] = tuple(int(v) for v in sanitized["decoder_stage_channels"])
        # Fall back to config defaults for any missing constructor args.
        kwargs.update(sanitized)
        return kwargs
    return kwargs


def bucket_weights_tensor(config: LocationBackboneConfig, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(config.bucket_loss_weights, device=device, dtype=dtype).view(1, N_BUCKETS, 1, 1)


def weighted_bucket_average(values: torch.Tensor, bucket_weights: torch.Tensor) -> torch.Tensor:
    """Weighted mean across bucket axis without canceling weights in denominators."""
    w = bucket_weights.to(device=values.device, dtype=values.dtype).view(-1)
    return (values.view(-1) * w).sum() / w.sum().clamp_min(1e-12)


def compute_dense_location_loss_v3c(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    observed_mask: torch.Tensor,
    center_weight: torch.Tensor,
    *,
    config: LocationBackboneConfig,
) -> DenseLocationLossOutputV3C:
    logits = outputs["center_heatmap_logits"]                      # [B,4,H,W]
    tgt_heatmap = targets["center_heatmap"].to(dtype=logits.dtype) # [B,4,H,W]
    heatmap_w = targets["heatmap_weight"].to(device=logits.device, dtype=logits.dtype)
    obs = observed_mask.unsqueeze(1) if observed_mask.ndim == 3 else observed_mask
    obs = obs.to(dtype=logits.dtype)
    cw = center_weight.unsqueeze(0).unsqueeze(0) if center_weight.ndim == 2 else center_weight
    cw = cw.to(device=logits.device, dtype=logits.dtype)
    base_weights = obs * cw * heatmap_w
    bucket_w = torch.as_tensor(config.bucket_loss_weights, device=logits.device, dtype=logits.dtype)

    bce = F.binary_cross_entropy_with_logits(logits, tgt_heatmap, reduction="none")
    pt = torch.exp(-bce)
    focal = config.focal_alpha * ((1.0 - pt) ** config.focal_gamma) * bce
    heatmap_loss_per_bucket = (focal * base_weights).sum(dim=(0, 2, 3)) / base_weights.sum(dim=(0, 2, 3)).clamp_min(1.0)
    heatmap_loss = weighted_bucket_average(heatmap_loss_per_bucket, bucket_w)

    offset_preds = outputs["offset_preds"].view(logits.shape[0], N_BUCKETS, 2, logits.shape[2], logits.shape[3])
    tgt_offset = targets["offset"].to(device=offset_preds.device, dtype=offset_preds.dtype)
    offset_w = targets["offset_weight"].to(device=offset_preds.device, dtype=offset_preds.dtype)
    off_mask = (offset_w > 0).to(dtype=offset_preds.dtype) * obs
    off_weight = off_mask * cw
    huber = F.smooth_l1_loss(offset_preds, tgt_offset, reduction="none", beta=1.0)  # [B,4,2,H,W]
    off_weight_full = off_weight.unsqueeze(2).expand_as(huber)
    offset_loss_per_bucket = (huber * off_weight_full).sum(dim=(0, 2, 3, 4)) / off_weight_full.sum(dim=(0, 2, 3, 4)).clamp_min(1.0)
    offset_loss = weighted_bucket_average(offset_loss_per_bucket, bucket_w)

    # Keep predicted log-count smooth and explicitly nonnegative.
    pred_log_count = F.softplus(outputs["patch_count"])  # [B,4]
    true_count = targets["count"].to(device=pred_log_count.device, dtype=pred_log_count.dtype)
    target_log_count = torch.log1p(true_count)
    count_loss_raw = F.smooth_l1_loss(pred_log_count, target_log_count, reduction="none", beta=1.0)  # [B,4]
    count_loss_per_bucket = count_loss_raw.mean(dim=0)
    count_loss = weighted_bucket_average(count_loss_per_bucket, bucket_w)

    if config.use_aux_head:
        aux_logits = outputs["aux_logits"]
        bce_aux = F.binary_cross_entropy_with_logits(aux_logits, tgt_heatmap, reduction="none")
        pt_aux = torch.exp(-bce_aux)
        focal_aux = config.focal_alpha * ((1.0 - pt_aux) ** config.focal_gamma) * bce_aux
        aux_per_bucket = (focal_aux * base_weights).sum(dim=(0, 2, 3)) / base_weights.sum(dim=(0, 2, 3)).clamp_min(1.0)
        aux_loss = weighted_bucket_average(aux_per_bucket, bucket_w)
    else:
        aux_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)

    total_loss = (
        config.heatmap_loss_weight * heatmap_loss
        + config.offset_loss_weight * offset_loss
        + config.count_loss_weight * count_loss
        + config.aux_heatmap_weight * aux_loss
    )
    return DenseLocationLossOutputV3C(
        total_loss=total_loss,
        heatmap_loss=heatmap_loss,
        offset_loss=offset_loss,
        count_loss=count_loss,
        aux_loss=aux_loss,
        heatmap_per_bucket=heatmap_loss_per_bucket.detach(),
        offset_per_bucket=offset_loss_per_bucket.detach(),
        count_per_bucket=count_loss_per_bucket.detach(),
    )


def make_training_loader(dataset: DenseLocationPatchDatasetV3C, *, config: LocationBackboneConfig, fold_id: int, device: torch.device) -> DataLoader:
    # Reuse v3b's site-aware samplers.
    sampler = None
    shuffle = True
    mode = config.patch_sampling.lower()
    if mode in {"center_aware", "center-aware", "site_aware", "site-aware"}:
        sampler = v3b.CenterAwarePatchSampler(
            center_positive_flags=dataset.center_positive_flags,
            context_positive_flags=dataset.context_positive_flags,
            general_negative_flags=dataset.general_negative_flags,
            fractions=(config.center_positive_fraction, config.context_positive_fraction, config.general_negative_fraction),
            seed=config.random_seed + fold_id * 10_007,
            num_samples=len(dataset),
        )
        shuffle = False
    elif mode in {"positive_aware", "positive-aware", "balanced"}:
        sampler = v3b.PositiveAwarePatchSampler(
            dataset.positive_flags,
            positive_fraction=config.positive_patch_fraction,
            seed=config.random_seed + fold_id * 10_007,
            num_samples=len(dataset),
        )
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=max(1, int(config.batch_size)),
        shuffle=shuffle,
        sampler=sampler,
        generator=torch.Generator().manual_seed(config.random_seed + fold_id * 1009),
        num_workers=max(0, int(config.num_workers)),
        pin_memory=device.type == "cuda",
        worker_init_fn=v3b.seed_worker,
    )


def run_train_epoch(
    model: AutoencoderBackboneLocationModelV3C,
    loader: DataLoader,
    *,
    epoch: int,
    optimizer: torch.optim.Optimizer,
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
        "train_total": 0.0,
        "train_heatmap": 0.0,
        "train_offset": 0.0,
        "train_count": 0.0,
        "train_aux": 0.0,
        "batches": 0.0,
        "skipped": 0.0,
    }
    bucket_sums = {
        "heatmap": np.zeros((N_BUCKETS,), dtype=np.float64),
        "offset": np.zeros((N_BUCKETS,), dtype=np.float64),
        "count": np.zeros((N_BUCKETS,), dtype=np.float64),
    }
    for features, observed, targets in loader:
        features = features.to(device, non_blocking=True)
        observed = observed.to(device, non_blocking=True)
        targets_t = {k: v.to(device=device, dtype=torch.float32, non_blocking=True) for k, v in targets.items()}
        optimizer.zero_grad(set_to_none=True)
        features, observed = v3b.apply_augmentations(features, observed, config, epoch)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            outputs = model(features, observed, return_aux=True)
            losses = compute_dense_location_loss_v3c(outputs, targets_t, observed, center_weight, config=config)
        if not torch.isfinite(losses.total_loss):
            totals["skipped"] += 1.0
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
        totals["train_total"] += float(losses.total_loss.detach().cpu())
        totals["train_heatmap"] += float(losses.heatmap_loss.detach().cpu())
        totals["train_offset"] += float(losses.offset_loss.detach().cpu())
        totals["train_count"] += float(losses.count_loss.detach().cpu())
        totals["train_aux"] += float(losses.aux_loss.detach().cpu())
        bucket_sums["heatmap"] += losses.heatmap_per_bucket.detach().cpu().numpy()
        bucket_sums["offset"] += losses.offset_per_bucket.detach().cpu().numpy()
        bucket_sums["count"] += losses.count_per_bucket.detach().cpu().numpy()
        totals["batches"] += 1.0
    denom = max(1.0, totals["batches"])
    out = {k: v / denom for k, v in totals.items() if k.startswith("train_")}
    out["train_skipped_batches"] = totals["skipped"]
    for b, name in enumerate(BUCKET_NAMES):
        out[f"train_heatmap_{name}"] = float(bucket_sums["heatmap"][b] / denom)
        out[f"train_offset_{name}"] = float(bucket_sums["offset"][b] / denom)
        out[f"train_count_{name}"] = float(bucket_sums["count"][b] / denom)
    return out


def prepare_fold_data(
    *,
    df: pd.DataFrame,
    folds: pd.DataFrame,
    feature_columns: tuple[str, ...],
    checkpoint: dict[str, Any] | None,
    config: LocationBackboneConfig,
    fold_id: int,
) -> FoldPreparedDataV3C:
    benchmark_config = v3b.make_benchmark_config(config)  # type: ignore[arg-type]
    masks = v3b.make_fold_masks(df, folds, benchmark_config, fold_id)
    train = df.loc[masks.train_mask].copy()
    validation = df.loc[masks.validation_mask].copy()
    topology = v3b.build_spatial_topology(df, masks, benchmark_config)
    if topology is None:
        raise RuntimeError("Spatial topology was not created")
    normalizer = v3b.fit_feature_normalizer(
        train.loc[:, feature_columns],
        checkpoint=checkpoint,
        use_checkpoint_normalization=config.use_checkpoint_normalization,
    )
    X_train = v3b.transform_features(train.loc[:, feature_columns], normalizer)
    X_validation = v3b.transform_features(validation.loc[:, feature_columns], normalizer)
    train_pos = topology.subset_positions(train.index)
    val_pos = topology.subset_positions(validation.index)
    train_rows = train_pos["grid_row"].to_numpy(dtype=np.int32)
    train_cols = train_pos["grid_col"].to_numpy(dtype=np.int32)
    val_rows = val_pos["grid_row"].to_numpy(dtype=np.int32)
    val_cols = val_pos["grid_col"].to_numpy(dtype=np.int32)
    train_origins = v3b.patch_origins_for_cells(
        train_rows, train_cols, patch_size=config.patch_size, stride=config.train_patch_stride, n_rows=topology.n_rows, n_cols=topology.n_cols
    )
    train_groups = v3b.build_overlap_patch_groups(
        train_rows, train_cols, origins=train_origins, patch_size=config.patch_size, stride=config.train_patch_stride, n_rows=topology.n_rows, n_cols=topology.n_cols
    )
    train_sites = extract_positive_sites_by_bucket(train, topology, config)
    val_sites = extract_positive_sites_by_bucket(validation, topology, config)
    valid_mask = v3b.make_valid_cell_mask((int(topology.n_rows), int(topology.n_cols)), val_rows, val_cols)
    return FoldPreparedDataV3C(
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
        validation_rows=val_rows,
        validation_cols=val_cols,
        valid_mask=valid_mask,
        train_sites_by_bucket=train_sites,
        validation_sites_by_bucket=val_sites,
        train_groups=train_groups,
        center_weight=v3b.make_gaussian_center_weight(config.patch_size, config.center_weight_sigma_fraction),
    )


def build_dataset_from_prepared(prepared: FoldPreparedDataV3C, config: LocationBackboneConfig) -> DenseLocationPatchDatasetV3C:
    return DenseLocationPatchDatasetV3C(
        features=prepared.train_features,
        grid_rows=prepared.train_rows,
        grid_cols=prepared.train_cols,
        sites_by_bucket=prepared.train_sites_by_bucket,
        config=config,
        origins=prepared.train_groups.origins,
        groups=prepared.train_groups.groups,
    )


def predict_validation_stitched_v3c(
    model: AutoencoderBackboneLocationModelV3C,
    *,
    all_features: np.ndarray,
    all_rows: np.ndarray,
    all_cols: np.ndarray,
    validation_rows: np.ndarray,
    validation_cols: np.ndarray,
    topology: SpatialTopology,
    config: LocationBackboneConfig,
    center_weight: np.ndarray,
    validation_sites_by_bucket: dict[int, np.ndarray],
    valid_mask: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    origins = v3b.patch_origins_for_cells(
        validation_rows,
        validation_cols,
        patch_size=config.patch_size,
        stride=config.inference_patch_stride,
        n_rows=topology.n_rows,
        n_cols=topology.n_cols,
    )
    all_groups = v3b.build_overlap_patch_groups(
        all_rows,
        all_cols,
        origins=origins,
        patch_size=config.patch_size,
        stride=config.inference_patch_stride,
        n_rows=topology.n_rows,
        n_cols=topology.n_cols,
    ).groups
    dense_logit_sum = np.zeros((N_BUCKETS, topology.n_rows, topology.n_cols), dtype=np.float32)
    dense_offset_sum = np.zeros((N_BUCKETS, 2, topology.n_rows, topology.n_cols), dtype=np.float32)
    dense_count_rate_sum = np.zeros((N_BUCKETS, topology.n_rows, topology.n_cols), dtype=np.float32)
    dense_weight_sum = np.zeros((topology.n_rows, topology.n_cols), dtype=np.float32)
    batch_size = max(1, int(config.inference_batch_size or config.batch_size))
    empty_indices = np.asarray([], dtype=np.int64)
    patch_preds: list[np.ndarray] = []
    patch_trues: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for batch_start in range(0, len(origins), batch_size):
            batch_origins = origins[batch_start: batch_start + batch_size]
            patch_features = []
            patch_observed = []
            for row0, col0 in batch_origins:
                fp, obs = v3b.make_feature_patch(
                    features=all_features,
                    grid_rows=all_rows,
                    grid_cols=all_cols,
                    indices=all_groups.get((row0, col0), empty_indices),
                    row0=row0,
                    col0=col0,
                    patch_size=config.patch_size,
                )
                patch_features.append(fp)
                patch_observed.append(obs.astype(np.float32, copy=False))
            features_t = torch.from_numpy(np.stack(patch_features)).to(device, non_blocking=True)
            observed_t = torch.from_numpy(np.stack(patch_observed)).to(device, non_blocking=True)
            outputs = model(features_t, observed_t, return_aux=False)
            logits_np = outputs["center_heatmap_logits"].detach().cpu().numpy()              # [B,4,H,W]
            offsets_np = outputs["offset_preds"].detach().cpu().numpy().reshape(-1, N_BUCKETS, 2, config.patch_size, config.patch_size)
            pred_log_count_np = F.softplus(outputs["patch_count"]).detach().cpu().numpy()
            # For numerical stability, cap only the high side immediately before expm1.
            counts_np = np.expm1(np.clip(pred_log_count_np, None, float(config.count_log_inference_max)))
            for i, (row0, col0) in enumerate(batch_origins):
                r1, c1 = row0 + config.patch_size, col0 + config.patch_size
                r1v, c1v = min(r1, topology.n_rows), min(c1, topology.n_cols)
                pr1, pc1 = r1v - row0, c1v - col0
                if pr1 <= 0 or pc1 <= 0:
                    continue
                wt = center_weight[:pr1, :pc1]
                dense_logit_sum[:, row0:r1v, col0:c1v] += logits_np[i, :, :pr1, :pc1] * wt[None, :, :]
                dense_offset_sum[:, :, row0:r1v, col0:c1v] += offsets_np[i, :, :, :pr1, :pc1] * wt[None, None, :, :]
                dense_weight_sum[row0:r1v, col0:c1v] += wt
                obs_patch = patch_observed[i][:pr1, :pc1]
                obs_cells = float(np.maximum(obs_patch.sum(), 1.0))
                valid_patch = valid_mask[row0:r1v, col0:c1v]
                pred_counts = np.zeros((N_BUCKETS,), dtype=np.float32)
                true_counts = np.zeros((N_BUCKETS,), dtype=np.float32)
                for b in range(N_BUCKETS):
                    rate = float(counts_np[i, b]) / obs_cells
                    dense_count_rate_sum[b, row0:r1v, col0:c1v] += rate * wt
                    pred_counts[b] = float(rate * valid_patch.sum())
                    sites = validation_sites_by_bucket[b]
                    if len(sites):
                        in_patch = (
                            (sites[:, 0] >= row0)
                            & (sites[:, 0] < r1v)
                            & (sites[:, 1] >= col0)
                            & (sites[:, 1] < c1v)
                        )
                        if bool(in_patch.any()):
                            local = sites[in_patch]
                            rr = np.clip(np.rint(local[:, 0] - float(row0)).astype(np.int64), 0, pr1 - 1)
                            cc = np.clip(np.rint(local[:, 1] - float(col0)).astype(np.int64), 0, pc1 - 1)
                            true_counts[b] = float(valid_patch[rr, cc].sum())
                patch_preds.append(pred_counts)
                patch_trues.append(true_counts)

    mask = dense_weight_sum > 0
    final_logits = np.full_like(dense_logit_sum, -30.0)
    final_logits[:, mask] = dense_logit_sum[:, mask] / dense_weight_sum[mask]
    final_prob = v3b.sigmoid_np(final_logits)
    final_offsets = np.zeros_like(dense_offset_sum)
    final_offsets[:, :, mask] = dense_offset_sum[:, :, mask] / dense_weight_sum[mask]
    final_count_rate = np.zeros_like(dense_count_rate_sum)
    final_count_rate[:, mask] = dense_count_rate_sum[:, mask] / dense_weight_sum[mask]
    final_prob[:, ~valid_mask] = 0.0
    final_offsets[:, :, ~valid_mask] = 0.0
    final_count_rate[:, ~valid_mask] = 0.0
    return {
        "dense_prob": final_prob,                      # [4,H,W]
        "dense_offsets": final_offsets,                # [4,2,H,W]
        "dense_count_rate": final_count_rate,          # [4,H,W]
        "predicted_count_prior_by_bucket": final_count_rate[:, valid_mask].sum(axis=1),
        "patch_preds_by_bucket": np.asarray(patch_preds, dtype=np.float32),   # [P,4]
        "patch_trues_by_bucket": np.asarray(patch_trues, dtype=np.float32),   # [P,4]
        "validation_prob_by_bucket": final_prob[:, validation_rows, validation_cols],  # [4,N]
    }


def decode_bucket_candidates(
    *,
    dense_prob: np.ndarray,
    dense_offsets: np.ndarray,
    valid_mask: np.ndarray,
    config: LocationBackboneConfig,
    bucket_idx: int,
    predicted_count_prior: float,
) -> tuple[np.ndarray, dict[str, float]]:
    smooth = v3b.masked_gaussian_smooth(dense_prob, valid_mask, config.decode_smoothing_sigma_by_bucket_cells[bucket_idx])
    raw = v3b.extract_candidate_pool(
        dense_prob=smooth,
        dense_offsets=dense_offsets,
        valid_mask=valid_mask,
        threshold=float(config.decode_threshold_by_bucket[bucket_idx]),
        peak_window_size=int(config.decode_peak_window_by_bucket[bucket_idx]),
    )
    if len(raw) == 0:
        return np.zeros((0, 6), dtype=np.float32), {
            "raw_candidate_count_before_mask": 0.0,
            "candidate_count_after_mask": 0.0,
            "decoded_count_after_nms": 0.0,
            "count_budget": float(v3b.round_count_budget(predicted_count_prior, config.decode_count_rounding)),
            "effective_decode_threshold": float(config.decode_threshold_by_bucket[bucket_idx]),
        }
    refined = np.column_stack(
        [
            raw[:, 3],
            raw[:, 4],
            raw[:, 2],
            raw[:, 2],
            np.zeros((len(raw),), dtype=np.float32),
            np.zeros((len(raw),), dtype=np.float32),
        ]
    ).astype(np.float32, copy=False)
    refined = v3b.filter_candidates_to_valid_mask(refined, valid_mask)
    support_radius = max(1, int(config.decode_local_support_window_by_bucket_cells[bucket_idx]) // 2)
    for i in range(len(refined)):
        rr = int(np.rint(refined[i, 0]))
        cc = int(np.rint(refined[i, 1]))
        r0 = max(0, rr - support_radius)
        r1 = min(valid_mask.shape[0], rr + support_radius + 1)
        c0 = max(0, cc - support_radius)
        c1 = min(valid_mask.shape[1], cc + support_radius + 1)
        local_m = valid_mask[r0:r1, c0:c1]
        local_p = smooth[r0:r1, c0:c1]
        local_support = float(local_p[local_m].sum()) if local_m.any() else 0.0
        refined[i, 4] = local_support
        refined[i, 2] = float(refined[i, 3] * math.sqrt(local_support + 1e-6))
    budget = v3b.round_count_budget(float(predicted_count_prior), config.decode_count_rounding)
    effective_threshold = float(config.decode_threshold_by_bucket[bucket_idx])
    if config.decode_calibration_enabled and len(refined) > 0:
        # Optional threshold calibration for bucket-first decode:
        # pick a cutoff that approximately targets the count-prior budget.
        if budget <= 0:
            effective_threshold = 1.0 + 1e-6
        else:
            sorted_peak_probs = np.sort(refined[:, 3])[::-1]
            target_idx = min(len(sorted_peak_probs) - 1, max(0, budget - 1))
            effective_threshold = float(sorted_peak_probs[target_idx])
    thresholded = refined[refined[:, 3] >= effective_threshold]
    min_dist = float(config.decode_min_distance_by_bucket_cells[bucket_idx])
    decoded = v3b.nms_candidates(thresholded, min_dist)
    if config.decode_count_adjust_enabled:
        if len(decoded) > budget:
            decoded = decoded[np.argsort(-decoded[:, 2])][:budget]
        elif len(decoded) < budget:
            decoded = v3b.augment_candidates_to_budget(decoded, refined, target_budget=budget, min_distance_cells=min_dist)
    return decoded, {
        "raw_candidate_count_before_mask": float(len(raw)),
        "candidate_count_after_mask": float(len(refined)),
        "decoded_count_after_nms": float(len(decoded)),
        "count_budget": float(budget),
        "effective_decode_threshold": effective_threshold,
    }


def evaluate_bucket_cell_metrics(
    *,
    dense_prob: np.ndarray,
    valid_mask: np.ndarray,
    bucket_sites: np.ndarray,
    config: LocationBackboneConfig,
) -> dict[str, float]:
    # Bucket labels are defined on grouped positive cells in target creation;
    # evaluate cell-level ranking on the same grouped-cell support.
    y_bucket = np.zeros_like(valid_mask, dtype=bool)
    if len(bucket_sites):
        rr = np.rint(bucket_sites[:, 0]).astype(np.int64, copy=False)
        cc = np.rint(bucket_sites[:, 1]).astype(np.int64, copy=False)
        keep = (rr >= 0) & (rr < valid_mask.shape[0]) & (cc >= 0) & (cc < valid_mask.shape[1])
        if bool(keep.any()):
            y_bucket[rr[keep], cc[keep]] = True
    score = np.asarray(dense_prob[valid_mask], dtype=float)
    y_bucket_vec = y_bucket[valid_mask]
    out = {
        "location_average_precision": average_precision(y_bucket_vec, score),
        "location_recall_at_num_positives": recall_at_n(y_bucket_vec, score, int(max(1, y_bucket_vec.sum()))),
    }
    for n in config.top_n:
        out[f"location_recall_at_{int(n)}"] = recall_at_n(y_bucket_vec, score, int(n))
    return out


def weighted_mean(values: dict[int, float], weights: tuple[float, float, float, float]) -> float:
    num = 0.0
    den = 0.0
    for b in range(N_BUCKETS):
        v = values.get(b, math.nan)
        if math.isnan(v):
            continue
        w = float(weights[b])
        num += w * v
        den += w
    return num / den if den > 0 else math.nan


def evaluate_bucket_first_metrics(
    *,
    prepared: FoldPreparedDataV3C,
    stitched_outputs: dict[str, Any],
    config: LocationBackboneConfig,
) -> tuple[dict[str, float], dict[int, np.ndarray]]:
    bucket_metrics: dict[int, dict[str, float]] = {}
    bucket_candidates: dict[int, np.ndarray] = {}
    micro_cands = []
    micro_pos = []
    for b in range(N_BUCKETS):
        cands, dbg = decode_bucket_candidates(
            dense_prob=stitched_outputs["dense_prob"][b],
            dense_offsets=stitched_outputs["dense_offsets"][b],
            valid_mask=prepared.valid_mask,
            config=config,
            bucket_idx=b,
            predicted_count_prior=float(stitched_outputs["predicted_count_prior_by_bucket"][b]),
        )
        bucket_candidates[b] = cands
        cell_m = evaluate_bucket_cell_metrics(
            dense_prob=stitched_outputs["dense_prob"][b],
            valid_mask=prepared.valid_mask,
            bucket_sites=prepared.validation_sites_by_bucket[b],
            config=config,
        )
        sites = prepared.validation_sites_by_bucket[b]
        patch_preds = stitched_outputs["patch_preds_by_bucket"][:, b] if len(stitched_outputs["patch_preds_by_bucket"]) else np.asarray([])
        patch_trues = stitched_outputs["patch_trues_by_bucket"][:, b] if len(stitched_outputs["patch_trues_by_bucket"]) else np.asarray([])
        site_m = v3b.evaluate_site_metrics(
            cands,
            sites,
            config,  # type: ignore[arg-type]
            patch_preds,
            patch_trues,
            predicted_count_prior=float(stitched_outputs["predicted_count_prior_by_bucket"][b]),
        )
        m = {**cell_m, **site_m, **{f"debug_{k}": v for k, v in dbg.items()}}
        bucket_metrics[b] = m
        if len(cands):
            cands_aug = np.zeros((len(cands), 7), dtype=np.float32)
            cands_aug[:, :6] = cands
            cands_aug[:, 6] = float(b)
            micro_cands.append(cands_aug)
        if len(sites):
            micro_pos.append(sites)

    micro_candidates = np.concatenate(micro_cands, axis=0) if micro_cands else np.zeros((0, 7), dtype=np.float32)
    micro_positives = np.concatenate(micro_pos, axis=0) if micro_pos else np.zeros((0, 4), dtype=np.float32)
    patch_preds_by_bucket = np.asarray(stitched_outputs["patch_preds_by_bucket"], dtype=np.float32)
    patch_trues_by_bucket = np.asarray(stitched_outputs["patch_trues_by_bucket"], dtype=np.float32)
    micro_patch_preds = (
        patch_preds_by_bucket.sum(axis=1) if patch_preds_by_bucket.ndim == 2 and patch_preds_by_bucket.shape[1] == N_BUCKETS else np.asarray([])
    )
    micro_patch_trues = (
        patch_trues_by_bucket.sum(axis=1) if patch_trues_by_bucket.ndim == 2 and patch_trues_by_bucket.shape[1] == N_BUCKETS else np.asarray([])
    )

    # Micro site metrics are intentionally location-first across all buckets.
    # Bucket identity is kept for diagnostics but not enforced in matching.
    micro_m = v3b.evaluate_site_metrics(
        micro_candidates[:, :6],
        micro_positives,
        config,  # type: ignore[arg-type]
        micro_patch_preds,
        micro_patch_trues,
        predicted_count_prior=float(stitched_outputs["predicted_count_prior_by_bucket"].sum()),
    )

    flat: dict[str, float] = {}
    for b in range(N_BUCKETS):
        for k, v in bucket_metrics[b].items():
            flat[f"{BUCKET_NAMES[b]}_{k}"] = float(v)
    for k, v in micro_m.items():
        flat[f"micro_{k}"] = float(v)

    f1_1000 = {b: bucket_metrics[b].get("weighted_f1_1000m", math.nan) for b in range(N_BUCKETS)}
    f1_2000 = {b: bucket_metrics[b].get("weighted_f1_2000m", math.nan) for b in range(N_BUCKETS)}
    dist_med = {b: bucket_metrics[b].get("site_nearest_dist_median", math.nan) for b in range(N_BUCKETS)}
    calib = {}
    for b in range(N_BUCKETS):
        ratio = bucket_metrics[b].get("decoded_count_calibration_ratio", math.nan)
        calib[b] = math.exp(-abs(math.log(ratio + 1e-6))) if not math.isnan(ratio) else math.nan
    weighted_macro_f1_1000 = weighted_mean(f1_1000, config.bucket_metric_weights)
    weighted_macro_f1_2000 = weighted_mean(f1_2000, config.bucket_metric_weights)
    weighted_macro_dist_med = weighted_mean(dist_med, config.bucket_metric_weights)
    weighted_count_calib = weighted_mean(calib, config.bucket_metric_weights)
    micro_f1_1000 = micro_m.get("weighted_f1_1000m", micro_m.get("site_f1_1000m", math.nan))
    micro_f1_2000 = micro_m.get("weighted_f1_2000m", micro_m.get("site_f1_2000m", math.nan))
    flat["weighted_macro_f1_1000m"] = weighted_macro_f1_1000
    flat["weighted_macro_f1_2000m"] = weighted_macro_f1_2000
    flat["weighted_macro_median_distance"] = weighted_macro_dist_med
    flat["weighted_count_calibration_score"] = weighted_count_calib
    flat["micro_f1_1000m"] = micro_f1_1000
    flat["micro_f1_2000m"] = micro_f1_2000
    flat["v3c_model_selection_score"] = (
        0.35 * (0.0 if math.isnan(weighted_macro_f1_1000) else weighted_macro_f1_1000)
        + 0.25 * (0.0 if math.isnan(weighted_macro_f1_2000) else weighted_macro_f1_2000)
        + 0.15 * (0.0 if math.isnan(micro_f1_1000) else micro_f1_1000)
        + 0.10 * (0.0 if math.isnan(micro_f1_2000) else micro_f1_2000)
        + 0.10 * math.exp(-(2000.0 if math.isnan(weighted_macro_dist_med) else weighted_macro_dist_med) / 2000.0)
        + 0.05 * (0.0 if math.isnan(weighted_count_calib) else weighted_count_calib)
    )
    return flat, bucket_candidates


def save_bucket_artifacts(
    out_dir: Path,
    *,
    prepared: FoldPreparedDataV3C,
    stitched_outputs: dict[str, Any],
    bucket_candidates: dict[int, np.ndarray],
    config: LocationBackboneConfig,
) -> None:
    if not config.save_validation_artifacts:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for b, name in enumerate(BUCKET_NAMES):
        v3b.save_plot_heatmap(
            out_dir / f"heldout_prob_{name}.png",
            dense_map=stitched_outputs["dense_prob"][b],
            valid_mask=prepared.valid_mask,
            grid_resolution_m=config.grid_resolution_m,
            title=f"Held-out probability ({name})",
            colorbar_label="Probability",
        )
        v3b.save_plot_overlay(
            out_dir / f"heldout_pred_vs_actual_{name}.png",
            pred_rows=bucket_candidates[b][:, 0] if len(bucket_candidates[b]) else np.asarray([], dtype=np.float32),
            pred_cols=bucket_candidates[b][:, 1] if len(bucket_candidates[b]) else np.asarray([], dtype=np.float32),
            true_rows=prepared.validation_sites_by_bucket[b][:, 0] if len(prepared.validation_sites_by_bucket[b]) else np.asarray([], dtype=np.float32),
            true_cols=prepared.validation_sites_by_bucket[b][:, 1] if len(prepared.validation_sites_by_bucket[b]) else np.asarray([], dtype=np.float32),
            grid_resolution_m=config.grid_resolution_m,
            title=f"Predicted vs actual ({name})",
        )
    all_cands = np.concatenate([bucket_candidates[b][:, :2] for b in range(N_BUCKETS) if len(bucket_candidates[b])], axis=0) if any(
        len(bucket_candidates[b]) for b in range(N_BUCKETS)
    ) else np.zeros((0, 2), dtype=np.float32)
    all_pos = np.concatenate([prepared.validation_sites_by_bucket[b][:, :2] for b in range(N_BUCKETS) if len(prepared.validation_sites_by_bucket[b])], axis=0) if any(
        len(prepared.validation_sites_by_bucket[b]) for b in range(N_BUCKETS)
    ) else np.zeros((0, 2), dtype=np.float32)
    v3b.save_plot_overlay(
        out_dir / "heldout_pred_vs_actual_all_buckets.png",
        pred_rows=all_cands[:, 0],
        pred_cols=all_cands[:, 1],
        true_rows=all_pos[:, 0],
        true_cols=all_pos[:, 1],
        grid_resolution_m=config.grid_resolution_m,
        title="Predicted vs actual (all buckets)",
    )
    if v3b.MATPLOTLIB_AVAILABLE:
        fig, ax = v3b.plt.subplots(figsize=(10, 10))
        colors = ("tab:green", "tab:blue", "tab:orange", "tab:red")
        for b, name in enumerate(BUCKET_NAMES):
            cands = bucket_candidates[b]
            if len(cands):
                v3b._scatter_xy(ax, cands[:, 0], cands[:, 1], config.grid_resolution_m, s=16.0, alpha=0.75, marker="x", c=colors[b], label=name)
        ax.set_title("Held-out bucket overlay")
        ax.set_xlabel("X (km)")
        ax.set_ylabel("Y (km)")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(out_dir / "heldout_bucket_overlay.png", dpi=220)
        v3b.plt.close(fig)


def format_metric(v: float | None) -> str:
    return v3b.format_metric_value(v)


def log_epoch_tables(
    *,
    epoch: int,
    fold_id: int,
    stage: str,
    frozen: bool,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    learning_rates: dict[str, float],
) -> None:
    lines = [
        f"epoch={epoch} holdout_fold={fold_id} stage={stage} frozen={'yes' if frozen else 'no'}",
        "train losses by bucket:",
        "bucket      heatmap      offset      count",
    ]
    for name in BUCKET_NAMES:
        lines.append(
            f"{name:<8}  {format_metric(train_metrics.get(f'train_heatmap_{name}')):>10}  "
            f"{format_metric(train_metrics.get(f'train_offset_{name}')):>10}  "
            f"{format_metric(train_metrics.get(f'train_count_{name}')):>10}"
        )
    lines.append(
        f"total      heatmap={format_metric(train_metrics.get('train_heatmap'))} "
        f"offset={format_metric(train_metrics.get('train_offset'))} "
        f"count={format_metric(train_metrics.get('train_count'))} "
        f"aux={format_metric(train_metrics.get('train_aux'))} total={format_metric(train_metrics.get('train_total'))}"
    )
    lines.append("val metrics:")
    lines.append("bucket      ap         f1_1000     f1_2000     dist_med    decoded   true      calib")
    for name in BUCKET_NAMES:
        lines.append(
            f"{name:<8}  {format_metric(val_metrics.get(f'{name}_location_average_precision')):>10}  "
            f"{format_metric(val_metrics.get(f'{name}_weighted_f1_1000m')):>10}  "
            f"{format_metric(val_metrics.get(f'{name}_weighted_f1_2000m')):>10}  "
            f"{format_metric(val_metrics.get(f'{name}_site_nearest_dist_median')):>10}  "
            f"{format_metric(val_metrics.get(f'{name}_decoded_candidate_count')):>8}  "
            f"{format_metric(val_metrics.get(f'{name}_actual_positive_cell_count')):>8}  "
            f"{format_metric(val_metrics.get(f'{name}_decoded_count_calibration_ratio')):>8}"
        )
    lines.append(
        "weighted_macro  "
        f"f1_1000={format_metric(val_metrics.get('weighted_macro_f1_1000m'))} "
        f"f1_2000={format_metric(val_metrics.get('weighted_macro_f1_2000m'))} "
        f"dist_med={format_metric(val_metrics.get('weighted_macro_median_distance'))}"
    )
    lines.append(
        "micro          "
        f"f1_1000={format_metric(val_metrics.get('micro_f1_1000m'))} "
        f"f1_2000={format_metric(val_metrics.get('micro_f1_2000m'))} "
        f"score={format_metric(val_metrics.get('v3c_model_selection_score'))}"
    )
    lines.append(f"learning_rates: {v3b.format_learning_rates(learning_rates)}")
    LOGGER.info("\n".join(lines))


def validate_prepared_fold(
    *,
    model: AutoencoderBackboneLocationModelV3C,
    prepared: FoldPreparedDataV3C,
    config: LocationBackboneConfig,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, Any], dict[int, np.ndarray], pd.DataFrame]:
    stitched = predict_validation_stitched_v3c(
        model,
        all_features=prepared.all_features,
        all_rows=np.concatenate([prepared.train_rows, prepared.validation_rows]).astype(np.int32, copy=False),
        all_cols=np.concatenate([prepared.train_cols, prepared.validation_cols]).astype(np.int32, copy=False),
        validation_rows=prepared.validation_rows,
        validation_cols=prepared.validation_cols,
        topology=prepared.topology,
        config=config,
        center_weight=prepared.center_weight,
        validation_sites_by_bucket=prepared.validation_sites_by_bucket,
        valid_mask=prepared.valid_mask,
        device=device,
    )
    metrics, bucket_candidates = evaluate_bucket_first_metrics(prepared=prepared, stitched_outputs=stitched, config=config)
    pred_frame = pd.DataFrame(
        {
            "row_id": prepared.validation.index.to_numpy(),
            "fold_id": int(prepared.fold_id),
            **{
                f"prob_{BUCKET_NAMES[b]}": stitched["validation_prob_by_bucket"][b].astype(np.float32, copy=False)
                for b in range(N_BUCKETS)
            },
        }
    )
    return metrics, stitched, bucket_candidates, pred_frame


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
) -> v3b.FoldTrainingResult:
    fold_dir = run_dir / f"fold_{fold_id}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    v3b.set_random_seed(config.random_seed + fold_id * 1009)
    prepared = prepare_fold_data(
        df=df,
        folds=folds,
        feature_columns=feature_columns,
        checkpoint=checkpoint,
        config=config,
        fold_id=fold_id,
    )
    dataset = build_dataset_from_prepared(prepared, config)
    if len(dataset) == 0:
        raise RuntimeError(f"Fold {fold_id} produced no training patches")
    loader = make_training_loader(dataset, config=config, fold_id=fold_id, device=device)
    model_kwargs = model_kwargs_from_config(config, feature_channels=len(feature_columns), checkpoint=checkpoint)
    model = AutoencoderBackboneLocationModelV3C(**model_kwargs).to(device)
    if checkpoint is not None and config.pretrained_checkpoint is not None:
        v3b.load_pretrained_encoder(model, checkpoint, checkpoint_path=config.pretrained_checkpoint)

    use_amp = bool(config.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    center_weight = torch.from_numpy(prepared.center_weight).to(device)

    best_epoch = -1
    best_score = -math.inf
    best_ap = -math.inf
    best_metrics: dict[str, float] | None = None
    best_predictions: pd.DataFrame | None = None
    history: list[dict[str, float]] = []
    optimizer_stage = ""
    epochs_without_improvement = 0
    optimizer: torch.optim.Optimizer | None = None
    for epoch in range(1, max(1, int(config.epochs)) + 1):
        frozen = epoch <= max(0, int(config.freeze_backbone_epochs))
        stage = "decoder_only" if frozen else "joint"
        if stage != optimizer_stage:
            optimizer_stage = stage
            v3b.set_backbone_frozen(model, frozen)
            optimizer = v3b.make_optimizer(model, config, include_encoder=not frozen)  # type: ignore[arg-type]
        assert optimizer is not None
        v3b.set_backbone_frozen(model, frozen)
        v3b.apply_epoch_learning_rates(optimizer, config=config, epoch=epoch, backbone_frozen=frozen)  # type: ignore[arg-type]
        train_metrics = run_train_epoch(
            model,
            loader,
            epoch=epoch,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            center_weight=center_weight,
            config=config,
            backbone_frozen=frozen,
        )
        val_metrics, stitched, bucket_candidates, pred_frame = validate_prepared_fold(
            model=model,
            prepared=prepared,
            config=config,
            device=device,
        )
        score = float(val_metrics.get("v3c_model_selection_score", math.nan))
        ap_weighted = float(val_metrics.get("weighted_macro_f1_1000m", math.nan))
        row = {
            "epoch": float(epoch),
            "fold_id": float(fold_id),
            "holdout_fold_id": float(fold_id),
            "backbone_frozen": float(frozen),
            "val_score": score,
            "val_ap": ap_weighted,
            **train_metrics,
            **val_metrics,
            **v3b.optimizer_learning_rates(optimizer),
        }
        history.append(row)
        improved = (not math.isfinite(best_score)) or (math.isfinite(score) and score > best_score + 1e-12)
        if improved:
            best_epoch = epoch
            best_score = score
            best_ap = ap_weighted
            best_metrics = dict(val_metrics)
            best_predictions = pred_frame
            epochs_without_improvement = 0
            if config.save_validation_artifacts:
                save_bucket_artifacts(
                    fold_dir,
                    prepared=prepared,
                    stitched_outputs=stitched,
                    bucket_candidates=bucket_candidates,
                    config=config,
                )
            v3b.save_supervised_checkpoint(
                fold_dir / "best_by_validation_score.pt",
                model=model,  # type: ignore[arg-type]
                optimizer=optimizer,
                scheduler=None,
                optimizer_stage=optimizer_stage,
                config=config,  # type: ignore[arg-type]
                feature_columns=feature_columns,
                normalizer=prepared.normalizer,
                fold_id=fold_id,
                epoch=epoch,
                best_epoch=best_epoch,
                best_validation_score=best_score,
                best_validation_ap=best_ap,
                best_validation_loss=-best_score,
                history=history,
                metrics=val_metrics,
                pretrained_metadata={"loaded": checkpoint is not None},
                topology=prepared.topology,
                masks_metadata={
                    "train_rows": len(prepared.train),
                    "validation_rows": len(prepared.validation),
                    "buffer_excluded_rows": int(prepared.masks.buffer_excluded_mask.sum()),
                },
            )
        else:
            epochs_without_improvement += 1
        v3b.save_supervised_checkpoint(
            fold_dir / "latest_checkpoint.pt",
            model=model,  # type: ignore[arg-type]
            optimizer=optimizer,
            scheduler=None,
            optimizer_stage=optimizer_stage,
            config=config,  # type: ignore[arg-type]
            feature_columns=feature_columns,
            normalizer=prepared.normalizer,
            fold_id=fold_id,
            epoch=epoch,
            best_epoch=best_epoch,
            best_validation_score=best_score,
            best_validation_ap=best_ap,
            best_validation_loss=-best_score,
            history=history,
            metrics=val_metrics,
            pretrained_metadata={"loaded": checkpoint is not None},
            topology=prepared.topology,
            masks_metadata={
                "train_rows": len(prepared.train),
                "validation_rows": len(prepared.validation),
                "buffer_excluded_rows": int(prepared.masks.buffer_excluded_mask.sum()),
            },
        )
        if config.log_every > 0 and epoch % config.log_every == 0:
            log_epoch_tables(
                epoch=epoch,
                fold_id=fold_id,
                stage=optimizer_stage,
                frozen=frozen,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                learning_rates=v3b.optimizer_learning_rates(optimizer),
            )
        if epochs_without_improvement >= max(1, int(config.early_stopping_patience)):
            break

    if best_metrics is None:
        best_metrics = {}
    best_metrics.update(
        {
            "fold_id": float(fold_id),
            "best_epoch": float(best_epoch),
            "best_validation_score": float(best_score),
            "best_validation_ap": float(best_ap),
            "train_rows": float(len(prepared.train)),
            "validation_rows": float(len(prepared.validation)),
        }
    )
    v3b.write_metrics_artifacts(fold_dir, "fold_metrics", best_metrics)
    if config.save_validation_predictions and best_predictions is not None:
        v3b.write_validation_predictions(fold_dir / "validation_predictions.parquet", best_predictions)
    return v3b.FoldTrainingResult(
        fold_id=fold_id,
        metrics=best_metrics,
        history=history,
        best_epoch=best_epoch,
        best_validation_score=best_score,
        best_validation_ap=best_ap,
        fold_dir=fold_dir,
    )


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
    # Rotating mode remains optional and off by default, preserved from v3b.
    rotating_dir = run_dir / "rotating_holdout"
    rotating_dir.mkdir(parents=True, exist_ok=True)
    fold_ids = v3b.folds_to_run(config)  # type: ignore[arg-type]
    prepared_by_fold: dict[int, FoldPreparedDataV3C] = {}
    loaders: dict[int, DataLoader] = {}
    for fold_id in fold_ids:
        p = prepare_fold_data(
            df=df,
            folds=folds,
            feature_columns=feature_columns,
            checkpoint=checkpoint,
            config=config,
            fold_id=fold_id,
        )
        prepared_by_fold[fold_id] = p
        ds = build_dataset_from_prepared(p, config)
        loaders[fold_id] = make_training_loader(ds, config=config, fold_id=fold_id, device=device)
    model_kwargs = model_kwargs_from_config(config, feature_channels=len(feature_columns), checkpoint=checkpoint)
    model = AutoencoderBackboneLocationModelV3C(**model_kwargs).to(device)
    if checkpoint is not None and config.pretrained_checkpoint is not None:
        v3b.load_pretrained_encoder(model, checkpoint, checkpoint_path=config.pretrained_checkpoint)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(config.use_amp and device.type == "cuda"))
    history = []
    cycle_history = []
    best_cycle_score = -math.inf
    cycles_wo = 0
    optimizer: torch.optim.Optimizer | None = None
    stage = ""
    center_weight = torch.from_numpy(next(iter(prepared_by_fold.values())).center_weight).to(device)
    for epoch in range(1, max(1, int(config.epochs)) + 1):
        holdout = fold_ids[(epoch - 1) % len(fold_ids)]
        prepared = prepared_by_fold[holdout]
        frozen = epoch <= max(0, int(config.freeze_backbone_epochs))
        desired = "decoder_only" if frozen else "joint"
        if desired != stage:
            stage = desired
            v3b.set_backbone_frozen(model, frozen)
            optimizer = v3b.make_optimizer(model, config, include_encoder=not frozen)  # type: ignore[arg-type]
        assert optimizer is not None
        v3b.set_backbone_frozen(model, frozen)
        v3b.apply_epoch_learning_rates(optimizer, config=config, epoch=epoch, backbone_frozen=frozen)  # type: ignore[arg-type]
        train_m = run_train_epoch(
            model,
            loaders[holdout],
            epoch=epoch,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            center_weight=center_weight,
            config=config,
            backbone_frozen=frozen,
        )
        val_m, stitched, bucket_cands, pred_frame = validate_prepared_fold(model=model, prepared=prepared, config=config, device=device)
        row = {
            "epoch": float(epoch),
            "holdout_fold_id": float(holdout),
            "val_score": float(val_m.get("v3c_model_selection_score", math.nan)),
            **train_m,
            **val_m,
            **v3b.optimizer_learning_rates(optimizer),
        }
        history.append(row)
        if config.save_validation_predictions:
            v3b.write_validation_predictions(rotating_dir / f"fold_{holdout}" / "validation_predictions.parquet", pred_frame)
        if config.save_validation_artifacts:
            save_bucket_artifacts(rotating_dir / f"fold_{holdout}", prepared=prepared, stitched_outputs=stitched, bucket_candidates=bucket_cands, config=config)
        if epoch % len(fold_ids) == 0:
            block = history[-len(fold_ids):]
            cycle_score = float(np.nanmean([r.get("val_score", math.nan) for r in block]))
            cycle_idx = epoch // len(fold_ids)
            cycle_history.append({"cycle_index": float(cycle_idx), "cycle_avg_val_score": cycle_score})
            if cycle_score > best_cycle_score + 1e-12:
                best_cycle_score = cycle_score
                cycles_wo = 0
                v3b.save_supervised_checkpoint(
                    rotating_dir / "best_by_cycle_average.pt",
                    model=model,  # type: ignore[arg-type]
                    optimizer=optimizer,
                    scheduler=None,
                    optimizer_stage=stage,
                    config=config,  # type: ignore[arg-type]
                    feature_columns=feature_columns,
                    normalizer=prepared.normalizer,
                    fold_id=holdout,
                    epoch=epoch,
                    best_epoch=epoch,
                    best_validation_score=best_cycle_score,
                    best_validation_ap=best_cycle_score,
                    best_validation_loss=-best_cycle_score,
                    history=history,
                    metrics=cycle_history[-1],
                    pretrained_metadata={"loaded": checkpoint is not None},
                    topology=prepared.topology,
                    masks_metadata={"rotating_holdout": True, "cycle_index": cycle_idx},
                )
            else:
                cycles_wo += 1
            if cycles_wo >= max(1, int(config.early_stopping_patience)):
                break
    v3b.write_rows_csv(rotating_dir / "training_history.csv", history)
    v3b.write_rows_csv(rotating_dir / "cycle_history.csv", cycle_history)
    return {
        "run_dir": str(rotating_dir),
        "mode": "rotating_holdout",
        "best_cycle_score": float(best_cycle_score),
        "fold_rotation_order": list(fold_ids),
    }


def run_cross_validation(config: LocationBackboneConfig) -> dict[str, Any]:
    validate_config(config)
    v3b.set_random_seed(config.random_seed)
    run_dir = config.output_dir / config.experiment_name if config.experiment_name else config.output_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    device = select_torch_device()
    checkpoint = None
    if config.pretrained_checkpoint is not None:
        checkpoint = load_trusted_checkpoint(config.pretrained_checkpoint, map_location=device)

    df = load_training_table(config.training_table)
    feature_columns = v3b.select_feature_columns(df, config=config, checkpoint=checkpoint)  # type: ignore[arg-type]
    benchmark_config = v3b.make_benchmark_config(config)  # type: ignore[arg-type]
    folds = get_or_create_fold_assignments(df, benchmark_config)
    fold_summary = summarize_folds(folds)
    fold_summary.to_csv(run_dir / "fold_summary.csv", index=False)
    fold_ids = v3b.folds_to_run(config)  # type: ignore[arg-type]
    LOGGER.info("Selected folds: %s", fold_ids)
    LOGGER.info("Fold summary:\n%s", fold_summary.to_string(index=False))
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
        v3b.write_text_atomic(run_dir / "run_result.json", json.dumps(v3b.to_jsonable(result), indent=2, sort_keys=True))
        return result

    results = []
    for fold_id in fold_ids:
        results.append(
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
    fold_metrics = [r.metrics for r in results]
    metrics_df = pd.DataFrame(fold_metrics)
    summary_df = summarize_metric_table(metrics_df)
    metrics_df.to_csv(run_dir / "fold_metrics.csv", index=False)
    summary_df.to_csv(run_dir / "aggregate_metrics.csv", index=False)
    result = {
        "run_dir": str(run_dir),
        "folds_run": list(fold_ids),
        "best_score_mean": float(metrics_df["v3c_model_selection_score"].mean(skipna=True)) if not metrics_df.empty else math.nan,
    }
    v3b.write_text_atomic(run_dir / "run_result.json", json.dumps(v3b.to_jsonable(result), indent=2, sort_keys=True))
    return result


def validate_config(config: LocationBackboneConfig) -> None:
    if not config.training_table.exists():
        raise FileNotFoundError(f"Training table not found: {config.training_table}")
    if config.pretrained_checkpoint is not None and not config.pretrained_checkpoint.exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {config.pretrained_checkpoint}")
    if config.patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if config.train_patch_stride <= 0 or config.inference_patch_stride <= 0:
        raise ValueError("patch strides must be positive")
    if config.n_folds <= 0:
        raise ValueError("n_folds must be positive")
    if len(config.bucket_loss_weights) != N_BUCKETS or len(config.bucket_metric_weights) != N_BUCKETS:
        raise ValueError("bucket weights must have 4 values")
    if len(config.target_sigma_by_bucket_m) != N_BUCKETS or len(config.supervision_radius_by_bucket_m) != N_BUCKETS:
        raise ValueError("bucket sigma/radius lists must have 4 values")
    if len(config.decode_threshold_by_bucket) != N_BUCKETS:
        raise ValueError("decode_threshold_by_bucket must have 4 values")


def serialize_config(config: LocationBackboneConfig) -> dict[str, Any]:
    return v3b.to_jsonable(asdict(config))


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_fold_ids(value: str | None) -> tuple[int, ...] | None:
    return v3b.parse_fold_ids(value)


def parse_num_folds_to_run(value: str | None) -> int | None:
    return v3b.parse_num_folds_to_run(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--training-table", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--fold-assignment-path", type=Path, default=None)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--pretrained-checkpoint", type=Path, default=None)
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument("--n-folds", type=int, default=None)
    parser.add_argument("--num-folds-to-run", default=None)
    parser.add_argument("--selected-fold-ids", default=None)
    parser.add_argument("--rotating-holdout-enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--inference-batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--encoder-learning-rate", type=float, default=None)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--save-validation-artifacts", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--save-validation-predictions", action=argparse.BooleanOptionalAction, default=None)
    return parser


def config_from_args(args: argparse.Namespace) -> LocationBackboneConfig:
    values = load_config(args.config)
    overrides = {
        "training_table": args.training_table,
        "output_dir": args.output_dir,
        "fold_assignment_path": args.fold_assignment_path,
        "experiment_name": args.experiment_name,
        "pretrained_checkpoint": args.pretrained_checkpoint,
        "n_folds": args.n_folds,
        "num_folds_to_run": parse_num_folds_to_run(args.num_folds_to_run) if args.num_folds_to_run is not None else None,
        "selected_fold_ids": parse_fold_ids(args.selected_fold_ids),
        "rotating_holdout_enabled": args.rotating_holdout_enabled,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "inference_batch_size": args.inference_batch_size,
        "learning_rate": args.learning_rate,
        "encoder_learning_rate": args.encoder_learning_rate,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "log_every": args.log_every,
        "save_validation_artifacts": args.save_validation_artifacts,
        "save_validation_predictions": args.save_validation_predictions,
    }
    for k, v in overrides.items():
        if v is not None:
            values[k] = v
    if args.random_init:
        values["pretrained_checkpoint"] = None
    for key in ("training_table", "output_dir", "pretrained_checkpoint"):
        if key in values and values[key] not in (None, ""):
            values[key] = Path(values[key]).expanduser()
    if "selected_fold_ids" in values and values["selected_fold_ids"] is not None and isinstance(values["selected_fold_ids"], str):
        values["selected_fold_ids"] = parse_fold_ids(values["selected_fold_ids"])
    if "num_folds_to_run" in values and isinstance(values["num_folds_to_run"], str):
        values["num_folds_to_run"] = parse_num_folds_to_run(values["num_folds_to_run"])
    return LocationBackboneConfig(**values)


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args)
    result = run_cross_validation(config)
    print(json.dumps(v3b.to_jsonable(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        LOGGER.error("Interrupted")
        raise SystemExit(130)
