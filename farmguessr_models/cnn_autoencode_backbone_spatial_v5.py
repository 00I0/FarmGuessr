"""Dense gridded animal-mass field model (v5).

v5 predicts total animal counts per grid cell by actual farm/animal type
channels. It reuses the v3c fold, normalization, patch, valid-mask, and
pretrained encoder infrastructure, but removes farm-point decoding, NMS, and
farm-size bucket logic.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import logging
import math
import sys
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
    get_or_create_fold_assignments,
    load_training_table,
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
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cnn_autoencode_backbone_spatial_v5"
DEFAULT_TRAINING_TABLE = PROJECT_ROOT / "outputs" / "ml_prepared" / "training_ml_prepared_grid_level_200m_mass.parquet"
WIDE_TARGET_PREFIX = "animal_count_"
EPS = 1e-8


@dataclass
class LocationMassFieldConfig:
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
    resume_from: Path | None = None
    use_checkpoint_normalization: bool = True
    patch_size: int = 160
    train_patch_stride: int = 40
    inference_patch_stride: int = 80
    base_channels: int = 32
    latent_channels: int = 64
    depth: int = 4
    encoder_channel_multiplier: float = 1.0
    decoder_stage_channels: tuple[int, int, int, int] = (64, 48, 32, 24)
    shared_decoder_stages: int = 2
    branch_decoder_channels: tuple[int, ...] = (32, 24)
    dropout: float = 0.10
    branch_dropout: float = 0.10

    farm_type_column: str = "farm_type"
    animal_count_column: str = "herd_size"
    farm_type_categories: tuple[str, ...] | None = None
    wide_target_prefix: str = WIDE_TARGET_PREFIX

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
    occupancy_loss_weight: float = 1.0
    positive_mass_loss_weight: float = 0.50
    zero_mass_loss_weight: float = 0.05
    patch_mass_loss_weight: float = 0.25
    dense_patch_mass_loss_weight: float = 0.10
    channel_loss_weights: tuple[float, ...] | None = None
    channel_metric_weights: tuple[float, ...] | None = None
    center_weight_sigma_fraction: float = 0.25
    mass_log_inference_max: float = 16.0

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
    save_epoch_checkpoints: bool = False
    save_validation_predictions: bool = True
    save_validation_artifacts: bool = True
    artifact_scatter_sample_size: int = 100_000
    log_every: int = 1
    git_label: str | None = None
    require_clean_git: bool = False


@dataclass(frozen=True)
class ChannelTargetSpec:
    categories: tuple[str, ...]
    wide_columns: tuple[str, ...] | None
    mode: str


@dataclass(frozen=True)
class FoldPreparedDataV5:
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
    train_mass_grid: np.ndarray
    validation_mass_grid: np.ndarray
    train_groups: v3b.PatchGroups
    center_weight: np.ndarray
    channel_names: tuple[str, ...]


@dataclass(frozen=True)
class MassFieldLossOutputV5:
    total_loss: torch.Tensor
    occupancy_loss: torch.Tensor
    positive_mass_loss: torch.Tensor
    zero_mass_loss: torch.Tensor
    patch_mass_loss: torch.Tensor
    dense_patch_mass_loss: torch.Tensor
    occupancy_per_channel: torch.Tensor
    positive_mass_per_channel: torch.Tensor
    zero_mass_per_channel: torch.Tensor
    patch_mass_per_channel: torch.Tensor
    dense_patch_mass_per_channel: torch.Tensor


@dataclass(frozen=True)
class EncoderFeatureMaps:
    skip40: torch.Tensor
    skip20: torch.Tensor
    latent: torch.Tensor


def configure_logging() -> None:
    v3b.configure_logging()


def sanitize_name(value: str) -> str:
    import re

    return re.sub(r"[^0-9a-zA-Z]+", "_", str(value).strip().lower()).strip("_") or "channel"


def parse_csv_tuple(value: str | None, *, cast: type = str) -> tuple[Any, ...] | None:
    if value is None or str(value).strip() == "":
        return None
    return tuple(cast(part.strip()) for part in str(value).split(",") if part.strip())


def likely_columns(df: pd.DataFrame, tokens: tuple[str, ...]) -> list[str]:
    return [c for c in df.columns if any(t in c.lower() for t in tokens)][:40]


def infer_channel_spec(
    df: pd.DataFrame,
    config: LocationMassFieldConfig,
    *,
    checkpoint: dict[str, Any] | None,
) -> ChannelTargetSpec:
    saved_categories = None
    if checkpoint is not None:
        saved_categories = checkpoint.get("farm_type_categories") or checkpoint.get("channel_names")
    if saved_categories is not None:
        categories = tuple(str(v) for v in saved_categories)
        wide_cols = tuple(f"{config.wide_target_prefix}{sanitize_name(v)}" for v in categories)
        existing = tuple(col for col in wide_cols if col in df.columns)
        if len(existing) == len(categories):
            return ChannelTargetSpec(categories=categories, wide_columns=existing, mode="wide")
        if config.farm_type_column in df.columns and config.animal_count_column in df.columns:
            return ChannelTargetSpec(categories=categories, wide_columns=None, mode="long")
        missing = [col for col in wide_cols if col not in df.columns]
        raise ValueError(
            "Saved farm_type_categories cannot be enforced because required target columns are missing. "
            f"Missing wide columns={missing[:20]}; configured long columns="
            f"{config.farm_type_column!r}/{config.animal_count_column!r}."
        )

    configured = config.farm_type_categories
    if configured is not None:
        categories = tuple(str(v) for v in configured)
        wide_cols = tuple(f"{config.wide_target_prefix}{sanitize_name(v)}" for v in categories)
        if all(col in df.columns for col in wide_cols):
            return ChannelTargetSpec(categories=categories, wide_columns=wide_cols, mode="wide")
        if config.farm_type_column in df.columns and config.animal_count_column in df.columns:
            return ChannelTargetSpec(categories=categories, wide_columns=None, mode="long")

    wide_cols = tuple(sorted(c for c in df.columns if c.startswith(config.wide_target_prefix)))
    if wide_cols:
        categories = tuple(c.removeprefix(config.wide_target_prefix) for c in wide_cols)
        return ChannelTargetSpec(categories=categories, wide_columns=wide_cols, mode="wide")

    missing = [c for c in (config.farm_type_column, config.animal_count_column) if c not in df.columns]
    if missing:
        raise ValueError(
            "Configured farm type / animal count columns are missing: "
            f"{missing}. Likely farm/type columns={likely_columns(df, ('farm', 'type', 'animal', 'herd'))}; "
            f"likely count/mass columns={likely_columns(df, ('count', 'size', 'mass', 'animal', 'herd'))}."
        )
    categories = tuple(sorted(str(v) for v in df[config.farm_type_column].dropna().unique()))
    if not categories:
        raise ValueError(f"No non-null categories found in {config.farm_type_column!r}")
    return ChannelTargetSpec(categories=categories, wide_columns=None, mode="long")


def target_columns_for_spec(spec: ChannelTargetSpec, config: LocationMassFieldConfig) -> set[str]:
    cols = set(spec.wide_columns or ())
    cols.update({config.farm_type_column, config.animal_count_column})
    return cols


def table_for_fold_assignment(
    df: pd.DataFrame,
    *,
    target_spec: ChannelTargetSpec,
    config: LocationMassFieldConfig,
) -> pd.DataFrame:
    """Provide benchmark fold helper with legacy positive/mass columns if absent."""

    if {"herd_type_label", "herd_size"}.issubset(df.columns):
        return df
    result = df.copy()
    if target_spec.mode == "wide" and target_spec.wide_columns is not None:
        mass = result.loc[:, list(target_spec.wide_columns)].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1)
    elif config.animal_count_column in result.columns:
        mass = pd.to_numeric(result[config.animal_count_column], errors="coerce").fillna(0.0)
    else:
        mass = pd.Series(0.0, index=result.index)
    result["herd_size"] = mass.clip(lower=0.0)
    result["herd_type_label"] = np.where(result["herd_size"].to_numpy(dtype=float) > 0.0, "animal_mass", "no_herd")
    return result


def select_feature_columns_v5(
    df: pd.DataFrame,
    *,
    config: LocationMassFieldConfig,
    checkpoint: dict[str, Any] | None,
    target_spec: ChannelTargetSpec,
) -> tuple[str, ...]:
    checkpoint_columns = None
    if checkpoint is not None and checkpoint.get("feature_columns") is not None:
        checkpoint_columns = tuple(str(column) for column in checkpoint["feature_columns"])
    if checkpoint_columns:
        missing = [column for column in checkpoint_columns if column not in df.columns]
        if missing:
            raise ValueError(f"Checkpoint feature columns are missing from training table: {missing[:20]}")
        leaked = sorted(set(checkpoint_columns).intersection(target_columns_for_spec(target_spec, config)))
        leaked += [column for column in checkpoint_columns if column.startswith(config.wide_target_prefix)]
        if leaked:
            raise ValueError(f"Checkpoint feature columns include animal-count targets: {leaked[:20]}")
        return checkpoint_columns

    excluded = set(v3b.FORBIDDEN_FEATURE_COLUMNS) | {config.group_column} | target_columns_for_spec(target_spec, config)
    columns = [
        column
        for column in df.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(df[column])
    ]
    leaked = [c for c in columns if c.startswith(config.wide_target_prefix)]
    if leaked:
        raise ValueError(f"Animal-count target columns leaked into features: {leaked[:20]}")
    if not columns:
        raise ValueError("No usable numeric feature columns remain after target/leakage filtering")
    return tuple(columns)


def build_mass_grid(
    df_split: pd.DataFrame,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    shape: tuple[int, int],
    target_spec: ChannelTargetSpec,
    config: LocationMassFieldConfig,
) -> np.ndarray:
    c = len(target_spec.categories)
    mass = np.zeros((c, int(shape[0]), int(shape[1])), dtype=np.float32)
    valid_row = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    if target_spec.mode == "wide":
        assert target_spec.wide_columns is not None
        values = df_split.loc[:, list(target_spec.wide_columns)].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        arr = values.to_numpy(dtype=np.float32, copy=True)
        arr[arr < 0] = 0.0
        for channel_idx in range(c):
            np.add.at(mass[channel_idx], (rows[valid_row], cols[valid_row]), arr[valid_row, channel_idx])
        return mass

    tmp = pd.DataFrame(
        {
            "grid_row": rows,
            "grid_col": cols,
            "category": df_split[config.farm_type_column].astype("string").to_numpy(),
            "animal_count": pd.to_numeric(df_split[config.animal_count_column], errors="coerce").fillna(0.0).to_numpy(),
        },
        index=df_split.index,
    )
    tmp = tmp[valid_row & tmp["category"].notna()].copy()
    tmp["animal_count"] = tmp["animal_count"].clip(lower=0.0)
    cat_to_idx = {name: idx for idx, name in enumerate(target_spec.categories)}
    tmp["channel"] = tmp["category"].map(cat_to_idx)
    tmp = tmp[tmp["channel"].notna()]
    if tmp.empty:
        return mass
    grouped = tmp.groupby(["channel", "grid_row", "grid_col"], as_index=False)["animal_count"].sum()
    ch = grouped["channel"].to_numpy(dtype=np.int64)
    rr = grouped["grid_row"].to_numpy(dtype=np.int64)
    cc = grouped["grid_col"].to_numpy(dtype=np.int64)
    vv = grouped["animal_count"].to_numpy(dtype=np.float32)
    mass[ch, rr, cc] = vv
    return mass


class DenseMassFieldPatchDatasetV5(Dataset):
    def __init__(
        self,
        *,
        features: np.ndarray,
        grid_rows: np.ndarray,
        grid_cols: np.ndarray,
        mass_grid: np.ndarray,
        config: LocationMassFieldConfig,
        origins: tuple[tuple[int, int], ...],
        groups: dict[tuple[int, int], np.ndarray],
    ) -> None:
        self.features = features.astype(np.float32, copy=False)
        self.grid_rows = grid_rows.astype(np.int32, copy=False)
        self.grid_cols = grid_cols.astype(np.int32, copy=False)
        self.mass_grid = mass_grid.astype(np.float32, copy=False)
        self.patch_size = int(config.patch_size)
        self.origins = origins
        self.groups = groups
        self.n_channels = int(mass_grid.shape[0])

        center_size = max(1, int(round(self.patch_size * float(config.center_sampling_fraction))))
        center_size = min(self.patch_size, center_size)
        r0c = (self.patch_size - center_size) // 2
        c0c = (self.patch_size - center_size) // 2
        r1c = r0c + center_size
        c1c = c0c + center_size
        any_flags = []
        center_flags = []
        total_mass = self.mass_grid.sum(axis=0) > 0
        for row0, col0 in self.origins:
            patch = total_mass[row0:row0 + self.patch_size, col0:col0 + self.patch_size]
            any_pos = bool(patch.any())
            any_flags.append(any_pos)
            if any_pos:
                center_flags.append(bool(patch[r0c:r1c, c0c:c1c].any()))
            else:
                center_flags.append(False)
        self.center_positive_flags = np.asarray(center_flags, dtype=bool)
        self.context_positive_flags = np.asarray(any_flags, dtype=bool) & ~self.center_positive_flags
        self.general_negative_flags = ~np.asarray(any_flags, dtype=bool)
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
        mass_patch = np.zeros((self.n_channels, self.patch_size, self.patch_size), dtype=np.float32)
        r1 = min(self.mass_grid.shape[1], row0 + self.patch_size)
        c1 = min(self.mass_grid.shape[2], col0 + self.patch_size)
        h = max(0, r1 - row0)
        w = max(0, c1 - col0)
        if h and w:
            mass_patch[:, :h, :w] = self.mass_grid[:, row0:r1, col0:c1]
        support = observed.astype(np.float32, copy=False)
        mass_patch *= support[None, :, :]
        occupancy = (mass_patch > 0).astype(np.float32)
        log_mass = np.log1p(mass_patch).astype(np.float32)
        patch_log_mass = np.log1p(mass_patch.sum(axis=(1, 2))).astype(np.float32)
        return (
            torch.from_numpy(features_patch),
            torch.from_numpy(support),
            {
                "occupancy": torch.from_numpy(occupancy),
                "mass": torch.from_numpy(mass_patch),
                "log_mass": torch.from_numpy(log_mass),
                "patch_log_mass": torch.from_numpy(patch_log_mass),
            },
        )


class CategoryBranch(nn.Module):
    def __init__(
        self,
        in_channels: int,
        branch_channels: tuple[int, ...],
        dropout: float,
        *,
        output_size: tuple[int, int],
        up80: bool,
        up_full: bool,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = int(in_channels)
        widths = list(branch_channels)
        if up80:
            width = int(widths.pop(0)) if widths else current
            layers.extend([v3b.BilinearUpProject(current, width), v3b.LightRefinementBlock(width, dropout)])
            current = width
        if up_full:
            width = int(widths.pop(0)) if widths else current
            layers.extend([v3b.BilinearUpProject(current, width), v3b.LightRefinementBlock(width, dropout)])
            current = width
        for width in widths:
            width = int(width)
            layers.append(v3b.LightRefinementBlock(current, dropout) if width == current else nn.Sequential(
                nn.Conv2d(current, width, kernel_size=3, padding=1),
                nn.GroupNorm(num_groups=max(1, min(8, width)), num_channels=width),
                nn.Mish(),
                nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity(),
            ))
            current = width
        self.refine = nn.Sequential(*layers) if layers else nn.Identity()
        self.occupancy_head = nn.Conv2d(current, 1, kernel_size=1)
        self.mass_log_head = nn.Conv2d(current, 1, kernel_size=1)
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.refine(x)
        if y.shape[-2:] != self.output_size:
            y = F.interpolate(y, size=self.output_size, mode="bilinear", align_corners=False)
        return self.occupancy_head(y), self.mass_log_head(y)


class SharedBranchMassDecoderV5(nn.Module):
    def __init__(
        self,
        *,
        latent_channels: int,
        skip20_channels: int,
        skip40_channels: int,
        stage_channels: tuple[int, int, int, int],
        n_channels: int,
        shared_decoder_stages: int,
        branch_decoder_channels: tuple[int, ...],
        dropout: float,
        branch_dropout: float,
    ) -> None:
        super().__init__()
        width20, width40, width80, width_full = [int(v) for v in stage_channels]
        self.shared_decoder_stages = int(shared_decoder_stages)
        if self.shared_decoder_stages not in {2, 3, 4}:
            raise ValueError("shared_decoder_stages must be 2, 3, or 4")
        self.bottleneck_proj = v3b.LightRefinementBlock(latent_channels, dropout)
        self.up20 = v3b.BilinearUpProject(latent_channels, width20)
        self.lateral20 = nn.Conv2d(skip20_channels, width20, kernel_size=1)
        self.refine20 = v3b.LightRefinementBlock(width20, dropout)
        self.up40 = v3b.BilinearUpProject(width20, width40)
        self.lateral40 = nn.Conv2d(skip40_channels, width40, kernel_size=1)
        self.refine40 = nn.Sequential(v3b.LightRefinementBlock(width40, dropout), v3b.LightRefinementBlock(width40, dropout))
        self.up80 = v3b.BilinearUpProject(width40, width80)
        self.refine80 = v3b.LightRefinementBlock(width80, dropout)
        self.up_full = v3b.BilinearUpProject(width80, width_full)
        self.refine_full = nn.Sequential(v3b.LightRefinementBlock(width_full, dropout), v3b.LightRefinementBlock(width_full, dropout))
        if self.shared_decoder_stages == 2:
            branch_in_channels = width40
        elif self.shared_decoder_stages == 3:
            branch_in_channels = width80
        else:
            branch_in_channels = width_full
        self.branches = nn.ModuleList(
            CategoryBranch(
                branch_in_channels,
                tuple(int(v) for v in branch_decoder_channels),
                branch_dropout,
                output_size=(1, 1),
                up80=self.shared_decoder_stages == 2,
                up_full=self.shared_decoder_stages in {2, 3},
            )
            for _ in range(int(n_channels))
        )
        self.patch_mass_pool = nn.AdaptiveAvgPool2d(1)
        self.patch_mass_head = nn.Sequential(nn.Linear(width_full, 64), nn.Mish(), nn.Linear(64, int(n_channels)))

    @staticmethod
    def _match(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return x if x.shape[-2:] == size else F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def forward(self, *, latent: torch.Tensor, skip20: torch.Tensor, skip40: torch.Tensor, output_size: tuple[int, int]) -> dict[str, torch.Tensor]:
        x = self.bottleneck_proj(latent)
        x = self.up20(x)
        x = self._match(x, skip20.shape[-2:])
        x = self.refine20(x + self.lateral20(skip20))
        x = self.up40(x)
        x = self._match(x, skip40.shape[-2:])
        x = self.refine40(x + self.lateral40(skip40))
        if self.shared_decoder_stages == 2:
            branch_source = x
            patch_source = self.refine80(self.up80(x))
            patch_source = self._match(self.refine_full(self.up_full(patch_source)), output_size)
        else:
            x = self.refine80(self.up80(x))
            if self.shared_decoder_stages == 3:
                branch_source = x
                patch_source = self._match(self.refine_full(self.up_full(x)), output_size)
            else:
                x = self.refine_full(self.up_full(x))
                branch_source = self._match(x, output_size)
                patch_source = branch_source
        occ = []
        mass = []
        for branch in self.branches:
            branch.output_size = output_size
            o, m = branch(branch_source)
            occ.append(o)
            mass.append(m)
        return {
            "occupancy_logits": torch.cat(occ, dim=1),
            "mass_log_raw": torch.cat(mass, dim=1),
            "patch_log_mass": F.softplus(self.patch_mass_head(self.patch_mass_pool(patch_source).flatten(1))),
        }


class AutoencoderBackboneMassFieldModelV5(nn.Module):
    def __init__(
        self,
        *,
        feature_channels: int,
        base_channels: int,
        latent_channels: int,
        depth: int,
        encoder_channel_multiplier: float,
        decoder_stage_channels: tuple[int, int, int, int],
        n_output_channels: int,
        shared_decoder_stages: int,
        branch_decoder_channels: tuple[int, ...],
        dropout: float,
        branch_dropout: float,
    ) -> None:
        super().__init__()
        if n_output_channels <= 0:
            raise ValueError("n_output_channels must be positive")
        self.feature_channels = int(feature_channels)
        self.depth = int(depth)
        self.n_output_channels = int(n_output_channels)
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
            "n_output_channels": int(n_output_channels),
            "shared_decoder_stages": int(shared_decoder_stages),
            "branch_decoder_channels": tuple(int(v) for v in branch_decoder_channels),
            "dropout": float(dropout),
            "branch_dropout": float(branch_dropout),
        }
        self.encoder = FarmGridEncoder(
            input_channels=self.feature_channels * 2 + 1,
            base_channels=base_channels,
            latent_channels=latent_channels,
            depth=depth,
            channel_multiplier=encoder_channel_multiplier,
            dropout=dropout,
        )
        self.decoder = SharedBranchMassDecoderV5(
            latent_channels=latent_channels,
            skip20_channels=skip20_channels,
            skip40_channels=skip40_channels,
            stage_channels=tuple(int(v) for v in decoder_stage_channels),
            n_channels=n_output_channels,
            shared_decoder_stages=shared_decoder_stages,
            branch_decoder_channels=branch_decoder_channels,
            dropout=dropout,
            branch_dropout=branch_dropout,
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

    def forward(self, features: torch.Tensor, observed_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        if observed_mask.ndim == 3:
            observed_mask = observed_mask.unsqueeze(1)
        observed_mask = observed_mask.to(dtype=features.dtype)
        known = observed_mask.expand(-1, self.feature_channels, -1, -1)
        model_input = torch.cat([features * known, known, observed_mask], dim=1)
        maps = self.encode_features(model_input, observed_mask)
        return self.decoder(latent=maps.latent, skip20=maps.skip20, skip40=maps.skip40, output_size=features.shape[-2:])


def model_kwargs_from_config(
    config: LocationMassFieldConfig,
    *,
    feature_channels: int,
    n_output_channels: int,
    checkpoint: dict[str, Any] | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "feature_channels": int(feature_channels),
        "base_channels": int(config.base_channels),
        "latent_channels": int(config.latent_channels),
        "depth": int(config.depth),
        "encoder_channel_multiplier": float(config.encoder_channel_multiplier),
        "decoder_stage_channels": tuple(int(v) for v in config.decoder_stage_channels),
        "n_output_channels": int(n_output_channels),
        "shared_decoder_stages": int(config.shared_decoder_stages),
        "branch_decoder_channels": tuple(int(v) for v in config.branch_decoder_channels),
        "dropout": float(config.dropout),
        "branch_dropout": float(config.branch_dropout),
    }
    if checkpoint is not None and checkpoint.get("model_kwargs") is not None:
        saved = dict(checkpoint["model_kwargs"])
        valid_keys = {k for k in inspect.signature(AutoencoderBackboneMassFieldModelV5.__init__).parameters if k != "self"}
        sanitized = {k: v for k, v in saved.items() if k in valid_keys}
        sanitized["feature_channels"] = int(feature_channels)
        sanitized["n_output_channels"] = int(n_output_channels)
        if "decoder_stage_channels" in sanitized:
            sanitized["decoder_stage_channels"] = tuple(int(v) for v in sanitized["decoder_stage_channels"])
        if "branch_decoder_channels" in sanitized:
            sanitized["branch_decoder_channels"] = tuple(int(v) for v in sanitized["branch_decoder_channels"])
        kwargs.update(sanitized)
    return kwargs


def channel_weights(config: LocationMassFieldConfig, n_channels: int, *, metric: bool = False) -> np.ndarray:
    raw = config.channel_metric_weights if metric else config.channel_loss_weights
    if raw is None:
        return np.ones((n_channels,), dtype=np.float32)
    if len(raw) != n_channels:
        raise ValueError(f"Expected {n_channels} channel weights, got {len(raw)}")
    arr = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(arr).all() or np.any(arr < 0):
        raise ValueError("Channel weights must be finite and nonnegative")
    if float(arr.sum()) <= 0:
        raise ValueError("At least one channel weight must be positive")
    return arr


def weighted_channel_average(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    w = weights.to(device=values.device, dtype=values.dtype).view(-1)
    return (values.view(-1) * w).sum() / w.sum().clamp_min(EPS)


def compute_mass_field_loss_v5(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    observed_mask: torch.Tensor,
    center_weight: torch.Tensor,
    *,
    config: LocationMassFieldConfig,
    loss_weights: torch.Tensor,
) -> MassFieldLossOutputV5:
    logits = outputs["occupancy_logits"]
    raw = outputs["mass_log_raw"]
    pred_log_mass = F.softplus(raw)
    tgt_occ = targets["occupancy"].to(device=logits.device, dtype=logits.dtype)
    tgt_log = targets["log_mass"].to(device=logits.device, dtype=logits.dtype)
    tgt_patch = targets["patch_log_mass"].to(device=logits.device, dtype=logits.dtype)
    obs = observed_mask.unsqueeze(1) if observed_mask.ndim == 3 else observed_mask
    obs = obs.to(device=logits.device, dtype=logits.dtype)
    cw = center_weight.unsqueeze(0).unsqueeze(0) if center_weight.ndim == 2 else center_weight
    cw = cw.to(device=logits.device, dtype=logits.dtype)
    valid_w = obs * cw

    bce = F.binary_cross_entropy_with_logits(logits, tgt_occ, reduction="none")
    pt = torch.exp(-bce)
    alpha_t = config.focal_alpha * tgt_occ + (1.0 - config.focal_alpha) * (1.0 - tgt_occ)
    focal = alpha_t * ((1.0 - pt) ** config.focal_gamma) * bce
    occ_per = (focal * valid_w).sum(dim=(0, 2, 3)) / valid_w.sum(dim=(0, 2, 3)).clamp_min(1.0)
    occ_loss = weighted_channel_average(occ_per, loss_weights)

    pos_mask = (tgt_occ > 0.5).to(dtype=logits.dtype) * valid_w
    pos_raw = F.smooth_l1_loss(pred_log_mass, tgt_log, reduction="none", beta=1.0)
    pos_per = (pos_raw * pos_mask).sum(dim=(0, 2, 3)) / pos_mask.sum(dim=(0, 2, 3)).clamp_min(1.0)
    pos_loss = weighted_channel_average(pos_per, loss_weights)

    zero_mask = (tgt_occ <= 0.5).to(dtype=logits.dtype) * valid_w
    zero_raw = torch.sigmoid(logits) * pred_log_mass
    zero_per = (zero_raw * zero_mask).sum(dim=(0, 2, 3)) / zero_mask.sum(dim=(0, 2, 3)).clamp_min(1.0)
    zero_loss = weighted_channel_average(zero_per, loss_weights)

    patch_raw = F.smooth_l1_loss(outputs["patch_log_mass"], tgt_patch, reduction="none", beta=1.0)
    patch_per = patch_raw.mean(dim=0)
    patch_loss = weighted_channel_average(patch_per, loss_weights)

    pred_mass_dense = torch.sigmoid(logits) * torch.expm1(
        pred_log_mass.clamp_max(float(config.mass_log_inference_max))
    )
    dense_patch_log_mass = torch.log1p((pred_mass_dense * valid_w).sum(dim=(2, 3)))
    dense_patch_raw = F.smooth_l1_loss(dense_patch_log_mass, tgt_patch, reduction="none", beta=1.0)
    dense_patch_per = dense_patch_raw.mean(dim=0)
    dense_patch_loss = weighted_channel_average(dense_patch_per, loss_weights)

    total = (
        config.occupancy_loss_weight * occ_loss
        + config.positive_mass_loss_weight * pos_loss
        + config.zero_mass_loss_weight * zero_loss
        + config.patch_mass_loss_weight * patch_loss
        + config.dense_patch_mass_loss_weight * dense_patch_loss
    )
    return MassFieldLossOutputV5(
        total_loss=total,
        occupancy_loss=occ_loss,
        positive_mass_loss=pos_loss,
        zero_mass_loss=zero_loss,
        patch_mass_loss=patch_loss,
        dense_patch_mass_loss=dense_patch_loss,
        occupancy_per_channel=occ_per.detach(),
        positive_mass_per_channel=pos_per.detach(),
        zero_mass_per_channel=zero_per.detach(),
        patch_mass_per_channel=patch_per.detach(),
        dense_patch_mass_per_channel=dense_patch_per.detach(),
    )


def make_training_loader(dataset: DenseMassFieldPatchDatasetV5, *, config: LocationMassFieldConfig, fold_id: int, device: torch.device) -> DataLoader:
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


def prepare_fold_data(
    *,
    df: pd.DataFrame,
    folds: pd.DataFrame,
    feature_columns: tuple[str, ...],
    checkpoint: dict[str, Any] | None,
    config: LocationMassFieldConfig,
    fold_id: int,
    target_spec: ChannelTargetSpec,
) -> FoldPreparedDataV5:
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
    valid_mask = v3b.make_valid_cell_mask((int(topology.n_rows), int(topology.n_cols)), val_rows, val_cols)
    shape = (int(topology.n_rows), int(topology.n_cols))
    train_mass_grid = build_mass_grid(train, train_rows, train_cols, shape=shape, target_spec=target_spec, config=config)
    validation_mass_grid = build_mass_grid(validation, val_rows, val_cols, shape=shape, target_spec=target_spec, config=config)
    validation_mass_grid[:, ~valid_mask] = 0.0
    return FoldPreparedDataV5(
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
        train_mass_grid=train_mass_grid,
        validation_mass_grid=validation_mass_grid,
        train_groups=train_groups,
        center_weight=v3b.make_gaussian_center_weight(config.patch_size, config.center_weight_sigma_fraction),
        channel_names=target_spec.categories,
    )


def build_dataset_from_prepared(prepared: FoldPreparedDataV5, config: LocationMassFieldConfig) -> DenseMassFieldPatchDatasetV5:
    return DenseMassFieldPatchDatasetV5(
        features=prepared.train_features,
        grid_rows=prepared.train_rows,
        grid_cols=prepared.train_cols,
        mass_grid=prepared.train_mass_grid,
        config=config,
        origins=prepared.train_groups.origins,
        groups=prepared.train_groups.groups,
    )


def run_train_epoch(
    model: AutoencoderBackboneMassFieldModelV5,
    loader: DataLoader,
    *,
    epoch: int,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    center_weight: torch.Tensor,
    config: LocationMassFieldConfig,
    loss_weights: torch.Tensor,
    channel_names: tuple[str, ...],
    backbone_frozen: bool,
) -> dict[str, float]:
    model.train(True)
    if backbone_frozen:
        model.encoder.eval()
    use_amp = bool(config.use_amp and device.type == "cuda")
    totals = {
        "train_total": 0.0,
        "train_occupancy": 0.0,
        "train_pos_mass": 0.0,
        "train_zero_mass": 0.0,
        "train_patch_mass": 0.0,
        "train_dense_patch_mass": 0.0,
        "batches": 0.0,
        "skipped": 0.0,
    }
    per = {
        k: np.zeros((len(channel_names),), dtype=np.float64)
        for k in ("occupancy", "pos_mass", "zero_mass", "patch_mass", "dense_patch_mass")
    }
    for features, observed, targets in loader:
        features = features.to(device, non_blocking=True)
        observed = observed.to(device, non_blocking=True)
        targets_t = {k: v.to(device=device, dtype=torch.float32, non_blocking=True) for k, v in targets.items()}
        optimizer.zero_grad(set_to_none=True)
        features, observed = v3b.apply_augmentations(features, observed, config, epoch)  # type: ignore[arg-type]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            outputs = model(features, observed)
            losses = compute_mass_field_loss_v5(outputs, targets_t, observed, center_weight, config=config, loss_weights=loss_weights)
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
        totals["train_occupancy"] += float(losses.occupancy_loss.detach().cpu())
        totals["train_pos_mass"] += float(losses.positive_mass_loss.detach().cpu())
        totals["train_zero_mass"] += float(losses.zero_mass_loss.detach().cpu())
        totals["train_patch_mass"] += float(losses.patch_mass_loss.detach().cpu())
        totals["train_dense_patch_mass"] += float(losses.dense_patch_mass_loss.detach().cpu())
        per["occupancy"] += losses.occupancy_per_channel.detach().cpu().numpy()
        per["pos_mass"] += losses.positive_mass_per_channel.detach().cpu().numpy()
        per["zero_mass"] += losses.zero_mass_per_channel.detach().cpu().numpy()
        per["patch_mass"] += losses.patch_mass_per_channel.detach().cpu().numpy()
        per["dense_patch_mass"] += losses.dense_patch_mass_per_channel.detach().cpu().numpy()
        totals["batches"] += 1.0
    denom = max(1.0, totals["batches"])
    out = {k: v / denom for k, v in totals.items() if k.startswith("train_")}
    out["train_skipped_batches"] = totals["skipped"]
    for i, name in enumerate(channel_names):
        safe = sanitize_name(name)
        for key in per:
            out[f"train_{key}_{safe}"] = float(per[key][i] / denom)
    return out


def predict_validation_stitched_v5(
    model: AutoencoderBackboneMassFieldModelV5,
    *,
    all_features: np.ndarray,
    all_rows: np.ndarray,
    all_cols: np.ndarray,
    validation_rows: np.ndarray,
    validation_cols: np.ndarray,
    topology: SpatialTopology,
    config: LocationMassFieldConfig,
    center_weight: np.ndarray,
    valid_mask: np.ndarray,
    validation_mass_grid: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    origins = v3b.patch_origins_for_cells(
        validation_rows,
        validation_cols,
        patch_size=config.patch_size,
        stride=config.inference_patch_stride,
        n_rows=topology.n_rows,
        n_cols=topology.n_cols,
    )
    groups = v3b.build_overlap_patch_groups(
        all_rows,
        all_cols,
        origins=origins,
        patch_size=config.patch_size,
        stride=config.inference_patch_stride,
        n_rows=topology.n_rows,
        n_cols=topology.n_cols,
    ).groups
    c = int(model.n_output_channels)
    logit_sum = np.zeros((c, topology.n_rows, topology.n_cols), dtype=np.float32)
    logmass_sum = np.zeros_like(logit_sum)
    weight_sum = np.zeros((topology.n_rows, topology.n_cols), dtype=np.float32)
    cw = np.asarray(center_weight, dtype=np.float32)
    model.eval()
    batch_features: list[np.ndarray] = []
    batch_observed: list[np.ndarray] = []
    batch_origins: list[tuple[int, int]] = []
    patch_pred_log: list[np.ndarray] = []
    patch_true_log: list[np.ndarray] = []

    def flush() -> None:
        if not batch_features:
            return
        features = torch.from_numpy(np.stack(batch_features)).to(device)
        observed = torch.from_numpy(np.stack(batch_observed)).to(device)
        with torch.no_grad():
            outputs = model(features, observed)
            occ = outputs["occupancy_logits"].detach().cpu().numpy().astype(np.float32)
            logm = F.softplus(outputs["mass_log_raw"]).detach().cpu().numpy().astype(np.float32)
            patch_log = outputs["patch_log_mass"].detach().cpu().numpy().astype(np.float32)
        for bi, (row0, col0) in enumerate(batch_origins):
            obs = batch_observed[bi].astype(np.float32, copy=False)
            h = min(config.patch_size, topology.n_rows - row0)
            w = min(config.patch_size, topology.n_cols - col0)
            weights = cw[:h, :w] * obs[:h, :w]
            logit_sum[:, row0:row0 + h, col0:col0 + w] += occ[bi, :, :h, :w] * weights[None]
            logmass_sum[:, row0:row0 + h, col0:col0 + w] += logm[bi, :, :h, :w] * weights[None]
            weight_sum[row0:row0 + h, col0:col0 + w] += weights
            valid_patch = valid_mask[row0:row0 + h, col0:col0 + w].astype(np.float32, copy=False)
            true_patch_mass = validation_mass_grid[:, row0:row0 + h, col0:col0 + w] * valid_patch[None]
            patch_pred_log.append(patch_log[bi])
            patch_true_log.append(np.log1p(true_patch_mass.sum(axis=(1, 2))).astype(np.float32, copy=False))
        batch_features.clear()
        batch_observed.clear()
        batch_origins.clear()

    for row0, col0 in origins:
        indices = groups[(row0, col0)]
        feat, obs = v3b.make_feature_patch(
            features=all_features,
            grid_rows=all_rows,
            grid_cols=all_cols,
            indices=indices,
            row0=row0,
            col0=col0,
            patch_size=config.patch_size,
        )
        batch_features.append(feat)
        batch_observed.append(obs.astype(np.float32, copy=False))
        batch_origins.append((row0, col0))
        if len(batch_features) >= max(1, int(config.inference_batch_size)):
            flush()
    flush()
    denom = np.maximum(weight_sum, 1e-6)
    logits = logit_sum / denom[None]
    pred_log_mass = logmass_sum / denom[None]
    logits[:, ~valid_mask] = 0.0
    pred_log_mass[:, ~valid_mask] = 0.0
    pred_mass = 1.0 / (1.0 + np.exp(-logits)) * np.expm1(np.clip(pred_log_mass, 0.0, config.mass_log_inference_max))
    pred_mass[:, ~valid_mask] = 0.0
    val_logits = logits[:, validation_rows, validation_cols].T.astype(np.float32, copy=False)
    val_logmass = pred_log_mass[:, validation_rows, validation_cols].T.astype(np.float32, copy=False)
    val_mass = pred_mass[:, validation_rows, validation_cols].T.astype(np.float32, copy=False)
    return {
        "occupancy_logits": logits,
        "pred_log_mass": pred_log_mass,
        "pred_mass": pred_mass.astype(np.float32, copy=False),
        "validation_logits": val_logits,
        "validation_log_mass": val_logmass,
        "validation_mass": val_mass,
        "patch_pred_log_mass": np.stack(patch_pred_log).astype(np.float32, copy=False) if patch_pred_log else np.zeros((0, c), dtype=np.float32),
        "patch_true_log_mass": np.stack(patch_true_log).astype(np.float32, copy=False) if patch_true_log else np.zeros((0, c), dtype=np.float32),
    }


def safe_ratio(pred: float, true: float) -> float:
    if true <= 0:
        return math.nan if pred > 0 else 1.0
    return float(pred / max(true, EPS))


def calibration_score(pred: float, true: float) -> float:
    ratio = safe_ratio(pred, true)
    if not math.isfinite(ratio) or ratio <= 0:
        return 0.0
    return float(math.exp(-abs(math.log(ratio))))


def precision_recall_f1(y_true: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> tuple[float, float, float]:
    pred = score >= threshold
    true = y_true.astype(bool)
    tp = float(np.count_nonzero(pred & true))
    fp = float(np.count_nonzero(pred & ~true))
    fn = float(np.count_nonzero(~pred & true))
    prec = tp / max(tp + fp, EPS)
    rec = tp / max(tp + fn, EPS)
    f1 = 2 * prec * rec / max(prec + rec, EPS)
    return prec, rec, f1


def best_f1(y_true: np.ndarray, score: np.ndarray) -> tuple[float, float, float, float]:
    thresholds = np.linspace(0.05, 0.95, 19, dtype=np.float32)
    best = (0.5, 0.0, 0.0, 0.0)
    for t in thresholds:
        p, r, f = precision_recall_f1(y_true, score, float(t))
        if f > best[3]:
            best = (float(t), p, r, f)
    return best


def top_overlap(true_mass: np.ndarray, pred_mass: np.ndarray, frac: float) -> float:
    valid = np.isfinite(true_mass) & np.isfinite(pred_mass)
    if not bool(valid.any()) or float(true_mass[valid].sum()) <= 0:
        return math.nan
    n = max(1, int(math.ceil(float(valid.sum()) * float(frac))))
    true_idx = set(np.argpartition(-true_mass[valid], min(n - 1, valid.sum() - 1))[:n].tolist())
    pred_idx = set(np.argpartition(-pred_mass[valid], min(n - 1, valid.sum() - 1))[:n].tolist())
    return float(len(true_idx & pred_idx) / max(1, n))


def evaluate_mass_field_metrics(
    *,
    prepared: FoldPreparedDataV5,
    stitched: dict[str, np.ndarray],
    config: LocationMassFieldConfig,
) -> dict[str, float]:
    true_mass = prepared.validation_mass_grid.copy()
    true_mass[:, ~prepared.valid_mask] = 0.0
    pred_mass = stitched["pred_mass"].copy()
    pred_log = stitched["pred_log_mass"].copy()
    occ_prob = 1.0 / (1.0 + np.exp(-stitched["occupancy_logits"]))
    patch_pred_log = stitched.get("patch_pred_log_mass")
    patch_true_log = stitched.get("patch_true_log_mass")
    weights = channel_weights(config, len(prepared.channel_names), metric=True)
    metrics: dict[str, float] = {}
    per_rows = []
    valid = prepared.valid_mask
    for i, name in enumerate(prepared.channel_names):
        safe = sanitize_name(name)
        y_mass = true_mass[i, valid].astype(np.float64)
        p_mass = pred_mass[i, valid].astype(np.float64)
        p_log = pred_log[i, valid].astype(np.float64)
        y_log = np.log1p(y_mass)
        y_occ = y_mass > 0
        prob = occ_prob[i, valid].astype(np.float64)
        ap = float(v3b.average_precision(y_occ.astype(int), prob)) if y_occ.any() else math.nan
        p05, r05, f05 = precision_recall_f1(y_occ, prob, 0.5)
        bt, bp, br, bf = best_f1(y_occ, prob)
        pos = y_occ
        pos_mae = float(np.mean(np.abs(p_log[pos] - y_log[pos]))) if pos.any() else math.nan
        pos_rmse = float(np.sqrt(np.mean((p_log[pos] - y_log[pos]) ** 2))) if pos.any() else math.nan
        pred_total = float(p_mass.sum())
        true_total = float(y_mass.sum())
        if patch_pred_log is not None and patch_true_log is not None and len(patch_pred_log):
            patch_errors = patch_pred_log[:, i].astype(np.float64) - patch_true_log[:, i].astype(np.float64)
            patch_log_mae = float(np.mean(np.abs(patch_errors)))
            patch_log_rmse = float(np.sqrt(np.mean(patch_errors ** 2)))
            patch_pred = float(np.expm1(np.clip(patch_pred_log[:, i], 0.0, config.mass_log_inference_max)).sum())
            patch_true = float(np.expm1(patch_true_log[:, i]).sum())
        else:
            patch_pred = float(pred_total)
            patch_true = float(true_total)
            patch_log_mae = abs(math.log1p(patch_pred) - math.log1p(patch_true))
            patch_log_rmse = patch_log_mae
        dense_corr = pd.Series(np.log1p(p_mass)).corr(pd.Series(y_log), method="pearson")
        spearman = pd.Series(np.log1p(p_mass)).corr(pd.Series(y_log), method="spearman")
        row = {
            "occ_ap": ap,
            "occ_precision_05": p05,
            "occ_recall_05": r05,
            "occ_f1_05": f05,
            "occ_best_threshold": bt,
            "occ_best_precision": bp,
            "occ_best_recall": br,
            "occ_best_f1": bf,
            "pos_log_mae": pos_mae,
            "pos_log_rmse": pos_rmse,
            "pred_total": pred_total,
            "true_total": true_total,
            "calib": safe_ratio(pred_total, true_total),
            "patch_head_log_mae": patch_log_mae,
            "patch_head_log_rmse": patch_log_rmse,
            "patch_calib": safe_ratio(patch_pred, patch_true),
            "global_log_total_abs_error": abs(math.log1p(pred_total) - math.log1p(true_total)),
            "pearson_log_mass": float(dense_corr) if pd.notna(dense_corr) else math.nan,
            "spearman_log_mass": float(spearman) if pd.notna(spearman) else math.nan,
            "top_1pct_overlap": top_overlap(y_mass, p_mass, 0.01),
            "top_5pct_overlap": top_overlap(y_mass, p_mass, 0.05),
            "top_10pct_overlap": top_overlap(y_mass, p_mass, 0.10),
        }
        for k, v in row.items():
            metrics[f"{safe}_{k}"] = float(v) if v is not None else math.nan
        per_rows.append(row)

    def wavg(key: str) -> float:
        vals = np.asarray([r[key] for r in per_rows], dtype=np.float64)
        mask = np.isfinite(vals)
        if not bool(mask.any()):
            return math.nan
        return float(np.sum(vals[mask] * weights[mask]) / max(float(weights[mask].sum()), EPS))

    for key in (
        "occ_ap",
        "occ_f1_05",
        "occ_best_f1",
        "pos_log_mae",
        "patch_head_log_mae",
        "global_log_total_abs_error",
        "top_10pct_overlap",
    ):
        metrics[f"weighted_macro_{key}"] = wavg(key)
    pred_total_all = float(pred_mass[:, valid].sum())
    true_total_all = float(true_mass[:, valid].sum())
    metrics["micro_pred_total"] = pred_total_all
    metrics["micro_true_total"] = true_total_all
    metrics["micro_calib"] = safe_ratio(pred_total_all, true_total_all)
    metrics["micro_log_mass_mae"] = float(np.mean(np.abs(np.log1p(pred_mass[:, valid].sum(axis=0)) - np.log1p(true_mass[:, valid].sum(axis=0)))))
    metrics["micro_top_10pct_overlap"] = top_overlap(true_mass[:, valid].sum(axis=0), pred_mass[:, valid].sum(axis=0), 0.10)
    metrics["weighted_mass_calibration_score"] = wavg("calib")
    metrics["weighted_mass_calibration_score"] = float(
        np.sum([calibration_score(r["pred_total"], r["true_total"]) * weights[i] for i, r in enumerate(per_rows)]) / max(float(weights.sum()), EPS)
    )
    score = (
        0.15 * metrics.get("weighted_macro_occ_ap", 0.0)
        + 0.20 * metrics.get("weighted_macro_occ_best_f1", 0.0)
        + 0.30 * metrics.get("weighted_mass_calibration_score", 0.0)
        + 0.20 * math.exp(-max(0.0, metrics.get("weighted_macro_patch_head_log_mae", 0.0)))
        + 0.15 * metrics.get("weighted_macro_top_10pct_overlap", 0.0)
    )
    metrics["v5_model_selection_score"] = float(score) if math.isfinite(score) else -math.inf
    return metrics


def save_validation_artifacts(
    fold_dir: Path,
    *,
    prepared: FoldPreparedDataV5,
    stitched: dict[str, np.ndarray],
    config: LocationMassFieldConfig,
) -> None:
    if not config.save_validation_artifacts:
        return
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional plotting dependency
        LOGGER.warning("Skipping validation artifacts because matplotlib import failed: %s", exc)
        return
    out_dir = fold_dir / "validation_artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    valid = prepared.valid_mask

    def save_map(path: Path, values: np.ndarray, title: str) -> None:
        arr = np.asarray(values, dtype=np.float32).copy()
        arr[~valid] = np.nan
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(arr, origin="lower")
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    pred_mass = stitched["pred_mass"]
    pred_log = np.log1p(pred_mass)
    true_mass = prepared.validation_mass_grid
    true_log = np.log1p(true_mass)
    occ_prob = 1.0 / (1.0 + np.exp(-stitched["occupancy_logits"]))
    for i, name in enumerate(prepared.channel_names):
        safe = sanitize_name(name)
        save_map(out_dir / f"val_pred_occupancy_{safe}.png", occ_prob[i], f"Pred occupancy {name}")
        save_map(out_dir / f"val_true_occupancy_{safe}.png", (true_mass[i] > 0).astype(np.float32), f"True occupancy {name}")
        save_map(out_dir / f"val_pred_log_mass_{safe}.png", pred_log[i], f"Pred log mass {name}")
        save_map(out_dir / f"val_true_log_mass_{safe}.png", true_log[i], f"True log mass {name}")
        save_map(out_dir / f"val_error_log_mass_{safe}.png", pred_log[i] - true_log[i], f"Log mass error {name}")
        y = true_mass[i, valid].ravel()
        x = pred_mass[i, valid].ravel()
        if len(x) > config.artifact_scatter_sample_size:
            rng = np.random.default_rng(config.random_seed)
            idx = rng.choice(len(x), size=config.artifact_scatter_sample_size, replace=False)
            x = x[idx]
            y = y[idx]
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(np.log1p(y), np.log1p(x), s=2, alpha=0.25)
        ax.set_xlabel("true log1p mass")
        ax.set_ylabel("pred log1p mass")
        ax.set_title(name)
        fig.tight_layout()
        fig.savefig(out_dir / f"val_pred_vs_true_mass_{safe}.png", dpi=150)
        plt.close(fig)
    total_pred = pred_mass.sum(axis=0)
    total_true = true_mass.sum(axis=0)
    save_map(out_dir / "val_total_pred_mass.png", total_pred, "Total predicted animal mass")
    save_map(out_dir / "val_total_true_mass.png", total_true, "Total true animal mass")
    save_map(out_dir / "val_total_error_log_mass.png", np.log1p(total_pred) - np.log1p(total_true), "Total log mass error")


def validate_prepared_fold(
    *,
    model: AutoencoderBackboneMassFieldModelV5,
    prepared: FoldPreparedDataV5,
    config: LocationMassFieldConfig,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, np.ndarray], pd.DataFrame]:
    stitched = predict_validation_stitched_v5(
        model,
        all_features=prepared.all_features,
        all_rows=np.concatenate([prepared.train_rows, prepared.validation_rows]).astype(np.int32, copy=False),
        all_cols=np.concatenate([prepared.train_cols, prepared.validation_cols]).astype(np.int32, copy=False),
        validation_rows=prepared.validation_rows,
        validation_cols=prepared.validation_cols,
        topology=prepared.topology,
        config=config,
        center_weight=prepared.center_weight,
        valid_mask=prepared.valid_mask,
        validation_mass_grid=prepared.validation_mass_grid,
        device=device,
    )
    metrics = evaluate_mass_field_metrics(prepared=prepared, stitched=stitched, config=config)
    pred_frame = pd.DataFrame({"row_id": prepared.validation.index.to_numpy(), "fold_id": int(prepared.fold_id)})
    for i, name in enumerate(prepared.channel_names):
        safe = sanitize_name(name)
        pred_frame[f"pred_mass_{safe}"] = stitched["validation_mass"][:, i]
        pred_frame[f"pred_log_mass_{safe}"] = stitched["validation_log_mass"][:, i]
        pred_frame[f"pred_occupancy_logit_{safe}"] = stitched["validation_logits"][:, i]
    return metrics, stitched, pred_frame


def channel_summary(prepared: FoldPreparedDataV5) -> pd.DataFrame:
    rows = []
    valid = prepared.valid_mask
    for i, name in enumerate(prepared.channel_names):
        train_mass = prepared.train_mass_grid[i]
        val_mass = prepared.validation_mass_grid[i]
        rows.append(
            {
                "channel": name,
                "positive_cells_train": int(np.count_nonzero(train_mass > 0)),
                "total_animals_train": float(train_mass.sum()),
                "positive_cells_val": int(np.count_nonzero((val_mass > 0) & valid)),
                "total_animals_val": float(val_mass[:, :][valid].sum()),
            }
        )
    return pd.DataFrame(rows)


def format_metric(value: Any) -> str:
    return v3b.format_metric_value(value)


def _channel_column_width(channel_names: tuple[str, ...], *, minimum: int = 14, maximum: int = 28) -> int:
    longest = max((len(str(name)) for name in channel_names), default=minimum)
    return max(minimum, min(maximum, longest))


def _format_channel_name(name: str, width: int) -> str:
    text = str(name)
    if len(text) <= width:
        return f"{text:<{width}}"
    if width <= 1:
        return text[:width]
    return f"{text[:width - 1]}~"


def log_channel_summary(summary: pd.DataFrame) -> None:
    LOGGER.info("channel target summary:\n%s", summary.to_string(index=False))


def log_epoch_tables(
    *,
    epoch: int,
    fold_id: int,
    stage: str,
    frozen: bool,
    channel_names: tuple[str, ...],
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    learning_rates: dict[str, float],
) -> None:
    channel_width = _channel_column_width(channel_names)
    lines = [
        f"epoch={epoch} holdout_fold={fold_id} stage={stage} frozen={'yes' if frozen else 'no'}",
        "train losses by channel:",
        f"{'channel':<{channel_width}} occupancy   pos_mass   zero_mass   patch_mass dense_patch",
    ]
    for name in channel_names:
        safe = sanitize_name(name)
        lines.append(
            f"{_format_channel_name(name, channel_width)} {format_metric(train_metrics.get(f'train_occupancy_{safe}')):>10} "
            f"{format_metric(train_metrics.get(f'train_pos_mass_{safe}')):>10} "
            f"{format_metric(train_metrics.get(f'train_zero_mass_{safe}')):>10} "
            f"{format_metric(train_metrics.get(f'train_patch_mass_{safe}')):>10} "
            f"{format_metric(train_metrics.get(f'train_dense_patch_mass_{safe}')):>10}"
        )
    lines.append(
        f"total          occupancy={format_metric(train_metrics.get('train_occupancy'))} "
        f"pos_mass={format_metric(train_metrics.get('train_pos_mass'))} "
        f"zero_mass={format_metric(train_metrics.get('train_zero_mass'))} "
        f"patch_mass={format_metric(train_metrics.get('train_patch_mass'))} "
        f"dense_patch={format_metric(train_metrics.get('train_dense_patch_mass'))} "
        f"total={format_metric(train_metrics.get('train_total'))}"
    )
    lines.extend([
        "val metrics by channel:",
        f"{'channel':<{channel_width}} occ_ap    f1@0.5   best_f1  best_thr pos_log_mae patch_mae global_err pred_total true_total calib",
    ])
    for name in channel_names:
        safe = sanitize_name(name)
        lines.append(
            f"{_format_channel_name(name, channel_width)} {format_metric(val_metrics.get(f'{safe}_occ_ap')):>9} "
            f"{format_metric(val_metrics.get(f'{safe}_occ_f1_05')):>9} "
            f"{format_metric(val_metrics.get(f'{safe}_occ_best_f1')):>9} "
            f"{format_metric(val_metrics.get(f'{safe}_occ_best_threshold')):>9} "
            f"{format_metric(val_metrics.get(f'{safe}_pos_log_mae')):>11} "
            f"{format_metric(val_metrics.get(f'{safe}_patch_head_log_mae')):>9} "
            f"{format_metric(val_metrics.get(f'{safe}_global_log_total_abs_error')):>10} "
            f"{format_metric(val_metrics.get(f'{safe}_pred_total')):>10} "
            f"{format_metric(val_metrics.get(f'{safe}_true_total')):>10} "
            f"{format_metric(val_metrics.get(f'{safe}_calib')):>8}"
        )
    lines.append(
        "weighted_macro "
        f"occ_ap={format_metric(val_metrics.get('weighted_macro_occ_ap'))} "
        f"best_f1={format_metric(val_metrics.get('weighted_macro_occ_best_f1'))} "
        f"patch_head_mae={format_metric(val_metrics.get('weighted_macro_patch_head_log_mae'))} "
        f"global_log_total_abs_error={format_metric(val_metrics.get('weighted_macro_global_log_total_abs_error'))} "
        f"top10={format_metric(val_metrics.get('weighted_macro_top_10pct_overlap'))}"
    )
    lines.append(
        "micro          "
        f"pred_total={format_metric(val_metrics.get('micro_pred_total'))} "
        f"true_total={format_metric(val_metrics.get('micro_true_total'))} "
        f"calib={format_metric(val_metrics.get('micro_calib'))} "
        f"score={format_metric(val_metrics.get('v5_model_selection_score'))}"
    )
    lines.append(f"learning_rates: {v3b.format_learning_rates(learning_rates)}")
    LOGGER.info("\n".join(lines))


def save_v5_checkpoint(
    path: Path,
    *,
    model: AutoencoderBackboneMassFieldModelV5,
    optimizer: torch.optim.Optimizer,
    optimizer_stage: str | None,
    config: LocationMassFieldConfig,
    feature_columns: tuple[str, ...],
    normalizer: v3b.FeatureNormalizer,
    channel_names: tuple[str, ...],
    fold_id: int,
    epoch: int,
    best_epoch: int,
    best_validation_score: float,
    history: list[dict[str, float]],
    metrics: dict[str, float],
    pretrained_metadata: dict[str, Any],
    topology: SpatialTopology,
    masks_metadata: dict[str, Any],
) -> None:
    payload = {
        "format": "farmguessr_cnn_autoencode_backbone_spatial_v5",
        "model_state_dict": v3b.snapshot_model_state(model),
        "model_kwargs": dict(model.architecture_kwargs),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": v3b.to_jsonable(asdict(config)),
        "fold_id": int(fold_id),
        "epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_validation_score": float(best_validation_score),
        "optimizer_stage": optimizer_stage,
        "current_learning_rates": v3b.optimizer_learning_rates(optimizer),
        "feature_columns": list(feature_columns),
        "feature_mean": normalizer.feature_mean,
        "feature_scale": normalizer.feature_scale,
        "feature_fill_values": normalizer.fill_values,
        "normalization_source": normalizer.source,
        "farm_type_categories": list(channel_names),
        "channel_names": list(channel_names),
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
            "task": "dense_gridded_animal_mass_by_type",
            "backbone": "farmguessr_representation.torch_cnn_autoencoder_v5.FarmGridEncoder",
            "decoder": "shared_trunk_with_category_specific_branches",
            "no_nms_decoding": True,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def train_one_fold(
    *,
    df: pd.DataFrame,
    folds: pd.DataFrame,
    feature_columns: tuple[str, ...],
    checkpoint: dict[str, Any] | None,
    config: LocationMassFieldConfig,
    fold_id: int,
    device: torch.device,
    run_dir: Path,
    target_spec: ChannelTargetSpec,
) -> v3b.FoldTrainingResult:
    fold_dir = run_dir / f"fold_{fold_id}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    v3b.set_random_seed(config.random_seed + fold_id * 1009)
    prepared = prepare_fold_data(df=df, folds=folds, feature_columns=feature_columns, checkpoint=checkpoint, config=config, fold_id=fold_id, target_spec=target_spec)
    summary = channel_summary(prepared)
    summary.to_csv(fold_dir / "channel_summary.csv", index=False)
    log_channel_summary(summary)
    dataset = build_dataset_from_prepared(prepared, config)
    if len(dataset) == 0:
        raise RuntimeError(f"Fold {fold_id} produced no training patches")
    loader = make_training_loader(dataset, config=config, fold_id=fold_id, device=device)
    model_kwargs = model_kwargs_from_config(config, feature_channels=len(feature_columns), n_output_channels=len(target_spec.categories), checkpoint=checkpoint)
    model = AutoencoderBackboneMassFieldModelV5(**model_kwargs).to(device)
    pretrained_metadata = {"loaded": False}
    if checkpoint is not None and config.pretrained_checkpoint is not None and checkpoint.get("format") != "farmguessr_cnn_autoencode_backbone_spatial_v5":
        pretrained_metadata = v3b.load_pretrained_encoder(model, checkpoint, checkpoint_path=config.pretrained_checkpoint)  # type: ignore[arg-type]
    if checkpoint is not None and checkpoint.get("format") == "farmguessr_cnn_autoencode_backbone_spatial_v5":
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        pretrained_metadata = {"loaded": True, "checkpoint_path": str(config.resume_from), "checkpoint_format": checkpoint.get("format")}

    use_amp = bool(config.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    center_weight = torch.from_numpy(prepared.center_weight).to(device)
    lw = torch.from_numpy(channel_weights(config, len(target_spec.categories), metric=False)).to(device)
    best_epoch = -1
    best_score = -math.inf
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
            v3b.set_backbone_frozen(model, frozen)  # type: ignore[arg-type]
            optimizer = v3b.make_optimizer(model, config, include_encoder=not frozen)  # type: ignore[arg-type]
        assert optimizer is not None
        v3b.set_backbone_frozen(model, frozen)  # type: ignore[arg-type]
        v3b.apply_epoch_learning_rates(optimizer, config=config, epoch=epoch, backbone_frozen=frozen)  # type: ignore[arg-type]
        train_metrics = run_train_epoch(
            model, loader, epoch=epoch, optimizer=optimizer, scaler=scaler, device=device,
            center_weight=center_weight, config=config, loss_weights=lw, channel_names=target_spec.categories, backbone_frozen=frozen,
        )
        val_metrics, stitched, pred_frame = validate_prepared_fold(model=model, prepared=prepared, config=config, device=device)
        score = float(val_metrics.get("v5_model_selection_score", math.nan))
        row = {"epoch": float(epoch), "fold_id": float(fold_id), "holdout_fold_id": float(fold_id), "backbone_frozen": float(frozen), "val_score": score, **train_metrics, **val_metrics, **v3b.optimizer_learning_rates(optimizer)}
        history.append(row)
        improved = (not math.isfinite(best_score)) or (math.isfinite(score) and score > best_score + 1e-12)
        if improved:
            best_epoch = epoch
            best_score = score
            best_metrics = dict(val_metrics)
            best_predictions = pred_frame
            epochs_without_improvement = 0
            if config.save_validation_artifacts:
                save_validation_artifacts(fold_dir, prepared=prepared, stitched=stitched, config=config)
            save_v5_checkpoint(
                fold_dir / "best_by_validation_score.pt",
                model=model, optimizer=optimizer, optimizer_stage=optimizer_stage, config=config,
                feature_columns=feature_columns, normalizer=prepared.normalizer, channel_names=target_spec.categories,
                fold_id=fold_id, epoch=epoch, best_epoch=best_epoch, best_validation_score=best_score,
                history=history, metrics=val_metrics, pretrained_metadata=pretrained_metadata, topology=prepared.topology,
                masks_metadata={"train_rows": len(prepared.train), "validation_rows": len(prepared.validation), "buffer_excluded_rows": int(prepared.masks.buffer_excluded_mask.sum())},
            )
        else:
            epochs_without_improvement += 1
        save_v5_checkpoint(
            fold_dir / "latest_checkpoint.pt",
            model=model, optimizer=optimizer, optimizer_stage=optimizer_stage, config=config,
            feature_columns=feature_columns, normalizer=prepared.normalizer, channel_names=target_spec.categories,
            fold_id=fold_id, epoch=epoch, best_epoch=best_epoch, best_validation_score=best_score,
            history=history, metrics=val_metrics, pretrained_metadata=pretrained_metadata, topology=prepared.topology,
            masks_metadata={"train_rows": len(prepared.train), "validation_rows": len(prepared.validation), "buffer_excluded_rows": int(prepared.masks.buffer_excluded_mask.sum())},
        )
        if config.log_every > 0 and epoch % config.log_every == 0:
            log_epoch_tables(
                epoch=epoch, fold_id=fold_id, stage=optimizer_stage, frozen=frozen, channel_names=target_spec.categories,
                train_metrics=train_metrics, val_metrics=val_metrics, learning_rates=v3b.optimizer_learning_rates(optimizer),
            )
        if epochs_without_improvement >= max(1, int(config.early_stopping_patience)):
            break
    best_metrics = dict(best_metrics or {})
    best_metrics.update({"fold_id": float(fold_id), "best_epoch": float(best_epoch), "best_validation_score": float(best_score), "train_rows": float(len(prepared.train)), "validation_rows": float(len(prepared.validation))})
    v3b.write_metrics_artifacts(fold_dir, "fold_metrics", best_metrics)
    if config.save_validation_predictions and best_predictions is not None:
        v3b.write_validation_predictions(fold_dir / "validation_predictions.parquet", best_predictions)
    return v3b.FoldTrainingResult(fold_id=fold_id, metrics=best_metrics, history=history, best_epoch=best_epoch, best_validation_score=best_score, best_validation_ap=math.nan, fold_dir=fold_dir)


def run_rotating_holdout_training(
    *,
    df: pd.DataFrame,
    folds: pd.DataFrame,
    feature_columns: tuple[str, ...],
    checkpoint: dict[str, Any] | None,
    config: LocationMassFieldConfig,
    device: torch.device,
    run_dir: Path,
    target_spec: ChannelTargetSpec,
) -> dict[str, Any]:
    rotating_dir = run_dir / "rotating_holdout"
    rotating_dir.mkdir(parents=True, exist_ok=True)
    if config.selected_fold_ids is None and int(config.num_folds_to_run or 0) == 1:
        fold_ids = tuple(range(config.n_folds))
        LOGGER.info(
            "Rotating holdout enabled with default num_folds_to_run=1; using all folds for rotation: %s",
            fold_ids,
        )
    else:
        fold_ids = v3b.folds_to_run(config)  # type: ignore[arg-type]
    active_fold_id: int | None = None
    active_prepared: FoldPreparedDataV5 | None = None
    active_loader: DataLoader | None = None

    def load_active_fold(fold_id: int) -> tuple[FoldPreparedDataV5, DataLoader]:
        nonlocal active_fold_id, active_prepared, active_loader
        if active_fold_id == fold_id and active_prepared is not None and active_loader is not None:
            return active_prepared, active_loader
        active_fold_id = None
        active_prepared = None
        active_loader = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        prepared = prepare_fold_data(
            df=df,
            folds=folds,
            feature_columns=feature_columns,
            checkpoint=checkpoint,
            config=config,
            fold_id=fold_id,
            target_spec=target_spec,
        )
        summary = channel_summary(prepared)
        fold_dir = rotating_dir / f"fold_{fold_id}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(fold_dir / "channel_summary.csv", index=False)
        LOGGER.info("rotating holdout fold=%s (lazy prepared)", fold_id)
        log_channel_summary(summary)
        dataset = build_dataset_from_prepared(prepared, config)
        if len(dataset) == 0:
            raise RuntimeError(f"Fold {fold_id} produced no training patches in rotating holdout mode")
        loader = make_training_loader(dataset, config=config, fold_id=fold_id, device=device)
        active_fold_id = fold_id
        active_prepared = prepared
        active_loader = loader
        return prepared, loader

    model_kwargs = model_kwargs_from_config(
        config,
        feature_channels=len(feature_columns),
        n_output_channels=len(target_spec.categories),
        checkpoint=checkpoint,
    )
    model = AutoencoderBackboneMassFieldModelV5(**model_kwargs).to(device)
    pretrained_metadata = {"loaded": False}
    if checkpoint is not None and config.pretrained_checkpoint is not None and checkpoint.get("format") != "farmguessr_cnn_autoencode_backbone_spatial_v5":
        pretrained_metadata = v3b.load_pretrained_encoder(model, checkpoint, checkpoint_path=config.pretrained_checkpoint)  # type: ignore[arg-type]
    if checkpoint is not None and checkpoint.get("format") == "farmguessr_cnn_autoencode_backbone_spatial_v5":
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        pretrained_metadata = {"loaded": True, "checkpoint_path": str(config.resume_from), "checkpoint_format": checkpoint.get("format")}

    use_amp = bool(config.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history: list[dict[str, float]] = []
    cycle_history: list[dict[str, float]] = []
    best_cycle_score = -math.inf
    best_cycle_index = -1
    cycles_without_improvement = 0
    optimizer: torch.optim.Optimizer | None = None
    optimizer_stage = ""
    center_weight = torch.from_numpy(v3b.make_gaussian_center_weight(config.patch_size, config.center_weight_sigma_fraction)).to(device)
    lw = torch.from_numpy(channel_weights(config, len(target_spec.categories), metric=False)).to(device)

    for epoch in range(1, max(1, int(config.epochs)) + 1):
        holdout_fold = fold_ids[(epoch - 1) % len(fold_ids)]
        prepared, loader = load_active_fold(holdout_fold)
        frozen = epoch <= max(0, int(config.freeze_backbone_epochs))
        desired_stage = "decoder_only" if frozen else "joint"
        if desired_stage != optimizer_stage:
            optimizer_stage = desired_stage
            v3b.set_backbone_frozen(model, frozen)  # type: ignore[arg-type]
            optimizer = v3b.make_optimizer(model, config, include_encoder=not frozen)  # type: ignore[arg-type]
        assert optimizer is not None
        v3b.set_backbone_frozen(model, frozen)  # type: ignore[arg-type]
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
            loss_weights=lw,
            channel_names=target_spec.categories,
            backbone_frozen=frozen,
        )
        val_metrics, stitched, pred_frame = validate_prepared_fold(model=model, prepared=prepared, config=config, device=device)
        score = float(val_metrics.get("v5_model_selection_score", math.nan))
        row = {
            "epoch": float(epoch),
            "holdout_fold_id": float(holdout_fold),
            "optimizer_stage": optimizer_stage,
            "backbone_frozen": float(frozen),
            "val_score": score,
            **train_metrics,
            **val_metrics,
            **v3b.optimizer_learning_rates(optimizer),
        }
        history.append(row)

        if config.save_validation_predictions:
            v3b.write_validation_predictions(rotating_dir / f"fold_{holdout_fold}" / "validation_predictions.parquet", pred_frame)
        if config.save_validation_artifacts:
            save_validation_artifacts(rotating_dir / f"fold_{holdout_fold}", prepared=prepared, stitched=stitched, config=config)
        save_v5_checkpoint(
            rotating_dir / "latest_checkpoint.pt",
            model=model,
            optimizer=optimizer,
            optimizer_stage=optimizer_stage,
            config=config,
            feature_columns=feature_columns,
            normalizer=prepared.normalizer,
            channel_names=target_spec.categories,
            fold_id=holdout_fold,
            epoch=epoch,
            best_epoch=best_cycle_index * max(1, len(fold_ids)) if best_cycle_index > 0 else -1,
            best_validation_score=best_cycle_score,
            history=history,
            metrics=val_metrics,
            pretrained_metadata=pretrained_metadata,
            topology=prepared.topology,
            masks_metadata={"rotating_holdout": True},
        )
        if config.log_every > 0 and epoch % config.log_every == 0:
            log_epoch_tables(
                epoch=epoch,
                fold_id=holdout_fold,
                stage=optimizer_stage,
                frozen=frozen,
                channel_names=target_spec.categories,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                learning_rates=v3b.optimizer_learning_rates(optimizer),
            )

        if epoch % len(fold_ids) == 0:
            cycle_index = epoch // len(fold_ids)
            cycle_rows = history[-len(fold_ids):]
            cycle_avg = {
                "cycle_index": float(cycle_index),
                "cycle_avg_val_score": float(np.nanmean([row.get("val_score", math.nan) for row in cycle_rows])),
                "cycle_avg_weighted_macro_occ_ap": float(np.nanmean([row.get("weighted_macro_occ_ap", math.nan) for row in cycle_rows])),
                "cycle_avg_weighted_macro_occ_best_f1": float(np.nanmean([row.get("weighted_macro_occ_best_f1", math.nan) for row in cycle_rows])),
                "cycle_avg_weighted_macro_patch_head_log_mae": float(np.nanmean([row.get("weighted_macro_patch_head_log_mae", math.nan) for row in cycle_rows])),
                "cycle_avg_weighted_macro_global_log_total_abs_error": float(np.nanmean([row.get("weighted_macro_global_log_total_abs_error", math.nan) for row in cycle_rows])),
                "cycle_avg_weighted_macro_top_10pct_overlap": float(np.nanmean([row.get("weighted_macro_top_10pct_overlap", math.nan) for row in cycle_rows])),
            }
            cycle_history.append(cycle_avg)
            LOGGER.info(
                "Rotation cycle %s avg: score=%.5f occ_ap=%.4f best_f1=%.4f patch_mae=%.4f global_err=%.4f top10=%.4f",
                cycle_index,
                cycle_avg["cycle_avg_val_score"],
                cycle_avg["cycle_avg_weighted_macro_occ_ap"],
                cycle_avg["cycle_avg_weighted_macro_occ_best_f1"],
                cycle_avg["cycle_avg_weighted_macro_patch_head_log_mae"],
                cycle_avg["cycle_avg_weighted_macro_global_log_total_abs_error"],
                cycle_avg["cycle_avg_weighted_macro_top_10pct_overlap"],
            )
            if cycle_avg["cycle_avg_val_score"] > best_cycle_score + 1e-12:
                best_cycle_score = cycle_avg["cycle_avg_val_score"]
                best_cycle_index = cycle_index
                cycles_without_improvement = 0
                save_v5_checkpoint(
                    rotating_dir / "best_by_cycle_average.pt",
                    model=model,
                    optimizer=optimizer,
                    optimizer_stage=optimizer_stage,
                    config=config,
                    feature_columns=feature_columns,
                    normalizer=prepared.normalizer,
                    channel_names=target_spec.categories,
                    fold_id=holdout_fold,
                    epoch=epoch,
                    best_epoch=epoch,
                    best_validation_score=best_cycle_score,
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

    active_fold_id = None
    active_prepared = None
    active_loader = None
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    v3b.write_rows_csv(rotating_dir / "training_history.csv", history)
    v3b.write_rows_csv(rotating_dir / "cycle_history.csv", cycle_history)
    summary = {
        "rotating_holdout_enabled": True,
        "fold_rotation_order": list(fold_ids),
        "best_cycle_index": float(best_cycle_index),
        "best_cycle_score": float(best_cycle_score),
        "cycles_completed": float(len(cycle_history)),
    }
    v3b.write_text_atomic(rotating_dir / "summary.json", json.dumps(v3b.to_jsonable(summary), indent=2, sort_keys=True))
    return {
        "run_dir": str(rotating_dir),
        "mode": "rotating_holdout",
        "best_cycle_index": best_cycle_index,
        "best_cycle_score": best_cycle_score,
        "fold_rotation_order": list(fold_ids),
    }


def run_cross_validation(config: LocationMassFieldConfig) -> dict[str, Any]:
    validate_config(config)
    v3b.set_random_seed(config.random_seed)
    run_dir = config.output_dir / config.experiment_name if config.experiment_name else config.output_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    device = select_torch_device()
    checkpoint = None
    if config.resume_from is not None:
        checkpoint = load_trusted_checkpoint(config.resume_from, map_location=device)
    elif config.pretrained_checkpoint is not None:
        checkpoint = load_trusted_checkpoint(config.pretrained_checkpoint, map_location=device)
    df = load_training_table(config.training_table)
    target_spec = infer_channel_spec(df, config, checkpoint=checkpoint)
    feature_columns = select_feature_columns_v5(df, config=config, checkpoint=checkpoint, target_spec=target_spec)
    benchmark_config = v3b.make_benchmark_config(config)  # type: ignore[arg-type]
    fold_df = table_for_fold_assignment(df, target_spec=target_spec, config=config)
    folds = get_or_create_fold_assignments(fold_df, benchmark_config)
    fold_summary = summarize_folds(folds)
    fold_summary.to_csv(run_dir / "fold_summary.csv", index=False)
    if config.rotating_holdout_enabled and config.selected_fold_ids is None and int(config.num_folds_to_run or 0) == 1:
        fold_ids = tuple(range(config.n_folds))
    else:
        fold_ids = v3b.folds_to_run(config)  # type: ignore[arg-type]
    LOGGER.info("Selected folds: %s", fold_ids)
    LOGGER.info("Output channels: %s", list(target_spec.categories))
    LOGGER.info("Target mode: %s", target_spec.mode)
    LOGGER.info("Feature columns: %s", len(feature_columns))
    LOGGER.info("Fold summary:\n%s", fold_summary.to_string(index=False))
    if config.rotating_holdout_enabled:
        result = run_rotating_holdout_training(df=df, folds=folds, feature_columns=feature_columns, checkpoint=checkpoint, config=config, device=device, run_dir=run_dir, target_spec=target_spec)
        v3b.write_text_atomic(run_dir / "run_result.json", json.dumps(v3b.to_jsonable(result), indent=2, sort_keys=True))
        return result
    results = []
    for fold_id in fold_ids:
        results.append(train_one_fold(df=df, folds=folds, feature_columns=feature_columns, checkpoint=checkpoint, config=config, fold_id=fold_id, device=device, run_dir=run_dir, target_spec=target_spec))
    metrics_df = pd.DataFrame([r.metrics for r in results])
    summary_df = summarize_metric_table(metrics_df) if not metrics_df.empty else pd.DataFrame()
    metrics_df.to_csv(run_dir / "fold_metrics.csv", index=False)
    summary_df.to_csv(run_dir / "aggregate_metrics.csv", index=False)
    result = {"run_dir": str(run_dir), "folds_run": list(fold_ids), "best_score_mean": float(metrics_df["v5_model_selection_score"].mean(skipna=True)) if "v5_model_selection_score" in metrics_df else math.nan}
    v3b.write_text_atomic(run_dir / "run_result.json", json.dumps(v3b.to_jsonable(result), indent=2, sort_keys=True))
    return result


def validate_config(config: LocationMassFieldConfig) -> None:
    if not config.training_table.exists():
        raise FileNotFoundError(f"Training table not found: {config.training_table}")
    if config.pretrained_checkpoint is not None and not config.pretrained_checkpoint.exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {config.pretrained_checkpoint}")
    if config.resume_from is not None and not config.resume_from.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {config.resume_from}")
    if config.patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if config.train_patch_stride <= 0 or config.inference_patch_stride <= 0:
        raise ValueError("patch strides must be positive")
    if config.n_folds <= 0:
        raise ValueError("n_folds must be positive")
    if config.shared_decoder_stages not in {2, 3, 4}:
        raise ValueError("shared_decoder_stages must be 2, 3, or 4")


def serialize_config(config: LocationMassFieldConfig) -> dict[str, Any]:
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
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument("--farm-type-column", default=None)
    parser.add_argument("--animal-count-column", default=None)
    parser.add_argument("--farm-type-categories", default=None)
    parser.add_argument("--shared-decoder-stages", type=int, default=None)
    parser.add_argument("--branch-decoder-channels", default=None)
    parser.add_argument("--branch-dropout", type=float, default=None)
    parser.add_argument("--occupancy-loss-weight", type=float, default=None)
    parser.add_argument("--positive-mass-loss-weight", type=float, default=None)
    parser.add_argument("--zero-mass-loss-weight", type=float, default=None)
    parser.add_argument("--patch-mass-loss-weight", type=float, default=None)
    parser.add_argument("--dense-patch-mass-loss-weight", type=float, default=None)
    parser.add_argument("--channel-loss-weights", default=None)
    parser.add_argument("--channel-metric-weights", default=None)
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


def config_from_args(args: argparse.Namespace) -> LocationMassFieldConfig:
    values = load_config(args.config)
    overrides = {
        "training_table": args.training_table,
        "output_dir": args.output_dir,
        "fold_assignment_path": args.fold_assignment_path,
        "experiment_name": args.experiment_name,
        "pretrained_checkpoint": args.pretrained_checkpoint,
        "resume_from": args.resume_from,
        "farm_type_column": args.farm_type_column,
        "animal_count_column": args.animal_count_column,
        "farm_type_categories": parse_csv_tuple(args.farm_type_categories, cast=str),
        "shared_decoder_stages": args.shared_decoder_stages,
        "branch_decoder_channels": parse_csv_tuple(args.branch_decoder_channels, cast=int),
        "branch_dropout": args.branch_dropout,
        "occupancy_loss_weight": args.occupancy_loss_weight,
        "positive_mass_loss_weight": args.positive_mass_loss_weight,
        "zero_mass_loss_weight": args.zero_mass_loss_weight,
        "patch_mass_loss_weight": args.patch_mass_loss_weight,
        "dense_patch_mass_loss_weight": args.dense_patch_mass_loss_weight,
        "channel_loss_weights": parse_csv_tuple(args.channel_loss_weights, cast=float),
        "channel_metric_weights": parse_csv_tuple(args.channel_metric_weights, cast=float),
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
    for key in ("training_table", "output_dir", "pretrained_checkpoint", "resume_from", "fold_assignment_path"):
        if key in values and values[key] not in (None, ""):
            values[key] = Path(values[key]).expanduser()
    if "selected_fold_ids" in values and values["selected_fold_ids"] is not None and isinstance(values["selected_fold_ids"], str):
        values["selected_fold_ids"] = parse_fold_ids(values["selected_fold_ids"])
    if "num_folds_to_run" in values and isinstance(values["num_folds_to_run"], str):
        values["num_folds_to_run"] = parse_num_folds_to_run(values["num_folds_to_run"])
    for key in ("farm_type_categories", "branch_decoder_channels", "channel_loss_weights", "channel_metric_weights"):
        if key in values and isinstance(values[key], list):
            values[key] = tuple(values[key])
    return LocationMassFieldConfig(**values)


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
