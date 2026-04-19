"""CNN autoencoder v5 pretraining over FarmGuessr grid-level feature rasters.

This module is intentionally not a benchmark model. It trains a reusable
spatial encoder on unlabeled grid cells from the prepared training countries
and Slovakia. Coordinate columns are used only to place cells on the grid; they
are never passed as feature channels.

V5 keeps the v4 grid-level masked reconstruction and latent consistency setup,
then adds spatial self-attention at the encoder bottleneck plus a mask-ratio
warmup schedule for the first training epochs.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAINING_TABLE = PROJECT_ROOT / "outputs" / "ml_prepared" / "training_ml_prepared_grid_level_200m.parquet"
DEFAULT_SLOVAKIA_TABLE = PROJECT_ROOT / "outputs" / "ml_prepared" / "slovakia_ml_prepared_grid_level_200m.parquet"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "autoencoders" / "torch_cnn_autoencoder_v5.pt"
DEFAULT_RESUME_PATH = PROJECT_ROOT / "outputs" / "autoencoders" / "my_torch_cnn_autoencoder_v5_01.pt"
OHE_FAMILY_PREFIXES = (
    "clc_code_",
    "nearest_road_class_",
    "forest_type_2015_mode_cell_",
    "water_wetness_2018_mode_cell_",
    "clc_change_2012_mode_cell_",
    "clc_change_2018_mode_cell_",
    "clc_changed_mode_cell_",
)
FORBIDDEN_FEATURE_COLUMNS = {
    "herd_type_label",
    "herd_size",
    "herd_long",
    "herd_lat",
    "nuts3_id",
    "nuts2_id",
    "lau_id",
    "cell_id",
    "country_code",
    "x_3035",
    "y_3035",
    "geometry",
}


@dataclass
class AutoencoderConfig:
    """Configuration for CNN autoencoder pretraining."""

    training_table: Path = DEFAULT_TRAINING_TABLE
    slovakia_table: Path = DEFAULT_SLOVAKIA_TABLE
    output_path: Path = DEFAULT_OUTPUT_PATH
    grid_resolution_m: float = 200.0
    patch_size: int = 160
    patch_stride: int = 80
    base_channels: int = 32
    latent_channels: int = 64
    depth: int = 4
    encoder_channel_multiplier: float = 1.0
    decoder_channel_multiplier: float = 0.375
    dropout: float = 0.10
    mask_ratio: float = 0.10
    block_mask_ratio: float = 0.30
    mask_warmup_epochs: int = 10
    validation_corruption_draws: int = 5
    block_size_min: int = 5
    block_size_max: int = 15
    family_mask_probability: float = 0.10
    cell_dropout: float = 0.05
    gaussian_noise_std: float = 0.03
    center_crop_fraction: float = 0.50
    visible_reconstruction_weight: float = 0.05
    latent_consistency_weight: float = 0.25
    consistency_loss: str = "vicreg"
    vicreg_invariance_weight: float = 15.0
    vicreg_variance_weight: float = 15.0
    vicreg_covariance_weight: float = 1.0
    projection_hidden_dim: int = 128
    projection_dim: int = 64
    consistency_stop_gradient: bool = False
    epochs: int = 100
    batch_size: int = 6
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    validation_fraction: float = 0.05
    validation_macro_tile_size: int = 256
    early_stopping_patience: int = 12
    gradient_clip_norm: float = 5.0
    save_epoch_checkpoints: bool = True
    epoch_checkpoint_dir: Path | None = None
    num_workers: int = 0
    random_seed: int = 42
    resume_from: Path | None = None
    use_amp: bool = True
    log_every: int = 1


def select_torch_device() -> torch.device:
    if _mps_is_available() and _device_is_usable(torch.device("mps")):
        return torch.device("mps")
    if torch.cuda.is_available() and _device_is_usable(torch.device("cuda")):
        return torch.device("cuda")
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


def _group_norm_groups(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class MaskedGatedConv2d(nn.Module):
    """Gated convolution with propagated validity mask."""

    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        self.stride = int(stride)
        self.feature_conv = nn.Conv2d(in_channels + 1, out_channels, kernel_size=3, stride=stride, padding=1)
        self.gate_conv = nn.Conv2d(in_channels + 1, out_channels, kernel_size=3, stride=stride, padding=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if mask.shape[-2:] != x.shape[-2:]:
            mask = F.interpolate(mask, size=x.shape[-2:], mode="nearest")
        conv_input = torch.cat([x * mask, mask], dim=1)
        updated_mask = F.max_pool2d(mask, kernel_size=3, stride=self.stride, padding=1)
        x = self.feature_conv(conv_input) * torch.sigmoid(self.gate_conv(conv_input))
        return x * updated_mask, updated_mask


class GatedResidualBlock(nn.Module):
    """Residual block built from gated convolutions."""

    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = MaskedGatedConv2d(channels, channels)
        self.norm1 = nn.GroupNorm(_group_norm_groups(channels), channels)
        self.conv2 = MaskedGatedConv2d(channels, channels)
        self.norm2 = nn.GroupNorm(_group_norm_groups(channels), channels)
        self.dropout = nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        x, mask = self.conv1(x, mask)
        x = self.dropout(F.mish(self.norm1(x)))
        x, mask = self.conv2(x, mask)
        x = self.norm2(x)
        return F.mish(x + residual) * mask, mask


class GatedResidualStage(nn.Module):
    """Projection plus residual blocks for one encoder stage."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float, *, use_attention: bool = False) -> None:
        super().__init__()
        self.proj = MaskedGatedConv2d(in_channels, out_channels)
        self.norm = nn.GroupNorm(_group_norm_groups(out_channels), out_channels)
        self.block1 = GatedResidualBlock(out_channels, dropout)
        self.block2 = GatedResidualBlock(out_channels, dropout)
        self.attention = SpatialSelfAttentionBlock(out_channels, dropout=dropout) if use_attention else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, mask = self.proj(x, mask)
        x = F.mish(self.norm(x))
        x, mask = self.block1(x, mask)
        x, mask = self.block2(x, mask)
        if self.attention is not None:
            x = self.attention(x, mask)
        return x, mask


class SpatialSelfAttentionBlock(nn.Module):
    """Lightweight spatial transformer block for the bottleneck feature map."""

    def __init__(self, channels: int, *, dropout: float, heads: int = 4) -> None:
        super().__init__()
        heads = min(int(heads), int(channels))
        while heads > 1 and channels % heads != 0:
            heads -= 1
        hidden_channels = max(channels, channels * 2)
        self.norm1 = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=max(1, heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(channels)
        self.feed_forward = nn.Sequential(
            nn.Linear(channels, hidden_channels),
            nn.Mish(),
            nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_channels, channels),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        positions = self._positional_encoding(height, width, channels, device=x.device, dtype=x.dtype)
        valid_tokens = mask.flatten(2).squeeze(1).gt(0.0)
        if valid_tokens.shape[1] != tokens.shape[1]:
            valid_tokens = torch.ones(
                (batch_size, height * width),
                dtype=torch.bool,
                device=x.device,
            )
        valid_tokens = torch.where(
            valid_tokens.any(dim=1, keepdim=True),
            valid_tokens,
            torch.ones_like(valid_tokens),
        )

        normalized = self.norm1(tokens + positions)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=~valid_tokens,
            need_weights=False,
        )
        tokens = tokens + self.dropout(attended)
        tokens = tokens + self.dropout(self.feed_forward(self.norm2(tokens)))
        x = tokens.transpose(1, 2).reshape(batch_size, channels, height, width)
        return x * mask

    @staticmethod
    def _positional_encoding(
        height: int,
        width: int,
        channels: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        y = torch.linspace(-1.0, 1.0, steps=height, device=device, dtype=dtype)
        x = torch.linspace(-1.0, 1.0, steps=width, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        components_per_axis = max(1, math.ceil(channels / 4))
        frequencies = torch.arange(components_per_axis, device=device, dtype=dtype)
        frequencies = torch.pow(torch.as_tensor(10000.0, device=device, dtype=dtype), -frequencies / components_per_axis)
        position_components = torch.cat(
            [
                torch.sin(grid_y[..., None] * frequencies),
                torch.cos(grid_y[..., None] * frequencies),
                torch.sin(grid_x[..., None] * frequencies),
                torch.cos(grid_x[..., None] * frequencies),
            ],
            dim=-1,
        )
        positions = position_components.reshape(height * width, -1)
        if positions.shape[1] < channels:
            positions = F.pad(positions, (0, channels - positions.shape[1]))
        return positions[:, :channels].unsqueeze(0)


class ResidualConvBlock(nn.Module):
    """Plain residual block for decoder feature refinement."""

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
        return F.mish(self.block(x) + x)


class FarmGridEncoder(nn.Module):
    """CNN encoder for spatial FarmGuessr feature patches."""

    def __init__(
        self,
        *,
        input_channels: int,
        base_channels: int,
        latent_channels: int,
        depth: int,
        channel_multiplier: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if input_channels <= 0:
            raise ValueError("input_channels must be positive")
        if depth <= 0:
            raise ValueError("depth must be positive")

        channels = [
            max(1, int(round(base_channels * float(channel_multiplier) * (2**level))))
            for level in range(depth)
        ]
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        in_channels = input_channels
        for out_channels in channels:
            self.stages.append(GatedResidualStage(in_channels, out_channels, dropout))
            self.downsamples.append(
                nn.ModuleDict(
                    {
                        "conv": MaskedGatedConv2d(out_channels, out_channels, stride=2),
                        "norm": nn.GroupNorm(_group_norm_groups(out_channels), out_channels),
                    }
                )
            )
            in_channels = out_channels
        self.final_stage = GatedResidualStage(in_channels, latent_channels, dropout, use_attention=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for stage, downsample in zip(self.stages, self.downsamples, strict=False):
            x, mask = stage(x, mask)
            x, mask = downsample["conv"](x, mask)
            x = F.mish(downsample["norm"](x)) * mask
        x, _ = self.final_stage(x, mask)
        return x


class FarmGridDecoder(nn.Module):
    """CNN decoder that reconstructs original feature channels."""

    def __init__(
        self,
        *,
        output_channels: int,
        base_channels: int,
        latent_channels: int,
        depth: int,
        channel_multiplier: float,
        dropout: float,
    ) -> None:
        super().__init__()
        channels = [
            max(1, int(round(base_channels * float(channel_multiplier) * (2**level))))
            for level in range(depth)
        ]
        decoder_channels = list(reversed(channels))
        blocks: list[nn.Module] = []
        in_channels = latent_channels
        for out_channels in decoder_channels:
            blocks.append(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2))
            blocks.append(ResidualConvBlock(out_channels, dropout))
            in_channels = out_channels
        blocks.append(nn.Conv2d(in_channels, output_channels, kernel_size=1))
        self.decoder = nn.Sequential(*blocks)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)


class FarmGridAutoencoder(nn.Module):
    """Denoising masked CNN autoencoder with residual gated convolutions."""

    def __init__(
        self,
        *,
        feature_channels: int,
        base_channels: int = 32,
        latent_channels: int = 128,
        depth: int = 3,
        encoder_channel_multiplier: float = 1.50,
        decoder_channel_multiplier: float = 0.50,
        projection_hidden_dim: int = 256,
        projection_dim: int = 128,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if feature_channels <= 0:
            raise ValueError("feature_channels must be positive")
        # Input layout: corrupted feature channels, known-feature mask channels,
        # and one observed-cell mask channel.
        input_channels = feature_channels * 2 + 1
        self.feature_channels = int(feature_channels)
        self.encoder = FarmGridEncoder(
            input_channels=input_channels,
            base_channels=base_channels,
            latent_channels=latent_channels,
            depth=depth,
            channel_multiplier=encoder_channel_multiplier,
            dropout=dropout,
        )
        self.decoder = FarmGridDecoder(
            output_channels=feature_channels,
            base_channels=base_channels,
            latent_channels=latent_channels,
            depth=depth,
            channel_multiplier=decoder_channel_multiplier,
            dropout=dropout,
        )
        self.projection_head = nn.Sequential(
            nn.Linear(latent_channels, projection_hidden_dim),
            nn.LayerNorm(projection_hidden_dim),
            nn.Mish(),
            nn.Linear(projection_hidden_dim, projection_dim),
        )

    def encode(self, model_input: torch.Tensor) -> torch.Tensor:
        return self.encoder(model_input, self._initial_validity_mask(model_input))

    def project_latent(self, latent: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(latent, output_size=1).flatten(1)
        return self.projection_head(pooled)

    def forward(self, model_input: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encode(model_input))

    def forward_with_latent(self, model_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(model_input)
        return self.decoder(latent), latent

    def _initial_validity_mask(self, model_input: torch.Tensor) -> torch.Tensor:
        known_masks = model_input[:, self.feature_channels : self.feature_channels * 2]
        observed_mask = model_input[:, -1:, :, :]
        valid = known_masks.amax(dim=1, keepdim=True).gt(0.0) & observed_mask.gt(0.0)
        return valid.to(dtype=model_input.dtype)


@dataclass(frozen=True)
class PreparedRasterData:
    """Normalized row features plus grid positions for autoencoder training."""

    features: np.ndarray
    grid_rows: np.ndarray
    grid_cols: np.ndarray
    feature_columns: tuple[str, ...]
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    x_min: float
    y_min: float
    n_rows: int
    n_cols: int


@dataclass(frozen=True)
class PatchGroups:
    origins: tuple[tuple[int, int], ...]
    groups: dict[tuple[int, int], np.ndarray]


class RasterPatchDataset(Dataset):
    """Patch dataset with on-the-fly masking and denoising corruption."""

    def __init__(
        self,
        *,
        features: np.ndarray,
        grid_rows: np.ndarray,
        grid_cols: np.ndarray,
        patch_size: int,
        patch_stride: int,
        n_rows: int,
        n_cols: int,
        mask_ratio: float,
        block_mask_ratio: float,
        block_size_min: int,
        block_size_max: int,
        family_mask_probability: float,
        cell_dropout: float,
        gaussian_noise_std: float,
        center_crop_fraction: float,
        feature_groups: tuple[np.ndarray, ...],
        deterministic_seed: int | None = None,
        corruption_draw: int = 0,
    ) -> None:
        self.features = features.astype(np.float32, copy=False)
        self.grid_rows = grid_rows.astype(np.int32, copy=False)
        self.grid_cols = grid_cols.astype(np.int32, copy=False)
        self.patch_size = int(patch_size)
        self.mask_ratio = float(mask_ratio)
        self.block_mask_ratio = float(block_mask_ratio)
        self.block_size_min = int(block_size_min)
        self.block_size_max = int(block_size_max)
        self.family_mask_probability = float(family_mask_probability)
        self.cell_dropout = float(cell_dropout)
        self.gaussian_noise_std = float(gaussian_noise_std)
        self.center_crop_fraction = float(center_crop_fraction)
        self.feature_groups = feature_groups
        self.deterministic_seed = deterministic_seed
        self.corruption_draw = int(corruption_draw)
        patch_groups = make_patch_groups(
            self.grid_rows,
            self.grid_cols,
            patch_size=patch_size,
            stride=patch_stride,
            n_rows=n_rows,
            n_cols=n_cols,
        )
        self.origins = patch_groups.origins
        self.groups = patch_groups.groups

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, item: int):
        row0, col0 = self.origins[item]
        indices = self.groups[(row0, col0)]
        clean, observed = make_feature_patch(
            features=self.features,
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            indices=indices,
            row0=row0,
            col0=col0,
            patch_size=self.patch_size,
        )
        corrupted_a, known_mask_a, reconstruction_mask_a = self._corrupt_patch(clean, observed, item=item, view=0)
        corrupted_b, known_mask_b, reconstruction_mask_b = self._corrupt_patch(clean, observed, item=item, view=1)
        model_input_a = np.concatenate([corrupted_a, known_mask_a, observed[None].astype(np.float32)], axis=0)
        model_input_b = np.concatenate([corrupted_b, known_mask_b, observed[None].astype(np.float32)], axis=0)
        observed_feature_mask = np.broadcast_to(observed[None], clean.shape).astype(bool)
        center_loss_mask = make_center_crop_mask(
            patch_size=self.patch_size,
            crop_fraction=self.center_crop_fraction,
            channels=clean.shape[0],
        )
        return (
            torch.from_numpy(model_input_a.astype(np.float32, copy=False)),
            torch.from_numpy(model_input_b.astype(np.float32, copy=False)),
            torch.from_numpy(clean.astype(np.float32, copy=False)),
            torch.from_numpy(reconstruction_mask_a.copy()),
            torch.from_numpy(reconstruction_mask_b.copy()),
            torch.from_numpy(observed_feature_mask.copy()),
            torch.from_numpy(center_loss_mask),
        )

    def _corrupt_patch(
        self,
        clean: np.ndarray,
        observed: np.ndarray,
        *,
        item: int,
        view: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.deterministic_seed is None:
            return self._corrupt_patch_with_current_rng(clean, observed)

        state = np.random.get_state()
        try:
            np.random.seed(self._corruption_seed(item=item, view=view))
            return self._corrupt_patch_with_current_rng(clean, observed)
        finally:
            np.random.set_state(state)

    def _corrupt_patch_with_current_rng(
        self,
        clean: np.ndarray,
        observed: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return corrupt_patch(
            clean=clean,
            observed=observed,
            mask_ratio=self.mask_ratio,
            block_mask_ratio=self.block_mask_ratio,
            block_size_min=self.block_size_min,
            block_size_max=self.block_size_max,
            family_mask_probability=self.family_mask_probability,
            cell_dropout=self.cell_dropout,
            gaussian_noise_std=self.gaussian_noise_std,
            feature_groups=self.feature_groups,
        )

    def _corruption_seed(self, *, item: int, view: int) -> int:
        seed = int(self.deterministic_seed or 0)
        seed += int(item) * 1_000_003
        seed += int(self.corruption_draw) * 104_729
        seed += int(view) * 9_176
        return seed % (2**32 - 1)


def load_prepared_raster_data(config: AutoencoderConfig) -> PreparedRasterData:
    """Read training and Slovakia prepared tables and normalize safe features."""

    train = pd.read_parquet(config.training_table)
    slovakia = pd.read_parquet(config.slovakia_table)
    for name, df in (("training", train), ("slovakia", slovakia)):
        missing = {"x_3035", "y_3035"} - set(df.columns)
        if missing:
            raise ValueError(f"{name} table is missing coordinate metadata required for raster placement: {missing}")

    feature_columns = select_feature_columns(train, slovakia)
    if not feature_columns:
        raise ValueError("No usable numeric feature columns remain after forbidden-column filtering")

    combined = pd.concat(
        [
            train[["x_3035", "y_3035", *feature_columns]],
            slovakia[["x_3035", "y_3035", *feature_columns]],
        ],
        axis=0,
        ignore_index=True,
    )
    features = combined.loc[:, feature_columns].to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(features).all():
        col_medians = np.nanmedian(np.where(np.isfinite(features), features, np.nan), axis=0).astype(np.float32)
        col_medians = np.nan_to_num(col_medians, nan=0.0, posinf=0.0, neginf=0.0)
        bad_rows, bad_cols = np.where(~np.isfinite(features))
        features[bad_rows, bad_cols] = col_medians[bad_cols]

    feature_mean = features.mean(axis=0, dtype=np.float64).astype(np.float32)
    feature_scale = features.std(axis=0, dtype=np.float64).astype(np.float32)
    feature_scale[feature_scale < 1e-6] = 1.0
    features = ((features - feature_mean) / feature_scale).astype(np.float32, copy=False)

    x = combined["x_3035"].to_numpy(dtype=float)
    y = combined["y_3035"].to_numpy(dtype=float)
    x_min = float(np.nanmin(x))
    y_min = float(np.nanmin(y))
    grid_cols = np.rint((x - x_min) / float(config.grid_resolution_m)).astype(np.int32)
    grid_rows = np.rint((y - y_min) / float(config.grid_resolution_m)).astype(np.int32)

    return PreparedRasterData(
        features=features,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        feature_columns=tuple(feature_columns),
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        x_min=x_min,
        y_min=y_min,
        n_rows=int(grid_rows.max()) + 1,
        n_cols=int(grid_cols.max()) + 1,
    )


def select_feature_columns(train: pd.DataFrame, slovakia: pd.DataFrame) -> list[str]:
    """Select common numeric feature columns, excluding target/leakage metadata."""

    common = set(train.columns).intersection(slovakia.columns)
    columns: list[str] = []
    for column in train.columns:
        if column not in common or column in FORBIDDEN_FEATURE_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(train[column]) and pd.api.types.is_numeric_dtype(slovakia[column]):
            columns.append(column)
    return columns


def build_feature_groups(feature_columns: tuple[str, ...]) -> tuple[np.ndarray, ...]:
    """Group related grid-level features so families can be masked together."""

    groups: dict[str, list[int]] = {}
    for index, column in enumerate(feature_columns):
        key = feature_family_key(column)
        groups.setdefault(key, []).append(index)
    return tuple(
        np.asarray(indices, dtype=np.int64)
        for indices in groups.values()
        if len(indices) > 1
    )


def feature_family_key(column: str) -> str:
    """Return a stable family key for grid-level feature masking."""

    for prefix in OHE_FAMILY_PREFIXES:
        if column.startswith(prefix):
            return prefix.rstrip("_")
    if column.endswith("_cell"):
        return column.removesuffix("_cell")
    return column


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
    if stride > patch_size:
        raise ValueError("patch_stride should be <= patch_size so every grouped cell fits in its patch")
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


def corrupt_patch(
    *,
    clean: np.ndarray,
    observed: np.ndarray,
    mask_ratio: float,
    block_mask_ratio: float,
    block_size_min: int,
    block_size_max: int,
    family_mask_probability: float,
    cell_dropout: float,
    gaussian_noise_std: float,
    feature_groups: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mask structured spatial regions and feature groups."""

    observed_feature_mask = np.broadcast_to(observed[None], clean.shape)
    hidden = (np.random.random(clean.shape) < float(mask_ratio)) & observed_feature_mask
    hidden |= make_block_mask(
        observed=observed,
        channels=clean.shape[0],
        target_ratio=block_mask_ratio,
        block_size_min=block_size_min,
        block_size_max=block_size_max,
    )
    hidden |= make_group_mask(
        observed=observed,
        groups=feature_groups,
        probability=family_mask_probability,
        channels=clean.shape[0],
    )
    if cell_dropout > 0:
        dropped_cells = (np.random.random(observed.shape) < float(cell_dropout)) & observed
        hidden |= np.broadcast_to(dropped_cells[None], clean.shape)
    hidden &= observed_feature_mask
    if not hidden.any() and observed.any():
        observed_positions = np.argwhere(observed)
        row, col = observed_positions[np.random.randint(0, len(observed_positions))]
        channel = np.random.randint(0, clean.shape[0])
        hidden[channel, row, col] = True

    corrupted = clean.copy()
    known_mask = observed_feature_mask & ~hidden
    corrupted[hidden] = 0.0
    if gaussian_noise_std > 0:
        noise = np.random.normal(0.0, float(gaussian_noise_std), size=clean.shape).astype(np.float32)
        corrupted = np.where(known_mask, corrupted + noise, corrupted)
    corrupted = np.where(observed_feature_mask, corrupted, 0.0).astype(np.float32, copy=False)
    return corrupted, known_mask.astype(np.float32), hidden.astype(bool)


def make_block_mask(
    *,
    observed: np.ndarray,
    channels: int,
    target_ratio: float,
    block_size_min: int,
    block_size_max: int,
) -> np.ndarray:
    """Mask contiguous spatial windows across all feature channels."""

    hidden_cells = np.zeros_like(observed, dtype=bool)
    if target_ratio <= 0 or not observed.any():
        return np.broadcast_to(hidden_cells[None], (channels, *observed.shape)).copy()

    target_cells = max(1, int(round(float(target_ratio) * int(observed.sum()))))
    max_attempts = max(8, target_cells * 4)
    block_size_min = max(1, int(block_size_min))
    block_size_max = max(block_size_min, int(block_size_max))
    attempts = 0
    while int((hidden_cells & observed).sum()) < target_cells and attempts < max_attempts:
        attempts += 1
        block_h = np.random.randint(block_size_min, block_size_max + 1)
        block_w = np.random.randint(block_size_min, block_size_max + 1)
        row0 = np.random.randint(0, max(1, observed.shape[0] - block_h + 1))
        col0 = np.random.randint(0, max(1, observed.shape[1] - block_w + 1))
        block = np.zeros_like(observed, dtype=bool)
        block[row0 : row0 + block_h, col0 : col0 + block_w] = True
        if (block & observed).any():
            hidden_cells |= block
    hidden_cells &= observed
    return np.broadcast_to(hidden_cells[None], (channels, *observed.shape)).copy()


def make_group_mask(
    *,
    observed: np.ndarray,
    groups: tuple[np.ndarray, ...],
    probability: float,
    channels: int,
) -> np.ndarray:
    hidden = np.zeros((channels, *observed.shape), dtype=bool)
    if probability <= 0 or not groups or not observed.any():
        return hidden
    observed_cells = observed[None]
    for group in groups:
        if np.random.random() < float(probability):
            hidden[group, :, :] |= observed_cells
    return hidden


def make_center_crop_mask(*, patch_size: int, crop_fraction: float, channels: int) -> np.ndarray:
    if crop_fraction >= 1.0:
        return np.ones((channels, patch_size, patch_size), dtype=bool)
    crop_size = max(1, int(round(patch_size * float(crop_fraction))))
    crop_size = min(patch_size, crop_size)
    row0 = (patch_size - crop_size) // 2
    col0 = (patch_size - crop_size) // 2
    mask = np.zeros((channels, patch_size, patch_size), dtype=bool)
    mask[:, row0 : row0 + crop_size, col0 : col0 + crop_size] = True
    return mask


def reconstruction_loss(
    reconstructed: torch.Tensor,
    target: torch.Tensor,
    reconstruction_mask: torch.Tensor,
    observed_feature_mask: torch.Tensor,
    center_loss_mask: torch.Tensor,
    *,
    visible_weight: float,
) -> torch.Tensor:
    return reconstruction_loss_components(
        reconstructed,
        target,
        reconstruction_mask,
        observed_feature_mask,
        center_loss_mask,
        visible_weight=visible_weight,
    )["total"]


def reconstruction_loss_components(
    reconstructed: torch.Tensor,
    target: torch.Tensor,
    reconstruction_mask: torch.Tensor,
    observed_feature_mask: torch.Tensor,
    center_loss_mask: torch.Tensor,
    *,
    visible_weight: float,
) -> dict[str, torch.Tensor]:
    raw = F.smooth_l1_loss(reconstructed, target, reduction="none")
    reconstruction_mask = reconstruction_mask.to(dtype=raw.dtype)
    observed_feature_mask = observed_feature_mask.to(dtype=raw.dtype)
    center_loss_mask = center_loss_mask.to(dtype=raw.dtype)
    centered_reconstruction_mask = reconstruction_mask * center_loss_mask
    centered_reconstruction_mask = torch.where(
        centered_reconstruction_mask.sum() > 0,
        centered_reconstruction_mask,
        reconstruction_mask,
    )
    masked_loss = (
        (raw * centered_reconstruction_mask).sum()
        / centered_reconstruction_mask.sum().clamp_min(1.0)
    )
    if visible_weight <= 0:
        zero = masked_loss.detach() * 0.0
        return {
            "total": masked_loss,
            "masked": masked_loss,
            "visible": zero,
            "weighted_visible": zero,
        }
    centered_observed_mask = observed_feature_mask * center_loss_mask
    centered_observed_mask = torch.where(
        centered_observed_mask.sum() > 0,
        centered_observed_mask,
        observed_feature_mask,
    )
    visible_loss = (raw * centered_observed_mask).sum() / centered_observed_mask.sum().clamp_min(1.0)
    weighted_visible = float(visible_weight) * visible_loss
    return {
        "total": masked_loss + weighted_visible,
        "masked": masked_loss,
        "visible": visible_loss,
        "weighted_visible": weighted_visible,
    }


def latent_consistency_loss(
    projection_a: torch.Tensor,
    projection_b: torch.Tensor,
    *,
    method: str,
    stop_gradient: bool,
    invariance_weight: float,
    variance_weight: float,
    covariance_weight: float,
) -> torch.Tensor:
    return latent_consistency_components(
        projection_a,
        projection_b,
        method=method,
        stop_gradient=stop_gradient,
        invariance_weight=invariance_weight,
        variance_weight=variance_weight,
        covariance_weight=covariance_weight,
    )["total"]


def latent_consistency_components(
    projection_a: torch.Tensor,
    projection_b: torch.Tensor,
    *,
    method: str,
    stop_gradient: bool,
    invariance_weight: float,
    variance_weight: float,
    covariance_weight: float,
) -> dict[str, torch.Tensor]:
    method = method.lower()
    if method == "vicreg":
        return vicreg_components(
            projection_a,
            projection_b,
            invariance_weight=invariance_weight,
            variance_weight=variance_weight,
            covariance_weight=covariance_weight,
        )
    if method != "cosine":
        raise ValueError(f"Unsupported consistency_loss {method!r}")
    if stop_gradient:
        projection_b = projection_b.detach()
    projection_a = F.normalize(projection_a, dim=1)
    projection_b = F.normalize(projection_b, dim=1)
    cosine = 1.0 - F.cosine_similarity(projection_a, projection_b, dim=1).mean()
    zero = cosine.detach() * 0.0
    return {
        "total": cosine,
        "cosine": cosine,
        "vicreg_invariance": zero,
        "vicreg_variance": zero,
        "vicreg_covariance": zero,
    }


def vicreg_loss(
    projection_a: torch.Tensor,
    projection_b: torch.Tensor,
    *,
    invariance_weight: float,
    variance_weight: float,
    covariance_weight: float,
) -> torch.Tensor:
    return vicreg_components(
        projection_a,
        projection_b,
        invariance_weight=invariance_weight,
        variance_weight=variance_weight,
        covariance_weight=covariance_weight,
    )["total"]


def vicreg_components(
    projection_a: torch.Tensor,
    projection_b: torch.Tensor,
    *,
    invariance_weight: float,
    variance_weight: float,
    covariance_weight: float,
) -> dict[str, torch.Tensor]:
    invariance = F.mse_loss(projection_a, projection_b)
    variance = vicreg_variance_loss(projection_a) + vicreg_variance_loss(projection_b)
    covariance = vicreg_covariance_loss(projection_a) + vicreg_covariance_loss(projection_b)
    total = (
        float(invariance_weight) * invariance
        + float(variance_weight) * variance
        + float(covariance_weight) * covariance
    )
    return {
        "total": total,
        "cosine": total.detach() * 0.0,
        "vicreg_invariance": invariance,
        "vicreg_variance": variance,
        "vicreg_covariance": covariance,
    }


def vicreg_variance_loss(projection: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    std = torch.sqrt(projection.var(dim=0, unbiased=False) + eps)
    return F.relu(1.0 - std).mean()


def vicreg_covariance_loss(projection: torch.Tensor) -> torch.Tensor:
    if projection.shape[0] <= 1:
        return projection.sum() * 0.0
    projection = projection - projection.mean(dim=0)
    covariance = (projection.T @ projection) / (projection.shape[0] - 1)
    return off_diagonal(covariance).pow(2).sum() / projection.shape[1]


def off_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = matrix.shape
    if n_rows != n_cols:
        raise ValueError("off_diagonal expects a square matrix")
    return matrix.flatten()[:-1].view(n_rows - 1, n_cols + 1)[:, 1:].flatten()


def split_patch_indices(
    patch_origins: tuple[tuple[int, int], ...],
    validation_fraction: float,
    seed: int,
    *,
    macro_tile_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_patches = len(patch_origins)
    if n_patches <= 0:
        raise ValueError("No raster patches were created")
    if macro_tile_size <= 0:
        raise ValueError("validation_macro_tile_size must be positive")

    macrotiles: dict[tuple[int, int], list[int]] = {}
    for patch_index, (row0, col0) in enumerate(patch_origins):
        key = (int(row0) // int(macro_tile_size), int(col0) // int(macro_tile_size))
        macrotiles.setdefault(key, []).append(patch_index)

    rng = np.random.default_rng(seed)
    keys = np.asarray(list(macrotiles), dtype=object)
    rng.shuffle(keys)
    target_validation = int(round(n_patches * validation_fraction))
    target_validation = min(max(target_validation, 1), max(n_patches - 1, 0))
    validation: list[int] = []
    for key in keys:
        candidate = macrotiles[tuple(key)]
        if len(validation) < target_validation or not validation:
            validation.extend(candidate)
        if len(validation) >= target_validation:
            break
    validation_set = set(validation)
    train = [index for index in range(n_patches) if index not in validation_set]
    if not train:
        train = validation[target_validation:]
        validation = validation[:target_validation]
    return np.asarray(train, dtype=np.int64), np.asarray(validation, dtype=np.int64)


def make_optimizer(model: nn.Module, config: AutoencoderConfig) -> torch.optim.Optimizer:
    name = config.optimizer.lower()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    if name == "radam":
        return torch.optim.RAdam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    raise ValueError(f"Unsupported optimizer {config.optimizer!r}")


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    config: AutoencoderConfig,
    *,
    total_steps: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    name = config.scheduler.lower()
    if name in {"", "none", "constant"}:
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_steps),
            eta_min=config.learning_rate * 0.01,
        )
    if name == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.learning_rate,
            total_steps=max(1, total_steps),
            pct_start=0.25,
            anneal_strategy="cos",
            cycle_momentum=False,
            div_factor=10.0,
            final_div_factor=100.0,
        )
    raise ValueError(f"Unsupported scheduler {config.scheduler!r}")


def scheduled_mask_ratios(config: AutoencoderConfig, epoch: int) -> tuple[float, float]:
    """Linearly ramp training mask ratios from zero to target values."""

    warmup_epochs = max(0, int(config.mask_warmup_epochs))
    if warmup_epochs <= 0:
        return float(config.mask_ratio), float(config.block_mask_ratio)
    if warmup_epochs == 1:
        progress = 1.0
    else:
        progress = min(1.0, max(0.0, float(epoch - 1) / float(warmup_epochs - 1)))
    return float(config.mask_ratio) * progress, float(config.block_mask_ratio) * progress


def set_dataset_mask_ratios(dataset: RasterPatchDataset, *, mask_ratio: float, block_mask_ratio: float) -> None:
    dataset.mask_ratio = float(mask_ratio)
    dataset.block_mask_ratio = float(block_mask_ratio)


def set_dataset_corruption_draw(dataset: RasterPatchDataset, corruption_draw: int) -> None:
    dataset.corruption_draw = int(corruption_draw)


def average_metric_dicts(metrics: list[dict[str, float]]) -> dict[str, float]:
    if not metrics:
        return {}
    keys = set().union(*(metric.keys() for metric in metrics))
    return {
        key: sum(float(metric.get(key, 0.0)) for metric in metrics) / float(len(metrics))
        for key in sorted(keys)
    }


def prefixed_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": float(value) for key, value in metrics.items()}


def make_raster_patch_dataset(
    data: PreparedRasterData,
    config: AutoencoderConfig,
    *,
    deterministic_seed: int | None,
) -> RasterPatchDataset:
    return RasterPatchDataset(
        features=data.features,
        grid_rows=data.grid_rows,
        grid_cols=data.grid_cols,
        patch_size=config.patch_size,
        patch_stride=config.patch_stride,
        n_rows=data.n_rows,
        n_cols=data.n_cols,
        mask_ratio=config.mask_ratio,
        block_mask_ratio=config.block_mask_ratio,
        block_size_min=config.block_size_min,
        block_size_max=config.block_size_max,
        family_mask_probability=config.family_mask_probability,
        cell_dropout=config.cell_dropout,
        gaussian_noise_std=config.gaussian_noise_std,
        center_crop_fraction=config.center_crop_fraction,
        feature_groups=build_feature_groups(data.feature_columns),
        deterministic_seed=deterministic_seed,
    )


def train_autoencoder(config: AutoencoderConfig) -> dict[str, Any]:
    """Train and save the CNN autoencoder checkpoint."""

    validate_config(config)
    set_random_seed(config.random_seed)
    device = select_torch_device()
    data = load_prepared_raster_data(config)
    train_dataset = make_raster_patch_dataset(data, config, deterministic_seed=None)
    validation_dataset = make_raster_patch_dataset(data, config, deterministic_seed=config.random_seed + 10_000)
    train_indices, validation_indices = split_patch_indices(
        train_dataset.origins,
        config.validation_fraction,
        config.random_seed,
        macro_tile_size=config.validation_macro_tile_size,
    )
    train_loader = DataLoader(
        Subset(train_dataset, train_indices.tolist()),
        batch_size=max(1, config.batch_size),
        shuffle=True,
        generator=torch.Generator().manual_seed(config.random_seed),
        num_workers=max(0, config.num_workers),
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
    )
    validation_loader = DataLoader(
        Subset(validation_dataset, validation_indices.tolist()),
        batch_size=max(1, config.batch_size),
        shuffle=False,
        num_workers=max(0, config.num_workers),
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
    )

    model = FarmGridAutoencoder(
        feature_channels=len(data.feature_columns),
        base_channels=config.base_channels,
        latent_channels=config.latent_channels,
        depth=config.depth,
        encoder_channel_multiplier=config.encoder_channel_multiplier,
        decoder_channel_multiplier=config.decoder_channel_multiplier,
        projection_hidden_dim=config.projection_hidden_dim,
        projection_dim=config.projection_dim,
        dropout=config.dropout,
    ).to(device)
    if config.resume_from is not None:
        load_pretrained_model_state(model, config.resume_from, map_location=device)
        LOGGER.info("Loaded pretrained autoencoder weights from %s", config.resume_from)
    optimizer = make_optimizer(model, config)
    scheduler = make_scheduler(
        optimizer,
        config,
        total_steps=max(1, len(train_loader) * max(1, config.epochs)),
    )
    use_amp = bool(config.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    LOGGER.info(
        (
            "Training CNN autoencoder: rows=%s patches=%s train_patches=%s val_patches=%s "
            "features=%s grid=%sx%s device=%s epochs=%s batch_size=%s "
            "mask=random%.2f block%.2f warmup_epochs=%s center_crop=%.2f consistency=%s@%.2f "
            "val_macro_tile=%s val_corruption_draws=%s resume_from=%s epoch_checkpoint_dir=%s"
        ),
        len(data.features),
        len(train_dataset),
        len(train_indices),
        len(validation_indices),
        len(data.feature_columns),
        data.n_rows,
        data.n_cols,
        device,
        config.epochs,
        config.batch_size,
        config.mask_ratio,
        config.block_mask_ratio,
        config.mask_warmup_epochs,
        config.center_crop_fraction,
        config.consistency_loss,
        config.latent_consistency_weight,
        config.validation_macro_tile_size,
        config.validation_corruption_draws,
        config.resume_from,
        epoch_checkpoint_dir(config),
    )

    best_validation_loss = math.inf
    best_epoch = -1
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    best_state: dict[str, torch.Tensor] | None = None
    current_epoch = 0

    try:
        for epoch in range(1, max(1, config.epochs) + 1):
            current_epoch = epoch
            epoch_mask_ratio, epoch_block_mask_ratio = scheduled_mask_ratios(config, epoch)
            set_dataset_mask_ratios(train_dataset, mask_ratio=epoch_mask_ratio, block_mask_ratio=epoch_block_mask_ratio)
            train_metrics = run_epoch(
                model,
                train_loader,
                device=device,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                use_amp=use_amp,
                gradient_clip_norm=config.gradient_clip_norm,
                visible_reconstruction_weight=config.visible_reconstruction_weight,
                latent_consistency_weight=config.latent_consistency_weight,
                consistency_loss_name=config.consistency_loss,
                consistency_stop_gradient=config.consistency_stop_gradient,
                vicreg_invariance_weight=config.vicreg_invariance_weight,
                vicreg_variance_weight=config.vicreg_variance_weight,
                vicreg_covariance_weight=config.vicreg_covariance_weight,
            )
            set_dataset_mask_ratios(validation_dataset, mask_ratio=config.mask_ratio, block_mask_ratio=config.block_mask_ratio)
            validation_draw_metrics: list[dict[str, float]] = []
            for draw in range(max(1, config.validation_corruption_draws)):
                set_dataset_corruption_draw(validation_dataset, draw)
                validation_draw_metrics.append(
                    run_epoch(
                        model,
                        validation_loader,
                        device=device,
                        optimizer=None,
                        scheduler=None,
                        scaler=None,
                        use_amp=False,
                        gradient_clip_norm=0.0,
                        visible_reconstruction_weight=config.visible_reconstruction_weight,
                        latent_consistency_weight=config.latent_consistency_weight,
                        consistency_loss_name=config.consistency_loss,
                        consistency_stop_gradient=config.consistency_stop_gradient,
                        vicreg_invariance_weight=config.vicreg_invariance_weight,
                        vicreg_variance_weight=config.vicreg_variance_weight,
                        vicreg_covariance_weight=config.vicreg_covariance_weight,
                    )
                )
            validation_metrics = average_metric_dicts(validation_draw_metrics)
            train_loss = train_metrics["loss"]
            validation_loss = validation_metrics["loss"]
            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    **prefixed_metrics("train", train_metrics),
                    **prefixed_metrics("validation", validation_metrics),
                    "train_mask_ratio": epoch_mask_ratio,
                    "train_block_mask_ratio": epoch_block_mask_ratio,
                    "validation_corruption_draws": float(max(1, config.validation_corruption_draws)),
                }
            )

            if config.log_every > 0 and epoch % config.log_every == 0:
                LOGGER.info(
                    (
                        "Epoch %s/%s train_total=%.6f train_recon=%.6f train_masked=%.6f "
                        "train_visible=%.6f train_consistency=%.6f train_weighted_consistency=%.6f "
                        "val_total=%.6f val_recon=%.6f val_masked=%.6f val_visible=%.6f "
                        "val_consistency=%.6f val_weighted_consistency=%.6f "
                        "vicreg_inv=%.6f vicreg_var=%.6f vicreg_cov=%.6f "
                        "train_mask=%.4f train_block=%.4f val_draws=%s"
                    ),
                    epoch,
                    config.epochs,
                    train_metrics["loss"],
                    train_metrics["reconstruction_loss"],
                    train_metrics["reconstruction_masked_loss"],
                    train_metrics["reconstruction_visible_loss"],
                    train_metrics["consistency_loss"],
                    train_metrics["weighted_consistency_loss"],
                    validation_metrics["loss"],
                    validation_metrics["reconstruction_loss"],
                    validation_metrics["reconstruction_masked_loss"],
                    validation_metrics["reconstruction_visible_loss"],
                    validation_metrics["consistency_loss"],
                    validation_metrics["weighted_consistency_loss"],
                    validation_metrics["vicreg_invariance_loss"],
                    validation_metrics["vicreg_variance_loss"],
                    validation_metrics["vicreg_covariance_loss"],
                    epoch_mask_ratio,
                    epoch_block_mask_ratio,
                    max(1, config.validation_corruption_draws),
                )

            current_state: dict[str, torch.Tensor] | None = None
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                current_state = snapshot_model_state(model)
                best_state = current_state
                save_checkpoint(
                    config.output_path,
                    model_state=best_state,
                    config=config,
                    data=data,
                    history=history,
                    best_epoch=best_epoch,
                    best_validation_loss=best_validation_loss,
                )
            else:
                epochs_without_improvement += 1

            if config.save_epoch_checkpoints:
                if current_state is None:
                    current_state = snapshot_model_state(model)
                save_checkpoint(
                    epoch_checkpoint_path(config, epoch),
                    model_state=current_state,
                    config=config,
                    data=data,
                    history=history,
                    best_epoch=best_epoch,
                    best_validation_loss=best_validation_loss,
                )
            save_training_artifacts(
                config,
                history=history,
                best_epoch=best_epoch,
                best_validation_loss=best_validation_loss,
            )

            if epochs_without_improvement >= config.early_stopping_patience:
                LOGGER.info("Early stopping after epoch %s; best epoch was %s", epoch, best_epoch)
                break
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted during epoch %s; saving latest model state and training artifacts", current_epoch)
        interrupted_state = snapshot_model_state(model)
        save_checkpoint(
            interrupted_checkpoint_path(config, current_epoch),
            model_state=interrupted_state,
            config=config,
            data=data,
            history=history,
            best_epoch=best_epoch,
            best_validation_loss=best_validation_loss,
        )
        save_training_artifacts(
            config,
            history=history,
            best_epoch=best_epoch,
            best_validation_loss=best_validation_loss,
            interrupted=True,
        )
        raise

    if best_state is None:
        best_state = snapshot_model_state(model)
        save_checkpoint(
            config.output_path,
            model_state=best_state,
            config=config,
            data=data,
            history=history,
            best_epoch=best_epoch,
            best_validation_loss=best_validation_loss,
        )

    return {
        "output_path": str(config.output_path),
        "epoch_checkpoint_dir": str(epoch_checkpoint_dir(config)),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "feature_count": len(data.feature_columns),
        "patch_count": len(train_dataset),
    }


def run_epoch(
    model: FarmGridAutoencoder,
    loader: DataLoader,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
    gradient_clip_norm: float,
    visible_reconstruction_weight: float,
    latent_consistency_weight: float,
    consistency_loss_name: str,
    consistency_stop_gradient: bool,
    vicreg_invariance_weight: float,
    vicreg_variance_weight: float,
    vicreg_covariance_weight: float,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)
    totals: dict[str, float] = {
        "loss": 0.0,
        "reconstruction_loss": 0.0,
        "reconstruction_masked_loss": 0.0,
        "reconstruction_visible_loss": 0.0,
        "reconstruction_weighted_visible_loss": 0.0,
        "consistency_loss": 0.0,
        "weighted_consistency_loss": 0.0,
        "consistency_cosine_loss": 0.0,
        "vicreg_invariance_loss": 0.0,
        "vicreg_variance_loss": 0.0,
        "vicreg_covariance_loss": 0.0,
    }
    total_batches = 0
    for (
        model_input_a,
        model_input_b,
        target,
        reconstruction_mask_a,
        reconstruction_mask_b,
        observed_feature_mask,
        center_loss_mask,
    ) in loader:
        model_input_a = model_input_a.to(device, non_blocking=True)
        model_input_b = model_input_b.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        reconstruction_mask_a = reconstruction_mask_a.to(device, non_blocking=True)
        reconstruction_mask_b = reconstruction_mask_b.to(device, non_blocking=True)
        observed_feature_mask = observed_feature_mask.to(device, non_blocking=True)
        center_loss_mask = center_loss_mask.to(device, non_blocking=True)

        if is_training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_training):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                reconstructed_a, latent_a = model.forward_with_latent(model_input_a)
                reconstructed_b, latent_b = model.forward_with_latent(model_input_b)
                if reconstructed_a.shape[-2:] != target.shape[-2:]:
                    reconstructed_a = F.interpolate(
                        reconstructed_a,
                        size=target.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                if reconstructed_b.shape[-2:] != target.shape[-2:]:
                    reconstructed_b = F.interpolate(
                        reconstructed_b,
                        size=target.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                reconstruction_components_a = reconstruction_loss_components(
                    reconstructed_a,
                    target,
                    reconstruction_mask_a,
                    observed_feature_mask,
                    center_loss_mask,
                    visible_weight=visible_reconstruction_weight,
                )
                reconstruction_components_b = reconstruction_loss_components(
                    reconstructed_b,
                    target,
                    reconstruction_mask_b,
                    observed_feature_mask,
                    center_loss_mask,
                    visible_weight=visible_reconstruction_weight,
                )
                reconstruction_loss_value = 0.5 * (
                    reconstruction_components_a["total"] + reconstruction_components_b["total"]
                )
                reconstruction_masked_loss = 0.5 * (
                    reconstruction_components_a["masked"] + reconstruction_components_b["masked"]
                )
                reconstruction_visible_loss = 0.5 * (
                    reconstruction_components_a["visible"] + reconstruction_components_b["visible"]
                )
                reconstruction_weighted_visible_loss = 0.5 * (
                    reconstruction_components_a["weighted_visible"]
                    + reconstruction_components_b["weighted_visible"]
                )
                consistency_components = latent_consistency_components(
                    model.project_latent(latent_a),
                    model.project_latent(latent_b),
                    method=consistency_loss_name,
                    stop_gradient=consistency_stop_gradient,
                    invariance_weight=vicreg_invariance_weight,
                    variance_weight=vicreg_variance_weight,
                    covariance_weight=vicreg_covariance_weight,
                )
                consistency_loss_value = consistency_components["total"]
                weighted_consistency_loss = float(latent_consistency_weight) * consistency_loss_value
                loss = reconstruction_loss_value + weighted_consistency_loss
        if is_training:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                if gradient_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if gradient_clip_norm > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
            if scheduler is not None:
                scheduler.step()

        batch_metrics = {
            "loss": loss,
            "reconstruction_loss": reconstruction_loss_value,
            "reconstruction_masked_loss": reconstruction_masked_loss,
            "reconstruction_visible_loss": reconstruction_visible_loss,
            "reconstruction_weighted_visible_loss": reconstruction_weighted_visible_loss,
            "consistency_loss": consistency_loss_value,
            "weighted_consistency_loss": weighted_consistency_loss,
            "consistency_cosine_loss": consistency_components["cosine"],
            "vicreg_invariance_loss": consistency_components["vicreg_invariance"],
            "vicreg_variance_loss": consistency_components["vicreg_variance"],
            "vicreg_covariance_loss": consistency_components["vicreg_covariance"],
        }
        for key, value in batch_metrics.items():
            totals[key] += float(value.detach().cpu())
        total_batches += 1
    return {key: value / max(1, total_batches) for key, value in totals.items()}


def snapshot_model_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def epoch_checkpoint_dir(config: AutoencoderConfig) -> Path:
    if config.epoch_checkpoint_dir is not None:
        return Path(config.epoch_checkpoint_dir)
    return Path(config.output_path).with_suffix("")


def epoch_checkpoint_path(config: AutoencoderConfig, epoch: int) -> Path:
    return epoch_checkpoint_dir(config) / f"{Path(config.output_path).stem}_epoch_{int(epoch)}.pt"


def interrupted_checkpoint_path(config: AutoencoderConfig, epoch: int) -> Path:
    suffix = f"_interrupted_epoch_{int(epoch)}" if epoch > 0 else "_interrupted"
    return epoch_checkpoint_dir(config) / f"{Path(config.output_path).stem}{suffix}.pt"


def atomic_torch_save(payload: dict[str, Any], output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(output_path)


def write_text_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(text, encoding="utf-8")
    temporary_path.replace(path)


def save_training_artifacts(
    config: AutoencoderConfig,
    *,
    history: list[dict[str, float]],
    best_epoch: int,
    best_validation_loss: float,
    interrupted: bool = False,
) -> None:
    run_dir = epoch_checkpoint_dir(config)
    summary = {
        "config": serialize_config(config),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "interrupted": interrupted,
        "history": history,
    }
    write_text_atomic(run_dir / "training_history.json", json.dumps(summary, indent=2, sort_keys=True))
    write_text_atomic(run_dir / "config.json", json.dumps(serialize_config(config), indent=2, sort_keys=True))
    write_history_csv(run_dir / "training_history.csv", history)


def write_history_csv(path: Path, history: list[dict[str, float]]) -> None:
    if not history:
        write_text_atomic(path, "")
        return
    keys = ["epoch"]
    keys.extend(sorted(key for row in history for key in row if key != "epoch"))
    keys = list(dict.fromkeys(keys))
    rows: list[dict[str, Any]] = []
    for row in history:
        rows.append({key: row.get(key, "") for key in keys})

    temporary_path = Path(path).with_name(f".{Path(path).name}.tmp")
    temporary_path.parent.mkdir(parents=True, exist_ok=True)
    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def save_checkpoint(
    output_path: Path,
    *,
    model_state: dict[str, torch.Tensor],
    config: AutoencoderConfig,
    data: PreparedRasterData,
    history: list[dict[str, float]],
    best_epoch: int,
    best_validation_loss: float,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "farmguessr_torch_cnn_autoencoder_v5",
        "model_state_dict": model_state,
        "model_kwargs": {
            "feature_channels": len(data.feature_columns),
            "base_channels": config.base_channels,
            "latent_channels": config.latent_channels,
            "depth": config.depth,
            "encoder_channel_multiplier": config.encoder_channel_multiplier,
            "decoder_channel_multiplier": config.decoder_channel_multiplier,
            "projection_hidden_dim": config.projection_hidden_dim,
            "projection_dim": config.projection_dim,
            "dropout": config.dropout,
        },
        "feature_columns": list(data.feature_columns),
        "feature_mean": data.feature_mean,
        "feature_scale": data.feature_scale,
        "grid": {
            "grid_resolution_m": config.grid_resolution_m,
            "x_min": data.x_min,
            "y_min": data.y_min,
            "n_rows": data.n_rows,
            "n_cols": data.n_cols,
        },
        "config": serialize_config(config),
        "architecture_notes": {
            "backbone": "residual_mask_propagating_gated_cnn_autoencoder_with_bottleneck_self_attention",
            "input_layout": "corrupted_features + known_feature_masks + observed_cell_mask",
            "mask_handling": "single-channel validity mask propagated through encoder stages",
            "mask_curriculum": "training mask_ratio and block_mask_ratio linearly ramp to targets",
            "validation_corruption": "deterministic corruption averaged over configured draws",
            "feature_set": "grid_level_prepared_200m",
            "channel_grouping": "feature-family masks only; no radius or annulus scale groups",
            "latent_objective": config.consistency_loss,
            "validation_split": "patch-origin macro-tile spatial holdout",
        },
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "forbidden_feature_columns": sorted(FORBIDDEN_FEATURE_COLUMNS),
    }
    atomic_torch_save(payload, output_path)


def load_autoencoder_checkpoint(path: str | Path, *, map_location: str | torch.device = "cpu") -> FarmGridAutoencoder:
    """Load only the autoencoder module from a saved checkpoint."""

    checkpoint = load_trusted_checkpoint(path, map_location=map_location)
    model = FarmGridAutoencoder(**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def load_trusted_checkpoint(path: str | Path, *, map_location: str | torch.device) -> dict[str, Any]:
    # Checkpoints saved by this script include NumPy metadata arrays, which are
    # blocked by PyTorch 2.6's weights_only=True default. Only use trusted files.
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_pretrained_model_state(
    model: FarmGridAutoencoder,
    path: str | Path,
    *,
    map_location: str | torch.device,
) -> None:
    checkpoint = load_trusted_checkpoint(path, map_location=map_location)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint does not contain model_state_dict: {path}")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)


def validate_config(config: AutoencoderConfig) -> None:
    if not config.training_table.exists():
        raise FileNotFoundError(f"Training table not found: {config.training_table}")
    if not config.slovakia_table.exists():
        raise FileNotFoundError(f"Slovakia table not found: {config.slovakia_table}")
    if config.resume_from is not None and not config.resume_from.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {config.resume_from}")
    if config.patch_size <= 0 or config.patch_stride <= 0:
        raise ValueError("patch_size and patch_stride must be positive")
    if config.patch_stride > config.patch_size:
        raise ValueError("patch_stride must be <= patch_size")
    if config.patch_size < 2**config.depth:
        raise ValueError("patch_size must be at least 2 ** depth")
    if not 0.0 < config.mask_ratio < 1.0:
        raise ValueError("mask_ratio must be between 0 and 1")
    if not 0.0 <= config.block_mask_ratio < 1.0:
        raise ValueError("block_mask_ratio must be in [0, 1)")
    if config.mask_warmup_epochs < 0:
        raise ValueError("mask_warmup_epochs must be non-negative")
    if not 3 <= config.validation_corruption_draws <= 5:
        raise ValueError("validation_corruption_draws must be between 3 and 5")
    if config.block_size_min <= 0 or config.block_size_max < config.block_size_min:
        raise ValueError("block_size_min/max must define a positive inclusive range")
    if not 0.0 <= config.family_mask_probability <= 1.0:
        raise ValueError("family_mask_probability must be in [0, 1]")
    if not 0.0 < config.center_crop_fraction <= 1.0:
        raise ValueError("center_crop_fraction must be in (0, 1]")
    if config.latent_consistency_weight < 0.0:
        raise ValueError("latent_consistency_weight must be non-negative")
    if config.consistency_loss.lower() not in {"vicreg", "cosine"}:
        raise ValueError("consistency_loss must be 'vicreg' or 'cosine'")
    if min(config.vicreg_invariance_weight, config.vicreg_variance_weight, config.vicreg_covariance_weight) < 0.0:
        raise ValueError("VICReg weights must be non-negative")
    if config.projection_hidden_dim <= 0 or config.projection_dim <= 0:
        raise ValueError("projection_hidden_dim and projection_dim must be positive")
    if config.validation_macro_tile_size <= 0:
        raise ValueError("validation_macro_tile_size must be positive")
    if not 0.0 <= config.validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")


def serialize_config(config: AutoencoderConfig) -> dict[str, Any]:
    values = asdict(config)
    return {key: str(value) if isinstance(value, Path) else value for key, value in values.items()}


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        values = json.load(handle)
    return values


def config_from_args(args: argparse.Namespace) -> AutoencoderConfig:
    values = load_config(args.config)
    values.pop("scale_mask_probability", None)
    overrides = {
        "training_table": args.training_table,
        "slovakia_table": args.slovakia_table,
        "output_path": args.output_path,
        "grid_resolution_m": args.grid_resolution_m,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "patch_size": args.patch_size,
        "patch_stride": args.patch_stride,
        "encoder_channel_multiplier": args.encoder_channel_multiplier,
        "decoder_channel_multiplier": args.decoder_channel_multiplier,
        "mask_ratio": args.mask_ratio,
        "block_mask_ratio": args.block_mask_ratio,
        "mask_warmup_epochs": args.mask_warmup_epochs,
        "validation_corruption_draws": args.validation_corruption_draws,
        "block_size_min": args.block_size_min,
        "block_size_max": args.block_size_max,
        "family_mask_probability": args.family_mask_probability,
        "center_crop_fraction": args.center_crop_fraction,
        "latent_consistency_weight": args.latent_consistency_weight,
        "consistency_loss": args.consistency_loss,
        "vicreg_invariance_weight": args.vicreg_invariance_weight,
        "vicreg_variance_weight": args.vicreg_variance_weight,
        "vicreg_covariance_weight": args.vicreg_covariance_weight,
        "projection_hidden_dim": args.projection_hidden_dim,
        "projection_dim": args.projection_dim,
        "consistency_stop_gradient": args.consistency_stop_gradient,
        "validation_macro_tile_size": args.validation_macro_tile_size,
        "learning_rate": args.learning_rate,
        "num_workers": args.num_workers,
        "resume_from": args.resume_from,
        "save_epoch_checkpoints": args.save_epoch_checkpoints,
        "epoch_checkpoint_dir": args.epoch_checkpoint_dir,
    }
    for key, value in overrides.items():
        if value is not None:
            values[key] = value
    for key in ("training_table", "slovakia_table", "output_path", "resume_from", "epoch_checkpoint_dir"):
        if key in values and values[key] is not None:
            values[key] = Path(values[key])
    return AutoencoderConfig(**values)


def set_random_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed + worker_id)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config file.")
    parser.add_argument("--training-table", type=Path, default=None, help="Prepared training parquet.")
    parser.add_argument("--slovakia-table", type=Path, default=None, help="Prepared Slovakia parquet.")
    parser.add_argument("--output-path", type=Path, default=None, help="Checkpoint output path.")
    parser.add_argument("--grid-resolution-m", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--patch-stride", type=int, default=None)
    parser.add_argument("--encoder-channel-multiplier", type=float, default=None)
    parser.add_argument("--decoder-channel-multiplier", type=float, default=None)
    parser.add_argument("--mask-ratio", type=float, default=None, help="Random per-feature mask ratio.")
    parser.add_argument("--block-mask-ratio", type=float, default=None, help="Target observed-cell ratio hidden by block masks.")
    parser.add_argument("--mask-warmup-epochs", type=int, default=None, help="Epochs used to ramp training mask ratios.")
    parser.add_argument("--validation-corruption-draws", type=int, default=None, help="Deterministic validation corruption draws to average, from 3 to 5.")
    parser.add_argument("--block-size-min", type=int, default=None)
    parser.add_argument("--block-size-max", type=int, default=None)
    parser.add_argument("--family-mask-probability", type=float, default=None)
    parser.add_argument("--center-crop-fraction", type=float, default=None)
    parser.add_argument("--latent-consistency-weight", type=float, default=None)
    parser.add_argument("--consistency-loss", choices=("vicreg", "cosine"), default=None)
    parser.add_argument("--vicreg-invariance-weight", type=float, default=None)
    parser.add_argument("--vicreg-variance-weight", type=float, default=None)
    parser.add_argument("--vicreg-covariance-weight", type=float, default=None)
    parser.add_argument("--projection-hidden-dim", type=int, default=None)
    parser.add_argument("--projection-dim", type=int, default=None)
    parser.add_argument("--consistency-stop-gradient", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--validation-macro-tile-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--resume-from", type=Path, default=None, help="Checkpoint to initialize model weights from.")
    parser.add_argument("--save-epoch-checkpoints", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--epoch-checkpoint-dir", type=Path, default=None, help="Directory for per-epoch checkpoints and training history.")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    result = train_autoencoder(config_from_args(args))
    LOGGER.info("Finished CNN autoencoder training: %s", result)


if __name__ == "__main__":
    main()
