"""Evaluate a saved v5 mass-field model on explicit NUTS3 candidate regions.

This script is evaluation-only. It loads a trained v5 checkpoint, runs stitched
inference over one or more user-supplied NUTS3 region groups, and writes
per-channel, aggregate, occupancy, calibration, and smoothed-map diagnostics.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from shapely.ops import unary_union

from farmguessr_ml.benchmark import average_precision
from farmguessr_ml.model_interface import SpatialTopology
from farmguessr_models import cnn_autoencode_backbone_spatial_v3b as v3b
from farmguessr_models import cnn_autoencode_backbone_spatial_v5 as v5
from farmguessr_representation.torch_cnn_autoencoder_v5 import load_trusted_checkpoint, select_torch_device


matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOGGER = logging.getLogger("farmguessr_models.evaluate_cnn_autoencode_backbone_spatial_v5_regions")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAINING_TABLE = PROJECT_ROOT / "outputs" / "ml_prepared" / "training_ml_prepared_grid_level_200m_mass.parquet"
DEFAULT_CHECKPOINT= PROJECT_ROOT / "outputs" / "cnn_autoencode_backbone_spatial_v5" / "initial_run" / "fold_0" / "best_by_validation_score.pt"
# DEFAULT_CHECKPOINT = PROJECT_ROOT / "outputs" / "cnn_autoencode_backbone_spatial_v5" / "initial_run" / "fold_0" / "latest_checkpoint.pt"

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cnn_autoencode_backbone_spatial_v5_region_eval" / 'HU-NORTH' / 'ctg'
DEFAULT_BOUNDARIES = PROJECT_ROOT / "cache" / "raw" / "admin" / "NUTS_RG_01M_2021_3035_LEVL_3.geojson"
DEFAULT_SMOOTHING_SIGMA_KM = (2.0, 5.0, 10.0, 20.0)
DEFAULT_TOP_FRACTIONS = (0.01, 0.05, 0.10)
DEFAULT_IMPORTANT_GROUPS = ("all_animals", "all_pigs", "all_ruminants", "large_commercial")
EPS = 1e-8


@dataclass(frozen=True)
class EvalConfig:
    checkpoint: Path
    training_table: Path = DEFAULT_TRAINING_TABLE
    output_dir: Path = DEFAULT_OUTPUT_DIR
    nuts3_boundaries: Path = DEFAULT_BOUNDARIES
    selector_candidates_csv: Path | None = None
    candidate_nuts3: tuple[str, ...] = ()
    inference_batch_size: int | None = None
    presence_threshold: float = 0.05
    smoothing_sigma_km: tuple[float, ...] = DEFAULT_SMOOTHING_SIGMA_KM
    top_fractions: tuple[float, ...] = DEFAULT_TOP_FRACTIONS
    important_groups: tuple[str, ...] = DEFAULT_IMPORTANT_GROUPS
    reliability_bins: int = 12
    map_scatter_sample_size: int = 200_000
    device: str | None = None


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_candidate_groups(values: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Parse NUTS3 IDs into one single candidate region block.

    All provided ``--candidate-nuts3`` values are merged into one group so
    evaluation is always performed for one contiguous region candidate.
    """

    ids: set[str] = set()
    for value in values:
        for token in re.split(r"[,\\s]+", str(value).strip()):
            token = token.strip().upper()
            if token:
                ids.add(token)
    group = tuple(sorted(ids))
    if not group:
        raise ValueError("At least one NUTS3 ID is required via --candidate-nuts3.")
    return [group]


def sanitize_name(value: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(value).strip().lower()).strip("_") or "value"


def load_checkpoint_config(checkpoint: dict[str, Any]) -> v5.LocationMassFieldConfig:
    """Reconstruct the v5 config from checkpoint metadata where possible."""

    defaults = v5.LocationMassFieldConfig()
    payload = checkpoint.get("config") or {}
    valid = {field.name for field in fields(v5.LocationMassFieldConfig)}
    values = {name: payload[name] for name in payload if name in valid}
    tuple_fields = {
        "top_n",
        "decoder_stage_channels",
        "branch_decoder_channels",
        "channel_loss_weights",
        "channel_metric_weights",
        "selected_fold_ids",
    }
    for key in tuple_fields:
        if key in values and values[key] is not None and not isinstance(values[key], tuple):
            values[key] = tuple(values[key])
    if "training_table" in values:
        values["training_table"] = Path(values["training_table"])
    if "output_dir" in values:
        values["output_dir"] = Path(values["output_dir"])
    if "fold_assignment_path" in values and values["fold_assignment_path"] is not None:
        values["fold_assignment_path"] = Path(values["fold_assignment_path"])
    if "pretrained_checkpoint" in values and values["pretrained_checkpoint"] is not None:
        values["pretrained_checkpoint"] = Path(values["pretrained_checkpoint"])
    if "resume_from" in values and values["resume_from"] is not None:
        values["resume_from"] = Path(values["resume_from"])
    merged = asdict(defaults)
    merged.update(values)
    return v5.LocationMassFieldConfig(**merged)


def load_nuts3_boundaries(path: Path) -> gpd.GeoDataFrame:
    """Load cached NUTS3 boundaries with names."""

    if not path.exists():
        raise FileNotFoundError(f"NUTS3 boundaries not found: {path}")
    gdf = gpd.read_file(path)
    required = {"NUTS_ID", "NAME_LATN", "geometry"}
    missing = required - set(gdf.columns)
    if missing:
        raise ValueError(f"NUTS3 boundaries are missing required columns: {sorted(missing)}")
    return gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()


def build_nuts3_adjacency(boundaries: gpd.GeoDataFrame) -> dict[str, set[str]]:
    """Build NUTS3 adjacency graph based on shared polygon boundaries."""

    boundaries = boundaries.reset_index(drop=True)
    adjacency = {nuts3_id: set() for nuts3_id in boundaries["NUTS_ID"].astype(str)}
    spatial_index = boundaries.sindex
    for left_idx, left in boundaries.iterrows():
        candidates = spatial_index.query(left.geometry, predicate="intersects")
        for right_idx in candidates:
            if int(right_idx) <= int(left_idx):
                continue
            right = boundaries.iloc[int(right_idx)]
            shared = left.geometry.boundary.intersection(right.geometry.boundary)
            if shared.is_empty or shared.length <= 0:
                continue
            left_id = str(left["NUTS_ID"])
            right_id = str(right["NUTS_ID"])
            adjacency[left_id].add(right_id)
            adjacency[right_id].add(left_id)
    return adjacency


def is_connected_group(group: tuple[str, ...], adjacency: dict[str, set[str]]) -> bool:
    """Return True if all NUTS3 nodes in the candidate belong to one connected component."""

    if not group:
        return False
    target = set(group)
    seen = {group[0]}
    frontier = [group[0]]
    while frontier:
        current = frontier.pop()
        for neighbor in adjacency.get(current, ()):
            if neighbor in target and neighbor not in seen:
                seen.add(neighbor)
                frontier.append(neighbor)
    return seen == target


def validate_candidate_groups(candidate_groups: list[tuple[str, ...]], boundaries: gpd.GeoDataFrame) -> None:
    """Ensure each candidate is a single connected NUTS3 region block."""

    known = set(boundaries["NUTS_ID"].astype(str))
    adjacency = build_nuts3_adjacency(boundaries)
    for group in candidate_groups:
        missing = [nuts3 for nuts3 in group if nuts3 not in known]
        if missing:
            raise ValueError(f"Unknown NUTS3 IDs in candidate group {group}: {missing}")
        if not is_connected_group(group, adjacency):
            raise ValueError(
                "Candidate NUTS3 group is not contiguous in the NUTS3 adjacency graph: "
                f"{','.join(group)}"
            )


def build_candidate_lookup(path: Path | None) -> dict[tuple[str, ...], dict[str, Any]]:
    """Load optional Slovakia-like candidate metadata keyed by sorted NUTS3 IDs."""

    if path is None:
        return {}
    df = pd.read_csv(path)
    if "nuts3_ids" not in df.columns:
        raise ValueError(f"Selector candidate CSV missing nuts3_ids: {path}")
    lookup: dict[tuple[str, ...], dict[str, Any]] = {}
    for _, row in df.iterrows():
        key = tuple(sorted(part.strip() for part in str(row["nuts3_ids"]).split(",") if part.strip()))
        lookup[key] = row.to_dict()
    return lookup


def build_topology_for_subset(df: pd.DataFrame, *, grid_resolution_m: float) -> SpatialTopology:
    """Create an evaluation-only topology over the selected cells."""

    if df.empty:
        raise ValueError("Cannot build topology for an empty subset.")
    x_min = float(df["x_3035"].min())
    y_min = float(df["y_3035"].min())
    grid_col = np.rint((df["x_3035"].to_numpy(dtype=float) - x_min) / float(grid_resolution_m)).astype(np.int32)
    grid_row = np.rint((df["y_3035"].to_numpy(dtype=float) - y_min) / float(grid_resolution_m)).astype(np.int32)
    positions = pd.DataFrame(
        {
            "grid_row": grid_row,
            "grid_col": grid_col,
            "split": np.full(len(df), "validation", dtype=object),
        },
        index=df.index,
    )
    return SpatialTopology(
        grid_resolution_m=float(grid_resolution_m),
        n_rows=int(grid_row.max()) + 1,
        n_cols=int(grid_col.max()) + 1,
        positions=positions,
    )


def load_model(
    checkpoint: dict[str, Any],
    *,
    feature_count: int,
    channel_count: int,
    config: v5.LocationMassFieldConfig,
    device: torch.device,
) -> v5.AutoencoderBackboneMassFieldModelV5:
    """Instantiate the v5 model from checkpoint weights."""

    kwargs = v5.model_kwargs_from_config(config, feature_channels=feature_count, n_output_channels=channel_count, checkpoint=checkpoint)
    model = v5.AutoencoderBackboneMassFieldModelV5(**kwargs).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def calibration_factors(true_mass: np.ndarray, pred_mass: np.ndarray) -> tuple[np.ndarray, float]:
    """Return per-channel and global oracle calibration factors."""

    true_total = true_mass.reshape(true_mass.shape[0], -1).sum(axis=1)
    pred_total = pred_mass.reshape(pred_mass.shape[0], -1).sum(axis=1)
    per_channel = true_total / np.maximum(pred_total, EPS)
    global_factor = float(true_total.sum() / max(float(pred_total.sum()), EPS))
    return per_channel.astype(np.float32, copy=False), global_factor


def apply_prediction_variant(pred_mass: np.ndarray, *, per_channel_factor: np.ndarray, global_factor: float, variant: str) -> np.ndarray:
    """Return raw or calibrated mass predictions."""

    if variant == "raw":
        return pred_mass.copy()
    if variant == "per_channel_total_calibrated":
        return pred_mass * per_channel_factor[:, None, None]
    if variant == "global_total_calibrated":
        return pred_mass * float(global_factor)
    raise ValueError(f"Unknown prediction variant: {variant}")


def stable_correlation(left: np.ndarray, right: np.ndarray, *, method: str) -> float:
    """Return Pearson/Spearman correlation with constant-array handling."""

    if len(left) == 0 or len(right) == 0:
        return math.nan
    series_left = pd.Series(left)
    series_right = pd.Series(right)
    if series_left.nunique(dropna=True) <= 1 or series_right.nunique(dropna=True) <= 1:
        return math.nan
    value = series_left.corr(series_right, method=method)
    return float(value) if pd.notna(value) else math.nan


def top_fraction_mask(values: np.ndarray, frac: float) -> np.ndarray:
    """Return a boolean mask for the top fraction of cells."""

    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(flat) == 0:
        return np.zeros_like(flat, dtype=bool)
    n = max(1, int(math.ceil(len(flat) * float(frac))))
    idx = np.argpartition(-flat, min(n - 1, len(flat) - 1))[:n]
    mask = np.zeros(len(flat), dtype=bool)
    mask[idx] = True
    return mask


def mass_topk_metrics(true_values: np.ndarray, pred_values: np.ndarray, frac: float) -> tuple[float, float, float]:
    """Return top-k mass recall, capture, and overlap."""

    valid = np.isfinite(true_values) & np.isfinite(pred_values)
    if not bool(valid.any()):
        return math.nan, math.nan, math.nan
    truth = np.asarray(true_values[valid], dtype=np.float64)
    pred = np.asarray(pred_values[valid], dtype=np.float64)
    true_total = float(truth.sum())
    if true_total <= 0:
        return math.nan, math.nan, math.nan
    true_mask = top_fraction_mask(truth, frac)
    pred_mask = top_fraction_mask(pred, frac)
    intersection = true_mask & pred_mask
    true_top_mass = float(truth[true_mask].sum())
    top_recall = float(truth[intersection].sum() / max(true_top_mass, EPS))
    mass_capture = float(truth[pred_mask].sum() / max(true_total, EPS))
    overlap = float(intersection.sum() / max(true_mask.sum(), 1))
    return top_recall, mass_capture, overlap


def smooth_mass_map(values: np.ndarray, valid_mask: np.ndarray, *, sigma_cells: float) -> np.ndarray:
    """Smooth mass while respecting missing geography."""

    values = np.asarray(values, dtype=np.float32)
    if sigma_cells <= 0:
        result = values.copy()
        result[~valid_mask] = 0.0
        return result
    mask = valid_mask.astype(np.float32, copy=False)
    num = ndimage.gaussian_filter(values * mask, sigma=float(sigma_cells), mode="nearest")
    den = ndimage.gaussian_filter(mask, sigma=float(sigma_cells), mode="nearest")
    smoothed = np.divide(num, np.maximum(den, 1e-6), out=np.zeros_like(num), where=den > 1e-6)
    smoothed[~valid_mask] = 0.0
    return smoothed.astype(np.float32, copy=False)


def build_group_definitions(channel_names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Define derived aggregate groups from channel-name substrings."""

    idx = {name: i for i, name in enumerate(channel_names)}
    n = len(channel_names)

    def mask_for(predicate: Any) -> np.ndarray:
        mask = np.zeros(n, dtype=bool)
        for name, i in idx.items():
            if predicate(name):
                mask[i] = True
        return mask

    groups = {
        "all_animals": np.ones(n, dtype=bool),
        "all_cattle": mask_for(lambda name: "beef" in name or "dairy" in name),
        "all_pigs": mask_for(lambda name: "pig" in name),
        "all_ruminants": mask_for(lambda name: "beef" in name or "dairy" in name or "ruminant" in name),
        "large_commercial": mask_for(lambda name: name.startswith("large_")),
        "small_commercial": mask_for(lambda name: name.startswith("small_") or "commercial_small_ruminants" in name),
    }
    return {name: mask for name, mask in groups.items() if bool(mask.any())}


def aggregate_mass(mass_grid: np.ndarray, group_defs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Aggregate channel tensors into derived groups."""

    return {
        name: mass_grid[mask].sum(axis=0).astype(np.float32, copy=False)
        for name, mask in group_defs.items()
    }


def compute_channel_metrics(
    *,
    candidate_id: str,
    variant: str,
    channel_name: str,
    true_map: np.ndarray,
    pred_map: np.ndarray,
    occupancy_prob: np.ndarray,
    presence_threshold: float,
    top_fractions: tuple[float, ...],
) -> dict[str, Any]:
    """Compute requested per-channel mass metrics."""

    true_values = true_map.reshape(-1).astype(np.float64)
    pred_values = pred_map.reshape(-1).astype(np.float64)
    occ_values = occupancy_prob.reshape(-1).astype(np.float64)
    true_log = np.log1p(true_values)
    pred_log = np.log1p(pred_values)
    positive_true = true_values > 0
    true_total = float(true_values.sum())
    pred_total = float(pred_values.sum())
    out: dict[str, Any] = {
        "candidate_id": candidate_id,
        "variant": variant,
        "channel": channel_name,
        "true_total": true_total,
        "pred_total": pred_total,
        "calibration_ratio": float(pred_total / max(true_total, EPS)) if true_total > 0 else (1.0 if pred_total <= 0 else math.nan),
        "global_log_total_error": float(abs(math.log1p(pred_total) - math.log1p(true_total))),
        "positive_cells_true": int(positive_true.sum()),
        "positive_cells_pred_above_threshold": int(np.count_nonzero(occ_values >= float(presence_threshold))),
        "mass_mae_on_positive_cells_log1p": float(np.mean(np.abs(pred_log[positive_true] - true_log[positive_true]))) if positive_true.any() else math.nan,
        "mass_mae_all_cells_log1p": float(np.mean(np.abs(pred_log - true_log))),
        "mass_rmse_all_cells_log1p": float(np.sqrt(np.mean((pred_log - true_log) ** 2))),
        "spearman_corr_log_mass": stable_correlation(pred_log, true_log, method="spearman"),
        "pearson_corr_log_mass": stable_correlation(pred_log, true_log, method="pearson"),
    }
    for frac in top_fractions:
        pct = int(round(frac * 100))
        recall, capture, overlap = mass_topk_metrics(true_values, pred_values, frac)
        out[f"top_{pct}pct_mass_recall"] = recall
        out[f"mass_capture_at_top_{pct}pct_pred"] = capture
        out[f"top_{pct}pct_overlap"] = overlap
    return out


def compute_occupancy_metrics(
    *,
    candidate_id: str,
    channel_name: str,
    true_map: np.ndarray,
    occupancy_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute occupancy-focused diagnostics."""

    y_true = (true_map.reshape(-1) > 0).astype(np.int32)
    score = occupancy_prob.reshape(-1).astype(np.float64)
    ap = float(average_precision(y_true, score)) if y_true.any() else math.nan
    best_threshold, best_precision, best_recall, best_f1 = v5.best_f1(y_true, score)
    out = {
        "candidate_id": candidate_id,
        "channel": channel_name,
        "occupancy_ap": ap,
        "best_f1": best_f1,
        "best_threshold": best_threshold,
        "precision_at_best_f1": best_precision,
        "recall_at_best_f1": best_recall,
    }
    for threshold in (0.05, 0.10, 0.20):
        precision, recall, f1 = v5.precision_recall_f1(y_true, score, threshold=threshold)
        out[f"precision_at_{threshold:.2f}"] = precision
        out[f"recall_at_{threshold:.2f}"] = recall
        out[f"f1_at_{threshold:.2f}"] = f1
    return out


def compute_smoothed_metrics(
    *,
    candidate_id: str,
    variant: str,
    group_name: str,
    true_map: np.ndarray,
    pred_map: np.ndarray,
    valid_mask: np.ndarray,
    sigma_km: float,
    grid_resolution_m: float,
    top_fractions: tuple[float, ...],
) -> dict[str, Any]:
    """Compute downstream-smoothed map diagnostics."""

    sigma_cells = float(sigma_km * 1000.0 / grid_resolution_m)
    true_smoothed = smooth_mass_map(true_map, valid_mask, sigma_cells=sigma_cells)
    pred_smoothed = smooth_mass_map(pred_map, valid_mask, sigma_cells=sigma_cells)
    truth = true_smoothed[valid_mask].reshape(-1).astype(np.float64)
    pred = pred_smoothed[valid_mask].reshape(-1).astype(np.float64)
    truth_log = np.log1p(truth)
    pred_log = np.log1p(pred)
    out = {
        "candidate_id": candidate_id,
        "variant": variant,
        "group": group_name,
        "sigma_km": sigma_km,
        "smoothed_log_mae": float(np.mean(np.abs(pred_log - truth_log))),
        "smoothed_spearman": stable_correlation(pred_log, truth_log, method="spearman"),
        "smoothed_pearson": stable_correlation(pred_log, truth_log, method="pearson"),
    }
    for frac in top_fractions:
        pct = int(round(frac * 100))
        _, _, overlap = mass_topk_metrics(truth, pred, frac)
        out[f"top_{pct}pct_smoothed_overlap"] = overlap
    return out


def compute_reliability_curve(y_true: np.ndarray, score: np.ndarray, bins: int) -> pd.DataFrame:
    """Bin occupancy probabilities into reliability-curve coordinates."""

    edges = np.linspace(0.0, 1.0, bins + 1)
    bucket = np.clip(np.digitize(score, edges[1:-1], right=False), 0, bins - 1)
    rows = []
    for idx in range(bins):
        mask = bucket == idx
        if not bool(mask.any()):
            rows.append(
                {
                    "bin_index": idx,
                    "bin_left": edges[idx],
                    "bin_right": edges[idx + 1],
                    "count": 0,
                    "mean_predicted_probability": math.nan,
                    "observed_positive_rate": math.nan,
                }
            )
            continue
        rows.append(
            {
                "bin_index": idx,
                "bin_left": edges[idx],
                "bin_right": edges[idx + 1],
                "count": int(mask.sum()),
                "mean_predicted_probability": float(score[mask].mean()),
                "observed_positive_rate": float(y_true[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def plot_horizontal_calibration(metrics_df: pd.DataFrame, output_path: Path, title: str) -> None:
    """Plot per-channel calibration ratios."""

    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(metrics_df))))
    ax.barh(metrics_df["channel"], metrics_df["calibration_ratio"], color="tab:blue", alpha=0.8)
    ax.axvline(1.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_xlabel("pred_total / true_total")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_totals_scatter(metrics_df: pd.DataFrame, output_path: Path, title: str) -> None:
    """Plot predicted vs true channel totals."""

    fig, ax = plt.subplots(figsize=(6, 6))
    x = np.maximum(metrics_df["true_total"].to_numpy(dtype=float), 1e-3)
    y = np.maximum(metrics_df["pred_total"].to_numpy(dtype=float), 1e-3)
    ax.scatter(x, y, s=30, alpha=0.8)
    lim = max(float(np.max(x)), float(np.max(y)), 1.0)
    ax.plot([1e-3, lim], [1e-3, lim], color="black", linestyle="--", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("True total mass")
    ax.set_ylabel("Predicted total mass")
    ax.set_title(title)
    for _, row in metrics_df.iterrows():
        ax.annotate(row["channel"], (max(row["true_total"], 1e-3), max(row["pred_total"], 1e-3)), fontsize=7, xytext=(3, 3), textcoords="offset points")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_map_panel(
    arrays: list[tuple[str, np.ndarray]],
    *,
    valid_mask: np.ndarray,
    output_path: Path,
    title: str,
    cmap: str = "viridis",
) -> None:
    """Save a horizontal panel of raster maps."""

    fig, axes = plt.subplots(1, len(arrays), figsize=(4 * len(arrays), 4))
    if len(arrays) == 1:
        axes = [axes]
    for ax, (label, values) in zip(axes, arrays, strict=False):
        arr = np.asarray(values, dtype=np.float32).copy()
        arr[~valid_mask] = np.nan
        im = ax.imshow(arr, origin="lower", cmap=cmap)
        ax.set_title(label)
        ax.axis("off")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_top_overlap_map(
    *,
    true_map: np.ndarray,
    pred_map: np.ndarray,
    valid_mask: np.ndarray,
    frac: float,
    output_path: Path,
    title: str,
) -> None:
    """Plot true/predicted hotspot overlap."""

    truth = np.asarray(true_map, dtype=np.float64)
    pred = np.asarray(pred_map, dtype=np.float64)
    true_mask_flat = top_fraction_mask(truth[valid_mask], frac)
    pred_mask_flat = top_fraction_mask(pred[valid_mask], frac)
    true_mask = np.zeros_like(valid_mask, dtype=np.int8)
    pred_mask = np.zeros_like(valid_mask, dtype=np.int8)
    true_mask[valid_mask] = true_mask_flat.astype(np.int8)
    pred_mask[valid_mask] = pred_mask_flat.astype(np.int8)
    overlap = true_mask + pred_mask * 2
    plot_map_panel(
        [("true top", true_mask), ("pred top", pred_mask), ("overlap", overlap)],
        valid_mask=valid_mask,
        output_path=output_path,
        title=title,
        cmap="magma",
    )


def plot_reliability_curve(curve_df: pd.DataFrame, output_path: Path, title: str) -> None:
    """Plot occupancy reliability curve."""

    fig, ax = plt.subplots(figsize=(5, 5))
    mask = curve_df["count"] > 0
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1.0)
    ax.plot(curve_df.loc[mask, "mean_predicted_probability"], curve_df.loc[mask, "observed_positive_rate"], marker="o")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive rate")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def build_candidate_summary_row(
    *,
    candidate_id: str,
    nuts3_group: tuple[str, ...],
    subset_df: pd.DataFrame,
    boundaries: gpd.GeoDataFrame,
    lookup_row: dict[str, Any] | None,
) -> dict[str, Any]:
    """Summarize one candidate group."""

    boundary_subset = boundaries[boundaries["NUTS_ID"].isin(nuts3_group)].copy()
    geometry = unary_union(boundary_subset.geometry.tolist())
    area_km2 = float(geometry.area / 1_000_000.0) if not geometry.is_empty else math.nan
    names = " | ".join(boundary_subset.set_index("NUTS_ID").reindex(list(nuts3_group))["NAME_LATN"].fillna(pd.Series(list(nuts3_group))).tolist())
    row = {
        "candidate_id": candidate_id,
        "nuts3_ids": ",".join(nuts3_group),
        "nuts3_names": names,
        "num_regions": len(nuts3_group),
        "valid_cells": int(len(subset_df)),
        "area_km2": area_km2,
        "geo_distance_to_slovakia": float(lookup_row.get("geo_distance", math.nan)) if lookup_row else math.nan,
        "score": float(lookup_row.get("score", math.nan)) if lookup_row else math.nan,
    }
    return row


def evaluation_score(metrics_df: pd.DataFrame, *, group_name: str = "all_animals") -> float:
    """Simple downstream-oriented score for variant comparison."""

    row = metrics_df[metrics_df["group"].eq(group_name)].head(1)
    if row.empty:
        return math.nan
    entry = row.iloc[0]
    components = [
        1.0 / (1.0 + float(entry.get("global_log_total_error", math.nan))),
        float(entry.get("top_10pct_mass_recall", math.nan)),
        float(entry.get("mass_capture_at_top_10pct_pred", math.nan)),
        0.5 + 0.5 * float(entry.get("spearman_corr_log_mass", math.nan)),
    ]
    finite = [value for value in components if math.isfinite(value)]
    return float(np.mean(finite)) if finite else math.nan


def evaluate_candidate(
    *,
    candidate_id: str,
    nuts3_group: tuple[str, ...],
    df: pd.DataFrame,
    boundaries: gpd.GeoDataFrame,
    lookup_row: dict[str, Any] | None,
    checkpoint: dict[str, Any],
    model: v5.AutoencoderBackboneMassFieldModelV5,
    model_config: v5.LocationMassFieldConfig,
    feature_columns: tuple[str, ...],
    target_spec: v5.ChannelTargetSpec,
    device: torch.device,
    config: EvalConfig,
) -> dict[str, Any]:
    """Run full evaluation for one selected NUTS3 group."""

    subset_df = df[df["nuts3_id"].astype(str).isin(nuts3_group)].copy()
    if subset_df.empty:
        raise RuntimeError(f"Candidate {candidate_id} has no rows for NUTS3 IDs {nuts3_group}.")
    topology = build_topology_for_subset(subset_df, grid_resolution_m=model_config.grid_resolution_m)
    positions = topology.positions
    rows = positions["grid_row"].to_numpy(dtype=np.int32)
    cols = positions["grid_col"].to_numpy(dtype=np.int32)
    valid_mask = v3b.make_valid_cell_mask((int(topology.n_rows), int(topology.n_cols)), rows, cols)
    normalizer = v3b.fit_feature_normalizer(
        subset_df.loc[:, feature_columns],
        checkpoint=checkpoint,
        use_checkpoint_normalization=True,
    )
    features = v3b.transform_features(subset_df.loc[:, feature_columns], normalizer)
    true_mass = v5.build_mass_grid(
        subset_df,
        rows,
        cols,
        shape=(int(topology.n_rows), int(topology.n_cols)),
        target_spec=target_spec,
        config=model_config,
    )
    true_mass[:, ~valid_mask] = 0.0
    center_weight = v3b.make_gaussian_center_weight(int(model_config.patch_size), float(model_config.center_weight_sigma_fraction))
    stitched = v5.predict_validation_stitched_v5(
        model,
        all_features=features,
        all_rows=rows,
        all_cols=cols,
        validation_rows=rows,
        validation_cols=cols,
        topology=topology,
        config=model_config,
        center_weight=center_weight,
        valid_mask=valid_mask,
        validation_mass_grid=true_mass,
        device=device,
    )
    raw_pred_mass = stitched["pred_mass"].copy()
    occupancy_prob = 1.0 / (1.0 + np.exp(-stitched["occupancy_logits"]))
    per_channel_factor, global_factor = calibration_factors(true_mass, raw_pred_mass)
    group_defs = build_group_definitions(target_spec.categories)
    aggregate_true = aggregate_mass(true_mass, group_defs)

    candidate_dir = config.output_dir / candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = candidate_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    channel_rows: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []
    occupancy_rows: list[dict[str, Any]] = []
    smoothed_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []

    for channel_name, factor in zip(target_spec.categories, per_channel_factor, strict=False):
        calibration_rows.append(
            {
                "candidate_id": candidate_id,
                "channel": channel_name,
                "per_channel_total_factor": float(factor),
                "global_total_factor": float(global_factor),
            }
        )

    variant_maps: dict[str, np.ndarray] = {}
    variant_scores: dict[str, float] = {}
    for variant in ("raw", "per_channel_total_calibrated", "global_total_calibrated"):
        pred_mass = apply_prediction_variant(raw_pred_mass, per_channel_factor=per_channel_factor, global_factor=global_factor, variant=variant)
        variant_maps[variant] = pred_mass
        for idx, channel_name in enumerate(target_spec.categories):
            channel_rows.append(
                compute_channel_metrics(
                    candidate_id=candidate_id,
                    variant=variant,
                    channel_name=channel_name,
                    true_map=true_mass[idx],
                    pred_map=pred_mass[idx],
                    occupancy_prob=occupancy_prob[idx],
                    presence_threshold=config.presence_threshold,
                    top_fractions=config.top_fractions,
                )
            )
        aggregate_pred = aggregate_mass(pred_mass, group_defs)
        for group_name, true_map in aggregate_true.items():
            aggregate_rows.append(
                compute_channel_metrics(
                    candidate_id=candidate_id,
                    variant=variant,
                    channel_name=group_name,
                    true_map=true_map,
                    pred_map=aggregate_pred[group_name],
                    occupancy_prob=np.clip(aggregate_pred[group_name] / max(float(aggregate_pred[group_name].max()), 1.0), 0.0, 1.0),
                    presence_threshold=config.presence_threshold,
                    top_fractions=config.top_fractions,
                )
                | {"group": group_name}
            )
            for sigma_km in config.smoothing_sigma_km:
                smoothed_rows.append(
                    compute_smoothed_metrics(
                        candidate_id=candidate_id,
                        variant=variant,
                        group_name=group_name,
                        true_map=true_map,
                        pred_map=aggregate_pred[group_name],
                        valid_mask=valid_mask,
                        sigma_km=float(sigma_km),
                        grid_resolution_m=float(model_config.grid_resolution_m),
                        top_fractions=config.top_fractions,
                    )
                )
        variant_scores[variant] = evaluation_score(pd.DataFrame(aggregate_rows).query("variant == @variant"), group_name="all_animals")

    for idx, channel_name in enumerate(target_spec.categories):
        occ_row = compute_occupancy_metrics(
            candidate_id=candidate_id,
            channel_name=channel_name,
            true_map=true_mass[idx],
            occupancy_prob=occupancy_prob[idx],
        )
        occupancy_rows.append(occ_row)
        curve = compute_reliability_curve((true_mass[idx].reshape(-1) > 0).astype(np.float32), occupancy_prob[idx].reshape(-1).astype(np.float32), config.reliability_bins)
        curve.to_csv(candidate_dir / f"reliability_curve_{sanitize_name(channel_name)}.csv", index=False)
        plot_reliability_curve(curve, plot_dir / f"reliability_curve_{sanitize_name(channel_name)}.png", f"Reliability: {channel_name}")

    channel_df = pd.DataFrame(channel_rows)
    aggregate_df = pd.DataFrame(aggregate_rows).rename(columns={"channel": "aggregate"})
    occupancy_df = pd.DataFrame(occupancy_rows)
    smoothed_df = pd.DataFrame(smoothed_rows)
    calibration_df = pd.DataFrame(calibration_rows)

    raw_channel_df = channel_df[channel_df["variant"].eq("raw")].copy()
    plot_horizontal_calibration(raw_channel_df, plot_dir / "per_channel_calibration_raw.png", f"{candidate_id}: raw channel calibration")
    plot_totals_scatter(raw_channel_df, plot_dir / "channel_total_scatter_raw.png", f"{candidate_id}: raw predicted vs true totals")

    for group_name in list(config.important_groups) + list(target_spec.categories):
        if group_name in aggregate_true:
            true_map = aggregate_true[group_name]
            pred_raw = aggregate_mass(variant_maps["raw"], group_defs)[group_name]
            pred_cal = aggregate_mass(variant_maps["per_channel_total_calibrated"], group_defs)[group_name]
        else:
            idx = target_spec.categories.index(group_name)
            true_map = true_mass[idx]
            pred_raw = variant_maps["raw"][idx]
            pred_cal = variant_maps["per_channel_total_calibrated"][idx]
        log_error = np.log1p(pred_raw) - np.log1p(true_map)
        safe_name = sanitize_name(group_name)
        plot_map_panel(
            [
                ("true mass", true_map),
                ("pred raw", pred_raw),
                ("pred per-channel cal", pred_cal),
                ("log error", log_error),
            ],
            valid_mask=valid_mask,
            output_path=plot_dir / f"spatial_maps_{safe_name}.png",
            title=f"{candidate_id}: {group_name}",
        )
        for sigma_km in (5.0, 10.0):
            sigma_cells = sigma_km * 1000.0 / float(model_config.grid_resolution_m)
            plot_map_panel(
                [
                    ("true smoothed", smooth_mass_map(true_map, valid_mask, sigma_cells=sigma_cells)),
                    ("pred smoothed", smooth_mass_map(pred_raw, valid_mask, sigma_cells=sigma_cells)),
                    ("log error", np.log1p(smooth_mass_map(pred_raw, valid_mask, sigma_cells=sigma_cells)) - np.log1p(smooth_mass_map(true_map, valid_mask, sigma_cells=sigma_cells))),
                ],
                valid_mask=valid_mask,
                output_path=plot_dir / f"smoothed_maps_{safe_name}_{int(sigma_km)}km.png",
                title=f"{candidate_id}: {group_name} smoothed {int(sigma_km)}km",
            )
        plot_top_overlap_map(
            true_map=true_map,
            pred_map=pred_raw,
            valid_mask=valid_mask,
            frac=0.05,
            output_path=plot_dir / f"top5_overlap_{safe_name}.png",
            title=f"{candidate_id}: top 5% overlap {group_name}",
        )

    channel_df.to_csv(candidate_dir / "per_candidate_channel_metrics.csv", index=False)
    aggregate_df.to_csv(candidate_dir / "per_candidate_aggregate_metrics.csv", index=False)
    occupancy_df.to_csv(candidate_dir / "occupancy_metrics.csv", index=False)
    smoothed_df.to_csv(candidate_dir / "smoothed_metrics.csv", index=False)
    calibration_df.to_csv(candidate_dir / "calibration_factors.csv", index=False)

    summary_row = build_candidate_summary_row(
        candidate_id=candidate_id,
        nuts3_group=nuts3_group,
        subset_df=subset_df,
        boundaries=boundaries,
        lookup_row=lookup_row,
    )
    summary_row.update(
        {
            "raw_score": variant_scores.get("raw", math.nan),
            "per_channel_calibrated_score": variant_scores.get("per_channel_total_calibrated", math.nan),
            "global_calibrated_score": variant_scores.get("global_total_calibrated", math.nan),
        }
    )
    all_animals_raw = aggregate_df[(aggregate_df["variant"].eq("raw")) & (aggregate_df["aggregate"].eq("all_animals"))].head(1)
    pigs_raw = aggregate_df[(aggregate_df["variant"].eq("raw")) & (aggregate_df["aggregate"].eq("all_pigs"))].head(1)
    ruminants_raw = aggregate_df[(aggregate_df["variant"].eq("raw")) & (aggregate_df["aggregate"].eq("all_ruminants"))].head(1)
    smooth_animals = smoothed_df[
        (smoothed_df["variant"].eq("raw"))
        & (smoothed_df["group"].eq("all_animals"))
        & (smoothed_df["sigma_km"].eq(5.0))
    ].head(1)
    if not all_animals_raw.empty:
        summary_row["top10_all_animals"] = float(all_animals_raw.iloc[0]["top_10pct_mass_recall"])
        summary_row["global_log_total_error"] = float(all_animals_raw.iloc[0]["global_log_total_error"])
    if not pigs_raw.empty:
        summary_row["top10_pigs"] = float(pigs_raw.iloc[0]["top_10pct_mass_recall"])
    if not ruminants_raw.empty:
        summary_row["top10_ruminants"] = float(ruminants_raw.iloc[0]["top_10pct_mass_recall"])
    if not smooth_animals.empty:
        summary_row["smoothed_spearman_5km_all_animals"] = float(smooth_animals.iloc[0]["smoothed_spearman"])

    report_metadata = {
        "candidate_summary": summary_row,
        "nuts3_ids": list(nuts3_group),
        "feature_columns": list(feature_columns),
        "channel_names": list(target_spec.categories),
        "grid_shape": {"n_rows": int(topology.n_rows), "n_cols": int(topology.n_cols)},
        "presence_threshold": float(config.presence_threshold),
        "smoothing_sigma_km": list(config.smoothing_sigma_km),
        "top_fractions": list(config.top_fractions),
    }
    (candidate_dir / "report_metadata.json").write_text(json.dumps(v3b.to_jsonable(report_metadata), indent=2, sort_keys=True))
    return {
        "summary": summary_row,
        "channel_metrics": channel_df,
        "aggregate_metrics": aggregate_df,
        "occupancy_metrics": occupancy_df,
        "smoothed_metrics": smoothed_df,
        "calibration_factors": calibration_df,
    }


def plot_candidate_comparison(candidate_summary: pd.DataFrame, output_dir: Path) -> None:
    """Plot candidate-level performance vs Slovakia similarity."""

    if candidate_summary.empty or candidate_summary["geo_distance_to_slovakia"].notna().sum() == 0:
        return
    plots = [
        ("raw_score", "raw_score"),
        ("global_log_total_error", "global_log_total_error"),
        ("top10_all_animals", "top10_all_animals"),
    ]
    for column, label in plots:
        if column not in candidate_summary.columns:
            continue
        fig, ax = plt.subplots(figsize=(6, 5))
        color = candidate_summary["num_regions"].to_numpy(dtype=float)
        scatter = ax.scatter(
            candidate_summary["geo_distance_to_slovakia"],
            candidate_summary[column],
            c=color,
            s=np.sqrt(candidate_summary["area_km2"].clip(lower=1.0)),
            cmap="viridis",
            alpha=0.85,
        )
        ax.set_xlabel("geo_distance_to_slovakia")
        ax.set_ylabel(label)
        ax.set_title(f"{label} vs Slovakia distance")
        for _, row in candidate_summary.iterrows():
            ax.annotate(row["candidate_id"], (row["geo_distance_to_slovakia"], row[column]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        fig.colorbar(scatter, ax=ax, label="num_regions")
        fig.tight_layout()
        fig.savefig(output_dir / f"candidate_error_vs_similarity_{label}.png", dpi=160)
        plt.close(fig)


def parse_args() -> EvalConfig:
    defaults = EvalConfig(checkpoint=DEFAULT_CHECKPOINT)
    parser = argparse.ArgumentParser(description="Evaluate a saved v5 mass-field model on explicit NUTS3 region groups.")
    parser.add_argument("--checkpoint", type=Path, default=defaults.checkpoint, help="Path to v5 checkpoint file.")
    parser.add_argument("--training-table", type=Path, default=defaults.training_table)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--nuts3-boundaries", type=Path, default=defaults.nuts3_boundaries)
    parser.add_argument("--selector-candidates-csv", type=Path, default=None)
    parser.add_argument("--candidate-nuts3", action="append", default=['HU211', 'HU212', 'HU213', 'HU221', 'HU222', 'HU120', 'HU110', 'HU311', 'HU312', 'HU313'], help="Comma-separated NUTS3 IDs. Repeat for multiple candidates.")
    parser.add_argument("--inference-batch-size", type=int, default=None)
    parser.add_argument("--presence-threshold", type=float, default=defaults.presence_threshold)
    parser.add_argument("--smoothing-sigma-km", default="2,5,10,20")
    parser.add_argument("--top-fractions", default="0.01,0.05,0.10")
    parser.add_argument("--important-groups", default="all_animals,all_pigs,all_ruminants,large_commercial")
    parser.add_argument("--reliability-bins", type=int, default=defaults.reliability_bins)
    parser.add_argument("--map-scatter-sample-size", type=int, default=defaults.map_scatter_sample_size)
    parser.add_argument("--device", default=None, help="Optional torch device override, e.g. cpu/cuda/mps. Default uses v5 training device selection.")
    args = parser.parse_args()
    return EvalConfig(
        checkpoint=args.checkpoint,
        training_table=args.training_table,
        output_dir=args.output_dir,
        nuts3_boundaries=args.nuts3_boundaries,
        selector_candidates_csv=args.selector_candidates_csv,
        candidate_nuts3=tuple(args.candidate_nuts3),
        inference_batch_size=args.inference_batch_size,
        presence_threshold=float(args.presence_threshold),
        smoothing_sigma_km=tuple(float(part) for part in str(args.smoothing_sigma_km).split(",") if str(part).strip()),
        top_fractions=tuple(float(part) for part in str(args.top_fractions).split(",") if str(part).strip()),
        important_groups=tuple(part.strip() for part in str(args.important_groups).split(",") if part.strip()),
        reliability_bins=int(args.reliability_bins),
        map_scatter_sample_size=int(args.map_scatter_sample_size),
        device=args.device,
    )


def main() -> None:
    configure_logging()
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    candidate_groups = parse_candidate_groups(config.candidate_nuts3)
    candidate_lookup = build_candidate_lookup(config.selector_candidates_csv)
    boundaries = load_nuts3_boundaries(config.nuts3_boundaries)
    validate_candidate_groups(candidate_groups, boundaries)

    LOGGER.info("Loading evaluation table: %s", config.training_table)
    df = pd.read_parquet(config.training_table)
    device = select_torch_device()
    if config.device is not None:
        device = torch.device(config.device)
    checkpoint = load_trusted_checkpoint(config.checkpoint, map_location=device)
    model_config = load_checkpoint_config(checkpoint)
    if config.inference_batch_size is not None:
        model_config.inference_batch_size = int(config.inference_batch_size)
    LOGGER.info("Using device: %s (same selection helper as v5 training)", device)

    target_spec = v5.infer_channel_spec(df, model_config, checkpoint=checkpoint)
    feature_columns = v5.select_feature_columns_v5(df, config=model_config, checkpoint=checkpoint, target_spec=target_spec)
    model = load_model(
        checkpoint,
        feature_count=len(feature_columns),
        channel_count=len(target_spec.categories),
        config=model_config,
        device=device,
    )
    LOGGER.info("Loaded v5 checkpoint with %s features and %s channels on %s", len(feature_columns), len(target_spec.categories), device)

    candidate_summaries: list[dict[str, Any]] = []
    channel_frames: list[pd.DataFrame] = []
    aggregate_frames: list[pd.DataFrame] = []
    occupancy_frames: list[pd.DataFrame] = []
    smoothed_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []

    for idx, nuts3_group in enumerate(candidate_groups, start=1):
        candidate_id = f"candidate_{idx:03d}"
        LOGGER.info("Evaluating %s: %s", candidate_id, ",".join(nuts3_group))
        lookup_row = candidate_lookup.get(tuple(sorted(nuts3_group)))
        result = evaluate_candidate(
            candidate_id=candidate_id,
            nuts3_group=nuts3_group,
            df=df,
            boundaries=boundaries,
            lookup_row=lookup_row,
            checkpoint=checkpoint,
            model=model,
            model_config=model_config,
            feature_columns=feature_columns,
            target_spec=target_spec,
            device=device,
            config=config,
        )
        candidate_summaries.append(result["summary"])
        channel_frames.append(result["channel_metrics"])
        aggregate_frames.append(result["aggregate_metrics"])
        occupancy_frames.append(result["occupancy_metrics"])
        smoothed_frames.append(result["smoothed_metrics"])
        calibration_frames.append(result["calibration_factors"])

    candidate_summary_df = pd.DataFrame(candidate_summaries)
    channel_df = pd.concat(channel_frames, ignore_index=True) if channel_frames else pd.DataFrame()
    aggregate_df = pd.concat(aggregate_frames, ignore_index=True) if aggregate_frames else pd.DataFrame()
    occupancy_df = pd.concat(occupancy_frames, ignore_index=True) if occupancy_frames else pd.DataFrame()
    smoothed_df = pd.concat(smoothed_frames, ignore_index=True) if smoothed_frames else pd.DataFrame()
    calibration_df = pd.concat(calibration_frames, ignore_index=True) if calibration_frames else pd.DataFrame()

    candidate_summary_df.to_csv(config.output_dir / "candidate_summary.csv", index=False)
    channel_df.to_csv(config.output_dir / "per_candidate_channel_metrics.csv", index=False)
    aggregate_df.to_csv(config.output_dir / "per_candidate_aggregate_metrics.csv", index=False)
    smoothed_df.to_csv(config.output_dir / "smoothed_metrics.csv", index=False)
    occupancy_df.to_csv(config.output_dir / "occupancy_metrics.csv", index=False)
    calibration_df.to_csv(config.output_dir / "calibration_factors.csv", index=False)

    final_ranked = candidate_summary_df.sort_values(["raw_score", "top10_all_animals"], ascending=[False, False]).reset_index(drop=True)
    final_ranked.to_csv(config.output_dir / "final_ranked_candidates.csv", index=False)
    plot_candidate_comparison(candidate_summary_df, config.output_dir)

    run_metadata = {
        "config": asdict(config),
        "checkpoint": str(config.checkpoint),
        "feature_columns": list(feature_columns),
        "channel_names": list(target_spec.categories),
        "candidate_count": len(candidate_groups),
    }
    (config.output_dir / "run_metadata.json").write_text(json.dumps(v3b.to_jsonable(run_metadata), indent=2, sort_keys=True))
    LOGGER.info("Wrote v5 region-evaluation outputs to %s", config.output_dir)


if __name__ == "__main__":
    main()
