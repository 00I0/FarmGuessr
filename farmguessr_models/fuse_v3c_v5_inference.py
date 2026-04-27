"""Inference-only fusion of v3c decoded points and v5 animal-mass rasters."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from farmguessr_ml.benchmark import load_training_table
from farmguessr_ml.model_interface import SpatialTopology
from farmguessr_models import cnn_autoencode_backbone_spatial_v3b as v3b
from farmguessr_models import cnn_autoencode_backbone_spatial_v3c as v3c
from farmguessr_models import cnn_autoencode_backbone_spatial_v5 as v5
from farmguessr_models import decode_sweep_v3c
from farmguessr_representation.torch_cnn_autoencoder_v5 import load_trusted_checkpoint, select_torch_device

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOGGER = logging.getLogger("farmguessr_models.fuse_v3c_v5_inference")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAINING_TABLE = PROJECT_ROOT / "outputs" / "ml_prepared" / "training_ml_prepared_grid_level_200m_mass.parquet"
DEFAULT_BOUNDARIES = PROJECT_ROOT / "cache" / "raw" / "admin" / "NUTS_RG_01M_2021_3035_LEVL_3.geojson"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "v3c_v5_fusion"
V5_VARIANTS = ("raw", "global_calibrated", "per_channel_calibrated")
APPROACHES = ("v5_raster_only", "v3c_points_only", "hybrid_v3c_v5")
AGGREGATES = ("all_animals", "all_pigs", "all_ruminants", "large_commercial", "small_commercial")
BUCKET_NAMES = v3c.BUCKET_NAMES
EPS = 1e-8


@dataclass(frozen=True)
class FusionConfig:
    training_table: Path = DEFAULT_TRAINING_TABLE
    nuts3_ids: tuple[str, ...] = ()
    candidate_csv: Path | None = None
    candidate_label: str | None = None
    candidate_rank: int | None = None
    v5_checkpoint: Path | None = None
    v3c_checkpoint: Path | None = None
    v3c_decode_profile: Path | None = None
    v3c_sweep_results: Path | None = None
    v3c_profile_selection_metric: str = "weighted_f1_2000m"
    disable_v3c_option_b: bool = True
    empty_prediction_distance_penalty_m: float = 10_000.0
    output_dir: Path = DEFAULT_OUTPUT_DIR
    batch_size: int | None = None
    inference_batch_size: int | None = None
    device: str = "auto"
    prediction_variants: tuple[str, ...] = ("raw", "global_calibrated", "per_channel_calibrated")
    calibration_source: str = "none"
    allocation_mode: str = "nuts3"
    tile_size_km: float = 20.0
    allocation_smoothing_km: float = 5.0
    point_allocation_fraction: float = 0.85
    v3c_score_power: float = 1.0
    v5_local_mass_power: float = 0.5
    bucket_prior_power: float = 1.0
    smooth_sigmas_km: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0)
    plot_aggregates: tuple[str, ...] = AGGREGATES
    full_channel_plots: bool = False
    reuse_cache: bool = False
    save_cache: bool = False
    nuts3_boundaries: Path = DEFAULT_BOUNDARIES
    bucket_prior_stat: str = "hybrid_default"


@dataclass(frozen=True)
class RegionData:
    nuts3_ids: tuple[str, ...]
    subset_df: pd.DataFrame
    topology: SpatialTopology
    rows: np.ndarray
    cols: np.ndarray
    valid_mask: np.ndarray
    cell_frame: pd.DataFrame
    boundaries: gpd.GeoDataFrame


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def sanitize_name(value: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(value).strip().lower()).strip("_") or "value"


def parse_csv_tuple(value: str | None, *, cast: type = str) -> tuple[Any, ...] | None:
    if value is None or str(value).strip() == "":
        return None
    return tuple(cast(part.strip()) for part in str(value).split(",") if part.strip())


def parse_nuts3_tokens(values: tuple[str, ...]) -> tuple[str, ...]:
    ids: set[str] = set()
    for value in values:
        for token in re.split(r"[,\\s]+", str(value).strip()):
            token = token.strip().upper()
            if token:
                ids.add(token)
    return tuple(sorted(ids))


def resolve_device(raw: str) -> torch.device:
    lowered = str(raw).strip().lower()
    if lowered == "auto":
        return select_torch_device()
    if lowered == "mps":
        return torch.device("mps")
    if lowered == "cuda":
        return torch.device("cuda")
    return torch.device("cpu")


def load_nuts3_boundaries(path: Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    return gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()


def build_nuts3_adjacency(boundaries: gpd.GeoDataFrame) -> dict[str, set[str]]:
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


def validate_contiguous_nuts3_group(group: tuple[str, ...], boundaries: gpd.GeoDataFrame) -> None:
    known = set(boundaries["NUTS_ID"].astype(str))
    missing = [nuts3 for nuts3 in group if nuts3 not in known]
    if missing:
        raise ValueError(f"Unknown NUTS3 IDs in selected group: {missing}")
    adjacency = build_nuts3_adjacency(boundaries)
    if not is_connected_group(group, adjacency):
        raise ValueError(
            "Selected NUTS3 group is not contiguous in the NUTS3 adjacency graph: "
            f"{','.join(group)}"
        )


def select_candidate_from_csv(path: Path, *, label: str | None, rank: int | None) -> tuple[str, ...]:
    df = pd.read_csv(path)
    if label is not None:
        if "label" not in df.columns:
            raise ValueError(f"Candidate CSV does not contain label column: {path}")
        row = df[df["label"].astype(str) == str(label)]
        if row.empty:
            raise ValueError(f"Candidate label {label!r} not found in {path}")
        return parse_nuts3_tokens((str(row.iloc[0]["nuts3_ids"]),))
    if rank is not None:
        if "rank" in df.columns:
            row = df[df["rank"] == int(rank)]
            if row.empty:
                raise ValueError(f"Candidate rank {rank} not found in {path}")
            return parse_nuts3_tokens((str(row.iloc[0]["nuts3_ids"]),))
        row = df.iloc[[max(0, int(rank) - 1)]]
        return parse_nuts3_tokens((str(row.iloc[0]["nuts3_ids"]),))
    raise ValueError("candidate-csv requires either --candidate-label or --candidate-rank")


def resolve_nuts3_ids(config: FusionConfig) -> tuple[str, ...]:
    if config.nuts3_ids:
        return parse_nuts3_tokens(tuple(str(v) for v in config.nuts3_ids))
    if config.candidate_csv is not None:
        return resolve_nuts3_ids(
            FusionConfig(
                **{
                    **asdict(config),
                    "nuts3_ids": select_candidate_from_csv(config.candidate_csv, label=config.candidate_label, rank=config.candidate_rank),
                }
            )
        )
    raise ValueError("Provide either --nuts3-ids or --candidate-csv with --candidate-label/--candidate-rank")


def build_topology_for_subset(df: pd.DataFrame, *, grid_resolution_m: float) -> SpatialTopology:
    x_min = float(df["x_3035"].min())
    y_min = float(df["y_3035"].min())
    grid_col = np.rint((df["x_3035"].to_numpy(dtype=float) - x_min) / float(grid_resolution_m)).astype(np.int32)
    grid_row = np.rint((df["y_3035"].to_numpy(dtype=float) - y_min) / float(grid_resolution_m)).astype(np.int32)
    positions = pd.DataFrame(
        {"grid_row": grid_row, "grid_col": grid_col, "split": np.full(len(df), "validation", dtype=object)},
        index=df.index,
    )
    return SpatialTopology(
        grid_resolution_m=float(grid_resolution_m),
        n_rows=int(grid_row.max()) + 1,
        n_cols=int(grid_col.max()) + 1,
        positions=positions,
    )


def smooth_mass_map(values: np.ndarray, valid_mask: np.ndarray, *, sigma_cells: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if sigma_cells <= 0:
        out = values.copy()
        out[~valid_mask] = 0.0
        return out
    mask = valid_mask.astype(np.float32, copy=False)
    num = ndimage.gaussian_filter(values * mask, sigma=float(sigma_cells), mode="nearest")
    den = ndimage.gaussian_filter(mask, sigma=float(sigma_cells), mode="nearest")
    out = np.divide(num, np.maximum(den, 1e-6), out=np.zeros_like(num), where=den > 1e-6)
    out[~valid_mask] = 0.0
    return out.astype(np.float32, copy=False)


def stable_correlation(left: np.ndarray, right: np.ndarray, *, method: str) -> float:
    if len(left) == 0 or len(right) == 0:
        return math.nan
    sl = pd.Series(left)
    sr = pd.Series(right)
    if sl.nunique(dropna=True) <= 1 or sr.nunique(dropna=True) <= 1:
        return math.nan
    value = sl.corr(sr, method=method)
    return float(value) if pd.notna(value) else math.nan


def top_fraction_mask(values: np.ndarray, frac: float) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(flat) == 0:
        return np.zeros_like(flat, dtype=bool)
    n = max(1, int(math.ceil(len(flat) * float(frac))))
    idx = np.argpartition(-flat, min(n - 1, len(flat) - 1))[:n]
    out = np.zeros(len(flat), dtype=bool)
    out[idx] = True
    return out


def mass_topk_metrics(true_values: np.ndarray, pred_values: np.ndarray, frac: float) -> tuple[float, float]:
    truth = np.asarray(true_values, dtype=np.float64)
    pred = np.asarray(pred_values, dtype=np.float64)
    if len(truth) == 0 or float(truth.sum()) <= 0:
        return math.nan, math.nan
    true_mask = top_fraction_mask(truth, frac)
    pred_mask = top_fraction_mask(pred, frac)
    overlap = float((true_mask & pred_mask).sum() / max(true_mask.sum(), 1))
    capture = float(truth[pred_mask].sum() / max(float(truth.sum()), EPS))
    return capture, overlap


def aggregate_defs(channel_names: tuple[str, ...]) -> dict[str, np.ndarray]:
    idx = {name: i for i, name in enumerate(channel_names)}
    n = len(channel_names)

    def mask_for(predicate: Any) -> np.ndarray:
        mask = np.zeros(n, dtype=bool)
        for name, i in idx.items():
            if predicate(name):
                mask[i] = True
        return mask

    return {
        "all_animals": np.ones(n, dtype=bool),
        "all_pigs": mask_for(lambda name: "pig" in name),
        "all_ruminants": mask_for(lambda name: "ruminant" in name or "beef" in name or "dairy" in name),
        "large_commercial": mask_for(lambda name: name.startswith("large_")),
        "small_commercial": mask_for(lambda name: name.startswith("small_") or name == "commercial_small_ruminants"),
    }


def aggregate_raster(raster: np.ndarray, group_defs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: raster[mask].sum(axis=0).astype(np.float32, copy=False) for name, mask in group_defs.items() if bool(mask.any())}


def rasterize_points(points: pd.DataFrame, *, n_channels: int, shape: tuple[int, int], channel_names: tuple[str, ...]) -> np.ndarray:
    raster = np.zeros((n_channels, int(shape[0]), int(shape[1])), dtype=np.float32)
    if points.empty:
        return raster
    rr = points["row"].to_numpy(dtype=np.int32)
    cc = points["col"].to_numpy(dtype=np.int32)
    valid = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
    for idx, name in enumerate(channel_names):
        vals = pd.to_numeric(points[name], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        np.add.at(raster[idx], (rr[valid], cc[valid]), vals[valid])
    return raster


def build_region_data(df: pd.DataFrame, *, nuts3_ids: tuple[str, ...], grid_resolution_m: float, boundaries: gpd.GeoDataFrame) -> RegionData:
    subset = df[df["nuts3_id"].astype(str).isin(nuts3_ids)].copy()
    if subset.empty:
        raise RuntimeError(f"No rows found for NUTS3 IDs {nuts3_ids}")
    topology = build_topology_for_subset(subset, grid_resolution_m=grid_resolution_m)
    positions = topology.positions
    rows = positions["grid_row"].to_numpy(dtype=np.int32)
    cols = positions["grid_col"].to_numpy(dtype=np.int32)
    valid_mask = v3b.make_valid_cell_mask((int(topology.n_rows), int(topology.n_cols)), rows, cols)
    cell_frame = subset.copy()
    cell_frame["row"] = rows
    cell_frame["col"] = cols
    return RegionData(
        nuts3_ids=nuts3_ids,
        subset_df=subset,
        topology=topology,
        rows=rows,
        cols=cols,
        valid_mask=valid_mask,
        cell_frame=cell_frame,
        boundaries=boundaries[boundaries["NUTS_ID"].isin(nuts3_ids)].copy(),
    )


def checkpoint_config(checkpoint: dict[str, Any], cls: type) -> Any:
    defaults = cls()
    payload = checkpoint.get("config") or {}
    valid = {field.name for field in fields(cls)}
    values = {name: payload[name] for name in payload if name in valid}
    for key, value in list(values.items()):
        if isinstance(getattr(defaults, key), Path) and value is not None:
            values[key] = Path(value)
        elif isinstance(getattr(defaults, key), tuple) and isinstance(value, list):
            values[key] = tuple(value)
    merged = asdict(defaults)
    merged.update(values)
    return cls(**merged)


def load_v5_model(checkpoint_path: Path, *, feature_count: int, channel_count: int, device: torch.device) -> tuple[Any, Any]:
    checkpoint = load_trusted_checkpoint(checkpoint_path, map_location=device)
    config = checkpoint_config(checkpoint, v5.LocationMassFieldConfig)
    kwargs = v5.model_kwargs_from_config(config, feature_channels=feature_count, n_output_channels=channel_count, checkpoint=checkpoint)
    model = v5.AutoencoderBackboneMassFieldModelV5(**kwargs).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return checkpoint, model


def load_v3c_model(checkpoint_path: Path, *, feature_count: int, device: torch.device) -> tuple[Any, Any]:
    checkpoint = load_trusted_checkpoint(checkpoint_path, map_location=device)
    config = checkpoint_config(checkpoint, v3c.LocationBackboneConfig)
    kwargs = v3c.model_kwargs_from_config(config, feature_channels=feature_count, checkpoint=checkpoint)
    model = v3c.AutoencoderBackboneLocationModelV3C(**kwargs).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return checkpoint, model


def load_checkpoint_only(path: Path, *, device: torch.device) -> dict[str, Any]:
    return load_trusted_checkpoint(path, map_location=device)


def infer_v5_on_region(
    region: RegionData,
    df_all: pd.DataFrame,
    *,
    checkpoint: dict[str, Any],
    model: Any,
    config: v5.LocationMassFieldConfig,
    device: torch.device,
) -> dict[str, Any]:
    target_spec = v5.infer_channel_spec(df_all, config, checkpoint=checkpoint)
    feature_columns = v5.select_feature_columns_v5(df_all, config=config, checkpoint=checkpoint, target_spec=target_spec)
    normalizer = v3b.fit_feature_normalizer(region.subset_df.loc[:, feature_columns], checkpoint=checkpoint, use_checkpoint_normalization=True)
    features = v3b.transform_features(region.subset_df.loc[:, feature_columns], normalizer)
    true_mass = None
    try:
        true_mass = v5.build_mass_grid(
            region.subset_df,
            region.rows,
            region.cols,
            shape=(int(region.topology.n_rows), int(region.topology.n_cols)),
            target_spec=target_spec,
            config=config,
        )
        true_mass[:, ~region.valid_mask] = 0.0
    except Exception:
        true_mass = None
    with torch.inference_mode():
        stitched = v5.predict_validation_stitched_v5(
            model,
            all_features=features,
            all_rows=region.rows,
            all_cols=region.cols,
            validation_rows=region.rows,
            validation_cols=region.cols,
            topology=region.topology,
            config=config,
            center_weight=v3b.make_gaussian_center_weight(int(config.patch_size), float(config.center_weight_sigma_fraction)),
            valid_mask=region.valid_mask,
            validation_mass_grid=true_mass if true_mass is not None else np.zeros((len(target_spec.categories), region.topology.n_rows, region.topology.n_cols), dtype=np.float32),
            device=device,
        )
    return {
        "target_spec": target_spec,
        "feature_columns": feature_columns,
        "pred_mass": stitched["pred_mass"].astype(np.float32, copy=False),
        "validation_mass": stitched["validation_mass"].astype(np.float32, copy=False),
        "true_mass": true_mass,
    }


def empty_validation_sites_by_bucket() -> dict[int, np.ndarray]:
    return {b: np.zeros((0, 4), dtype=np.float32) for b in range(len(BUCKET_NAMES))}


def infer_v3c_on_region(
    region: RegionData,
    df_all: pd.DataFrame,
    *,
    checkpoint: dict[str, Any],
    model: Any,
    config: v3c.LocationBackboneConfig,
    device: torch.device,
) -> dict[str, Any]:
    feature_columns = tuple(str(v) for v in checkpoint.get("feature_columns", []))
    if not feature_columns:
        feature_columns = tuple(
            c for c in region.subset_df.columns if c not in set(v3b.FORBIDDEN_FEATURE_COLUMNS) and pd.api.types.is_numeric_dtype(region.subset_df[c])
        )
    normalizer = v3b.fit_feature_normalizer(region.subset_df.loc[:, feature_columns], checkpoint=checkpoint, use_checkpoint_normalization=True)
    features = v3b.transform_features(region.subset_df.loc[:, feature_columns], normalizer)
    with torch.inference_mode():
        stitched = v3c.predict_validation_stitched_v3c(
            model,
            all_features=features,
            all_rows=region.rows,
            all_cols=region.cols,
            validation_rows=region.rows,
            validation_cols=region.cols,
            topology=region.topology,
            config=config,
            center_weight=v3b.make_gaussian_center_weight(int(config.patch_size), float(config.center_weight_sigma_fraction)),
            valid_mask=region.valid_mask,
            validation_sites_by_bucket=empty_validation_sites_by_bucket(),
            device=device,
        )
    return {"feature_columns": feature_columns, "stitched": stitched}


def choose_v3c_profile(config: FusionConfig) -> dict[str, Any]:
    if config.v3c_decode_profile is not None:
        path = config.v3c_decode_profile
        if path.suffix.lower() == ".json":
            return json.loads(path.read_text(encoding="utf-8"))
        df = pd.read_csv(path)
        row = df.iloc[0].to_dict()
        return row
    if config.v3c_sweep_results is None:
        return {}
    df = pd.read_csv(config.v3c_sweep_results)
    working = df.copy()
    if config.disable_v3c_option_b:
        option_cols = [c for c in working.columns if "option_b" in c.lower()]
        for col in option_cols:
            mask = working[col].astype(str).str.lower().isin({"false", "0", "no"})
            if bool(mask.any()):
                working = working[mask].copy()
    meta_cols = [c for c in working.columns if any(tok in c.lower() for tok in ("profile", "mode", "name"))]
    if meta_cols:
        meta_text = working[meta_cols].astype(str).agg(" ".join, axis=1).str.lower()
        strict_mask = meta_text.str.contains("strict", na=False) & meta_text.str.contains(r"per[_-]?bucket", regex=True, na=False)
        if bool(strict_mask.any()):
            working = working.loc[strict_mask].copy()
    metric = config.v3c_profile_selection_metric
    fallbacks = [metric, "score", "weighted_f1_2000m", "micro_f1_2000m", "val_score"]
    sort_metric = next((m for m in fallbacks if m in working.columns), None)
    if sort_metric is None:
        raise ValueError("Could not find a usable metric column in v3c sweep results")
    if "decoded_count_calibration_ratio" in working.columns:
        working["_count_closeness"] = np.abs(np.log(np.maximum(pd.to_numeric(working["decoded_count_calibration_ratio"], errors="coerce"), 1e-6)))
    else:
        working["_count_closeness"] = math.inf
    best = working.sort_values([sort_metric, "_count_closeness"], ascending=[False, True]).iloc[0]
    profile: dict[str, Any] = best.to_dict()
    params_by_bucket = {}
    try:
        params_by_bucket = decode_sweep_v3c.params_by_bucket_from_row(best)
    except Exception:
        params_by_bucket = {}
    profile["params_by_bucket"] = normalize_params_by_bucket(params_by_bucket)
    return profile


def normalize_params_by_bucket(raw: Any) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for key, value in (raw or {}).items():
        if isinstance(key, str) and key in BUCKET_NAMES:
            bucket_idx = BUCKET_NAMES.index(key)
        else:
            bucket_idx = int(key)
        if is_dataclass(value):
            value = asdict(value)
        elif not isinstance(value, dict):
            value = dict(value)
        out[int(bucket_idx)] = dict(value)
    return out


def apply_v3c_profile(base: v3c.LocationBackboneConfig, profile: dict[str, Any]) -> v3c.LocationBackboneConfig:
    updates = asdict(base)
    params_by_bucket = normalize_params_by_bucket(profile.get("params_by_bucket") or {})
    thresholds = list(base.decode_threshold_by_bucket)
    smooths = list(base.decode_smoothing_sigma_by_bucket_cells)
    peak_windows = list(base.decode_peak_window_by_bucket)
    min_distances = list(base.decode_min_distance_by_bucket_cells)
    local_windows = list(base.decode_local_support_window_by_bucket_cells)
    for bucket_idx, params in params_by_bucket.items():
        thresholds[int(bucket_idx)] = float(params.get("threshold", thresholds[int(bucket_idx)]))
        smooths[int(bucket_idx)] = float(params.get("smoothing", smooths[int(bucket_idx)]))
        peak_windows[int(bucket_idx)] = int(params.get("peak_window", peak_windows[int(bucket_idx)]))
        min_distances[int(bucket_idx)] = float(params.get("min_distance", min_distances[int(bucket_idx)]))
        local_windows[int(bucket_idx)] = int(params.get("local_support_window", local_windows[int(bucket_idx)]))
    updates["decode_threshold_by_bucket"] = tuple(thresholds)
    updates["decode_smoothing_sigma_by_bucket_cells"] = tuple(smooths)
    updates["decode_peak_window_by_bucket"] = tuple(peak_windows)
    updates["decode_min_distance_by_bucket_cells"] = tuple(min_distances)
    updates["decode_local_support_window_by_bucket_cells"] = tuple(local_windows)
    return v3c.LocationBackboneConfig(**updates)


def decode_v3c_candidates(
    stitched: dict[str, Any],
    *,
    region: RegionData,
    config: v3c.LocationBackboneConfig,
    profile: dict[str, Any],
) -> pd.DataFrame:
    params_by_bucket = normalize_params_by_bucket(profile.get("params_by_bucket") or {})
    rows = []
    cell_lookup = region.cell_frame.groupby(["row", "col"]).first()
    for b, bucket_name in enumerate(BUCKET_NAMES):
        decoded, debug = v3c.decode_bucket_candidates(
            dense_prob=stitched["dense_prob"][b],
            dense_offsets=stitched["dense_offsets"][b],
            valid_mask=region.valid_mask,
            config=config,
            bucket_idx=b,
            predicted_count_prior=float(stitched["predicted_count_prior_by_bucket"][b]),
        )
        if len(decoded) == 0:
            continue
        bucket_cfg = params_by_bucket.get(b, {})
        score_multiplier = float(bucket_cfg.get("count_multiplier", 1.0))
        bucket_factor = float(bucket_cfg.get("calibration_factor", 1.0))
        top_k = bucket_cfg.get("top_k")
        max_candidates = bucket_cfg.get("max_candidates")
        if top_k is not None:
            decoded = decoded[np.argsort(-decoded[:, 2])][: int(top_k)]
        if max_candidates is not None:
            decoded = decoded[np.argsort(-decoded[:, 2])][: int(max_candidates)]
        for idx, cand in enumerate(decoded):
            row = int(np.clip(np.rint(cand[0]), 0, region.topology.n_rows - 1))
            col = int(np.clip(np.rint(cand[1]), 0, region.topology.n_cols - 1))
            if (row, col) in cell_lookup.index:
                cell = cell_lookup.loc[(row, col)]
                x = float(cell["x_3035"])
                y = float(cell["y_3035"])
                nuts3_id = str(cell["nuts3_id"])
            else:
                x = math.nan
                y = math.nan
                nuts3_id = ""
            rows.append(
                {
                    "candidate_id": f"{bucket_name}_{idx:05d}",
                    "decoded_source": "v3c_bucket_first",
                    "bucket": bucket_name,
                    "bucket_idx": b,
                    "row": row,
                    "col": col,
                    "x_3035": x,
                    "y_3035": y,
                    "nuts3_id": nuts3_id,
                    "bucket_score": float(cand[2]),
                    "raw_bucket_score": float(cand[3]),
                    "local_support": float(cand[4]),
                    "score_multiplier": score_multiplier,
                    "bucket_factor": bucket_factor,
                    **{f"decode_{k}": v for k, v in debug.items()},
                }
            )
    return pd.DataFrame(rows)


def compute_bucket_channel_priors(
    df: pd.DataFrame,
    *,
    target_spec: v5.ChannelTargetSpec,
    bucket_edges: tuple[float, float, float],
    selected_nuts3_ids: tuple[str, ...],
    stat: str,
) -> pd.DataFrame:
    work = df[~df["nuts3_id"].astype(str).isin(selected_nuts3_ids)].copy()
    if work.empty:
        work = df.copy()
    wide = work.loc[:, list(target_spec.wide_columns or ())].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    totals = wide.sum(axis=1).to_numpy(dtype=np.float32)

    def bucket_idx(value: float) -> int:
        e0, e1, e2 = bucket_edges
        if value < e0:
            return 0
        if value < e1:
            return 1
        if value < e2:
            return 2
        return 3

    bucket_ids = np.asarray([bucket_idx(float(v)) for v in totals], dtype=np.int32)
    rows = []
    for b, bucket_name in enumerate(BUCKET_NAMES):
        mask = bucket_ids == b
        if not bool(mask.any()):
            for channel in target_spec.categories:
                rows.append({"bucket": bucket_name, "channel": channel, "prior": 0.0})
            continue
        subset = wide.loc[mask]
        for channel, col in zip(target_spec.categories, subset.columns, strict=False):
            arr = subset[col].to_numpy(dtype=np.float32)
            arr = arr[np.isfinite(arr)]
            arr = arr[arr > 0]
            if len(arr) == 0:
                prior = 0.0
            elif stat == "median":
                prior = float(np.median(arr))
            elif stat == "mean":
                prior = float(np.mean(arr))
            elif stat == "trimmed_mean":
                lo, hi = np.quantile(arr, [0.1, 0.9])
                trimmed = arr[(arr >= lo) & (arr <= hi)]
                prior = float(np.mean(trimmed)) if len(trimmed) else float(np.mean(arr))
            elif stat == "p75":
                prior = float(np.quantile(arr, 0.75))
            else:
                if bucket_name in {"large", "huge"}:
                    prior = float(np.quantile(arr, 0.75))
                else:
                    prior = float(np.median(arr))
            rows.append({"bucket": bucket_name, "channel": channel, "prior": prior})
    return pd.DataFrame(rows)


def calibration_from_reference(
    *,
    pred_mass: np.ndarray,
    true_mass: np.ndarray | None,
    calibration_source: str,
) -> tuple[np.ndarray, float, str]:
    if calibration_source == "oracle_candidate" and true_mass is not None:
        true_total = true_mass.reshape(true_mass.shape[0], -1).sum(axis=1)
        pred_total = pred_mass.reshape(pred_mass.shape[0], -1).sum(axis=1)
        per_channel = true_total / np.maximum(pred_total, EPS)
        global_factor = float(true_total.sum() / max(float(pred_total.sum()), EPS))
        return per_channel.astype(np.float32, copy=False), global_factor, "oracle_candidate_not_deployable"
    return np.ones((pred_mass.shape[0],), dtype=np.float32), 1.0, "none"


def apply_variant(pred_mass: np.ndarray, *, variant: str, per_channel: np.ndarray, global_factor: float) -> np.ndarray:
    if variant == "raw":
        return pred_mass.copy()
    if variant == "global_calibrated":
        return pred_mass * float(global_factor)
    if variant == "per_channel_calibrated":
        return pred_mass * per_channel[:, None, None]
    raise ValueError(f"Unknown prediction variant: {variant}")


def build_v3c_points_only(
    candidates: pd.DataFrame,
    *,
    priors: pd.DataFrame,
    channel_names: tuple[str, ...],
    region: RegionData,
    score_power: float,
    per_channel_factor: np.ndarray,
    global_factor: float,
    variant: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    points = candidates.copy()
    if points.empty:
        for channel in channel_names:
            points[channel] = np.asarray([], dtype=np.float32)
        raster = np.zeros(
            (len(channel_names), int(region.topology.n_rows), int(region.topology.n_cols)),
            dtype=np.float32,
        )
        return points, raster
    prior_lookup = {(row["bucket"], row["channel"]): float(row["prior"]) for _, row in priors.iterrows()}
    score_multiplier = points["score_multiplier"].to_numpy(dtype=np.float32) if "score_multiplier" in points.columns else np.ones((len(points),), dtype=np.float32)
    bucket_factor = points["bucket_factor"].to_numpy(dtype=np.float32) if "bucket_factor" in points.columns else np.ones((len(points),), dtype=np.float32)
    candidate_factor = score_multiplier * bucket_factor
    for channel_idx, channel in enumerate(channel_names):
        base = np.asarray(
            [prior_lookup.get((bucket, channel), 0.0) for bucket in points["bucket"].astype(str)],
            dtype=np.float32,
        )
        score = np.power(np.maximum(points["bucket_score"].to_numpy(dtype=np.float32), EPS), float(score_power))
        values = base * score * np.maximum(candidate_factor, EPS)
        points[channel] = values
    raster = rasterize_points(points, n_channels=len(channel_names), shape=(region.topology.n_rows, region.topology.n_cols), channel_names=channel_names)
    raster = apply_variant(raster, variant=variant, per_channel=per_channel_factor, global_factor=global_factor)
    for channel_idx, channel in enumerate(channel_names):
        if channel_idx < len(per_channel_factor) and variant == "per_channel_calibrated":
            points[channel] = points[channel].to_numpy(dtype=np.float32) * float(per_channel_factor[channel_idx])
        elif variant == "global_calibrated":
            points[channel] = points[channel].to_numpy(dtype=np.float32) * float(global_factor)
    return points, raster


def allocation_area_ids(region: RegionData, *, mode: str, tile_size_km: float) -> np.ndarray:
    if mode == "nuts3":
        return region.cell_frame["nuts3_id"].astype(str).to_numpy()
    if mode == "tile":
        tile_cells = max(1, int(round((float(tile_size_km) * 1000.0) / float(region.topology.grid_resolution_m))))
        rr = (region.cell_frame["row"].to_numpy(dtype=np.int32) // tile_cells).astype(str)
        cc = (region.cell_frame["col"].to_numpy(dtype=np.int32) // tile_cells).astype(str)
        return np.asarray([f"tile_{r}_{c}" for r, c in zip(rr, cc, strict=False)], dtype=object)
    if mode == "gaussian":
        raise NotImplementedError("allocation-mode=gaussian is not implemented yet")
    raise ValueError(f"Unsupported allocation mode: {mode}")


def build_hybrid(
    candidates: pd.DataFrame,
    *,
    v5_mass: np.ndarray,
    priors: pd.DataFrame,
    channel_names: tuple[str, ...],
    region: RegionData,
    allocation_mode: str,
    tile_size_km: float,
    allocation_smoothing_km: float,
    point_allocation_fraction: float,
    v3c_score_power: float,
    v5_local_mass_power: float,
    bucket_prior_power: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    if candidates.empty:
        zero = np.zeros_like(v5_mass)
        return candidates.copy(), zero, zero, v5_mass.copy()
    points = candidates.copy().reset_index(drop=True)
    points["_point_idx"] = np.arange(len(points), dtype=np.int64)
    prior_lookup = {(row["bucket"], row["channel"]): float(row["prior"]) for _, row in priors.iterrows()}
    area_ids = allocation_area_ids(region, mode=allocation_mode, tile_size_km=tile_size_km)
    cell_area = pd.DataFrame({"row": region.cell_frame["row"], "col": region.cell_frame["col"], "area_id": area_ids})
    point_area = points.merge(cell_area.drop_duplicates(subset=["row", "col"]), on=["row", "col"], how="left")
    sigma_cells = float(allocation_smoothing_km) * 1000.0 / float(region.topology.grid_resolution_m)
    local_v5 = np.stack([smooth_mass_map(v5_mass[i], region.valid_mask, sigma_cells=sigma_cells) for i in range(v5_mass.shape[0])], axis=0)
    point_raster = np.zeros_like(v5_mass)
    residual = np.zeros_like(v5_mass)
    for ch_idx, channel in enumerate(channel_names):
        points[channel] = 0.0
        for area_id, cells in cell_area.groupby("area_id"):
            area_rows = cells["row"].to_numpy(dtype=np.int32)
            area_cols = cells["col"].to_numpy(dtype=np.int32)
            total_mass = float(v5_mass[ch_idx, area_rows, area_cols].sum())
            if total_mass <= 0:
                continue
            area_points = point_area[point_area["area_id"] == area_id].copy()
            if area_points.empty:
                residual[ch_idx, area_rows, area_cols] += v5_mass[ch_idx, area_rows, area_cols]
                continue
            bucket_prior = np.asarray([prior_lookup.get((bucket, channel), 0.0) for bucket in area_points["bucket"].astype(str)], dtype=np.float32)
            score_term = np.power(np.maximum(area_points["bucket_score"].to_numpy(dtype=np.float32), EPS), float(v3c_score_power))
            local_term = np.power(np.maximum(local_v5[ch_idx, area_points["row"].to_numpy(dtype=np.int32), area_points["col"].to_numpy(dtype=np.int32)], EPS), float(v5_local_mass_power))
            prior_term = np.power(np.maximum(bucket_prior, EPS), float(bucket_prior_power))
            profile_term = (
                area_points["score_multiplier"].to_numpy(dtype=np.float32) if "score_multiplier" in area_points.columns else np.ones((len(area_points),), dtype=np.float32)
            ) * (
                area_points["bucket_factor"].to_numpy(dtype=np.float32) if "bucket_factor" in area_points.columns else np.ones((len(area_points),), dtype=np.float32)
            )
            weights = score_term * local_term * prior_term * np.maximum(profile_term, EPS)
            if not np.isfinite(weights).any() or float(weights.sum()) <= 0:
                residual[ch_idx, area_rows, area_cols] += v5_mass[ch_idx, area_rows, area_cols]
                continue
            alloc_total = float(point_allocation_fraction) * total_mass
            point_mass = alloc_total * weights / max(float(weights.sum()), EPS)
            point_idx = area_points["_point_idx"].to_numpy(dtype=np.int64)
            points.loc[point_idx, channel] = point_mass
            rr = area_points["row"].to_numpy(dtype=np.int32)
            cc = area_points["col"].to_numpy(dtype=np.int32)
            np.add.at(point_raster[ch_idx], (rr, cc), point_mass.astype(np.float32))
            residual[ch_idx, area_rows, area_cols] += ((1.0 - float(point_allocation_fraction)) * v5_mass[ch_idx, area_rows, area_cols]).astype(np.float32)
    combined = point_raster + residual
    return points, residual, point_raster, combined


def compute_metrics_for_raster(
    *,
    approach: str,
    variant: str,
    pred_mass: np.ndarray,
    true_mass: np.ndarray | None,
    channel_names: tuple[str, ...],
    region: RegionData,
    smooth_sigmas_km: tuple[float, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    group_defs = aggregate_defs(channel_names)
    pred_agg = aggregate_raster(pred_mass, group_defs)
    true_agg = aggregate_raster(true_mass, group_defs) if true_mass is not None else {}
    channel_rows = []
    aggregate_rows = []
    smoothed_rows = []
    capture_rows = []
    if true_mass is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    valid = region.valid_mask
    for idx, name in enumerate(channel_names):
        truth = true_mass[idx, valid].reshape(-1).astype(np.float64)
        pred = pred_mass[idx, valid].reshape(-1).astype(np.float64)
        channel_rows.append(
            {
                "approach": approach,
                "variant": variant,
                "channel": name,
                "true_total": float(truth.sum()),
                "pred_total": float(pred.sum()),
                "calibration_ratio": float(pred.sum() / max(float(truth.sum()), EPS)) if float(truth.sum()) > 0 else math.nan,
                "global_log_total_error": float(abs(math.log1p(pred.sum()) - math.log1p(truth.sum()))),
                "log_mae_cell": float(np.mean(np.abs(np.log1p(pred) - np.log1p(truth)))),
                "log_rmse_cell": float(np.sqrt(np.mean((np.log1p(pred) - np.log1p(truth)) ** 2))),
                "spearman_log_cell": stable_correlation(np.log1p(pred), np.log1p(truth), method="spearman"),
                "pearson_log_cell": stable_correlation(np.log1p(pred), np.log1p(truth), method="pearson"),
            }
        )
    for name, pred_map in pred_agg.items():
        truth_map = true_agg[name]
        truth = truth_map[valid].reshape(-1).astype(np.float64)
        pred = pred_map[valid].reshape(-1).astype(np.float64)
        aggregate_rows.append(
            {
                "approach": approach,
                "variant": variant,
                "aggregate": name,
                "true_total": float(truth.sum()),
                "pred_total": float(pred.sum()),
                "calibration_ratio": float(pred.sum() / max(float(truth.sum()), EPS)) if float(truth.sum()) > 0 else math.nan,
                "global_log_total_error": float(abs(math.log1p(pred.sum()) - math.log1p(truth.sum()))),
                "log_mae_cell": float(np.mean(np.abs(np.log1p(pred) - np.log1p(truth)))),
                "log_rmse_cell": float(np.sqrt(np.mean((np.log1p(pred) - np.log1p(truth)) ** 2))),
                "spearman_log_cell": stable_correlation(np.log1p(pred), np.log1p(truth), method="spearman"),
                "pearson_log_cell": stable_correlation(np.log1p(pred), np.log1p(truth), method="pearson"),
            }
        )
        for sigma_km in smooth_sigmas_km:
            sigma_cells = float(sigma_km) * 1000.0 / float(region.topology.grid_resolution_m)
            truth_s = smooth_mass_map(truth_map, valid, sigma_cells=sigma_cells)
            pred_s = smooth_mass_map(pred_map, valid, sigma_cells=sigma_cells)
            truth_sv = truth_s[valid].reshape(-1).astype(np.float64)
            pred_sv = pred_s[valid].reshape(-1).astype(np.float64)
            smoothed_rows.append(
                {
                    "approach": approach,
                    "variant": variant,
                    "aggregate": name,
                    "sigma_km": float(sigma_km),
                    "smoothed_log_mae": float(np.mean(np.abs(np.log1p(pred_sv) - np.log1p(truth_sv)))),
                    "smoothed_log_rmse": float(np.sqrt(np.mean((np.log1p(pred_sv) - np.log1p(truth_sv)) ** 2))),
                    "smoothed_spearman": stable_correlation(np.log1p(pred_sv), np.log1p(truth_sv), method="spearman"),
                    "smoothed_pearson": stable_correlation(np.log1p(pred_sv), np.log1p(truth_sv), method="pearson"),
                }
            )
            for frac in (0.01, 0.05, 0.10):
                pct = int(round(frac * 100))
                capture, overlap = mass_topk_metrics(truth_sv, pred_sv, frac)
                smoothed_rows[-1][f"top_{pct}pct_mass_capture"] = capture
                smoothed_rows[-1][f"top_{pct}pct_overlap"] = overlap
            order = np.argsort(-pred_sv)
            sorted_true = truth_sv[order]
            cum = np.cumsum(sorted_true)
            total_true = max(float(truth_sv.sum()), EPS)
            for area_frac in np.linspace(0.01, 1.0, 100):
                n = max(1, int(math.ceil(len(sorted_true) * float(area_frac))))
                capture_rows.append(
                    {
                        "approach": approach,
                        "variant": variant,
                        "aggregate": name,
                        "sigma_km": float(sigma_km),
                        "area_fraction": float(area_frac),
                        "true_mass_capture": float(cum[min(n - 1, len(cum) - 1)] / total_true),
                    }
                )
    return pd.DataFrame(channel_rows), pd.DataFrame(aggregate_rows), pd.DataFrame(smoothed_rows), pd.DataFrame(capture_rows)


def score_variant(aggregate_df: pd.DataFrame, smoothed_df: pd.DataFrame) -> float:
    key_aggs = ("all_animals", "all_pigs", "all_ruminants")
    animals_row = aggregate_df[aggregate_df["aggregate"] == "all_animals"].head(1)
    comp1 = math.exp(-float(animals_row.iloc[0]["global_log_total_error"])) if not animals_row.empty else 0.0
    subset = smoothed_df[smoothed_df["aggregate"].isin(key_aggs) & smoothed_df["sigma_km"].isin([5.0, 10.0, 20.0])]
    comp2 = float(subset["smoothed_spearman"].mean(skipna=True)) if not subset.empty else 0.0
    subset_510 = smoothed_df[smoothed_df["aggregate"].isin(key_aggs) & smoothed_df["sigma_km"].isin([5.0, 10.0])]
    comp3 = float(subset_510["top_10pct_mass_capture"].mean(skipna=True)) if "top_10pct_mass_capture" in subset_510.columns and not subset_510.empty else 0.0
    comp4 = float(subset_510["top_10pct_overlap"].mean(skipna=True)) if "top_10pct_overlap" in subset_510.columns and not subset_510.empty else 0.0
    return float(0.25 * comp1 + 0.30 * comp2 + 0.25 * comp3 + 0.20 * comp4)


def plot_map(path: Path, arr: np.ndarray, *, valid_mask: np.ndarray, title: str) -> None:
    data = np.asarray(arr, dtype=np.float32).copy()
    data[~valid_mask] = np.nan
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(data, origin="lower")
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_region_overview(path: Path, *, region: RegionData) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    if not region.boundaries.empty:
        region.boundaries.boundary.plot(ax=ax, color="black", linewidth=1.0)
    else:
        ax.scatter(region.cell_frame["x_3035"], region.cell_frame["y_3035"], s=1)
    ax.set_title("Selected region overview")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_v3c_candidates(path: Path, *, region: RegionData, candidates: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    if not region.boundaries.empty:
        region.boundaries.boundary.plot(ax=ax, color="black", linewidth=1.0)
    for bucket, subset in candidates.groupby("bucket"):
        ax.scatter(subset["x_3035"], subset["y_3035"], s=np.maximum(subset["bucket_score"] * 60.0, 8.0), alpha=0.7, label=bucket)
    ax.legend()
    ax.set_title("v3c decoded candidates")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_npz_map(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def write_selected_profile(path: Path, profile: dict[str, Any]) -> None:
    path.write_text(json.dumps(v3b.to_jsonable(profile), indent=2, sort_keys=True), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-table", type=Path, default=DEFAULT_TRAINING_TABLE)
    parser.add_argument("--nuts3-ids", nargs="+", default=['HU211', 'HU212', 'HU213', 'HU221', 'HU222', 'HU120', 'HU110', 'HU311', 'HU312', 'HU313'])
    parser.add_argument("--candidate-csv", type=Path, default=None)
    parser.add_argument("--candidate-label", default=None)
    parser.add_argument("--candidate-rank", type=int, default=None)
    parser.add_argument("--v3c-checkpoint", type=Path, default=PROJECT_ROOT / 'outputs/cnn_autoencode_backbone_spatial_v3c/smooth_count_loss/fold_0/best_by_validation_score.pt')
    parser.add_argument("--v5-checkpoint", type=Path, default=PROJECT_ROOT / 'outputs/cnn_autoencode_backbone_spatial_v5/rotating/rotating_holdout/best_by_cycle_average.pt')
    parser.add_argument("--v3c-decode-profile", type=Path, default=None)
    parser.add_argument("--v3c-sweep-results", type=Path, default=PROJECT_ROOT / "outputs/cnn_autoencode_backbone_spatial_v3c/decode_sweeps/final_setting_33/decode_sweep_v3c_results.csv")
    parser.add_argument("--v3c-profile-selection-metric", default="weighted_f1_2000m")
    parser.add_argument("--disable-v3c-option-b", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--empty-prediction-distance-penalty-m", type=float, default=10_000.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--inference-batch-size", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--prediction-variants", nargs="+", default=["raw", "global_calibrated", "per_channel_calibrated"])
    parser.add_argument("--calibration-source", choices=("none", "oracle_candidate"), default="none")
    parser.add_argument("--allocation-mode", choices=("nuts3", "tile"), default="nuts3")
    parser.add_argument("--tile-size-km", type=float, default=20.0)
    parser.add_argument("--allocation-smoothing-km", type=float, default=5.0)
    parser.add_argument("--point-allocation-fraction", type=float, default=0.85)
    parser.add_argument("--v3c-score-power", type=float, default=1.0)
    parser.add_argument("--v5-local-mass-power", type=float, default=0.5)
    parser.add_argument("--bucket-prior-power", type=float, default=1.0)
    parser.add_argument("--smooth-sigmas-km", nargs="+", type=float, default=[2.0, 5.0, 10.0, 20.0])
    parser.add_argument("--plot-aggregates", nargs="+", default=list(AGGREGATES))
    parser.add_argument("--full-channel-plots", action="store_true")
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--save-cache", action="store_true")
    parser.add_argument("--nuts3-boundaries", type=Path, default=DEFAULT_BOUNDARIES)
    parser.add_argument("--bucket-prior-stat", choices=("hybrid_default", "median", "mean", "trimmed_mean", "p75"), default="hybrid_default")
    return parser


def config_from_args(args: argparse.Namespace) -> FusionConfig:
    return FusionConfig(
        training_table=args.training_table,
        nuts3_ids=tuple(str(v).upper() for v in (args.nuts3_ids or [])),
        candidate_csv=args.candidate_csv,
        candidate_label=args.candidate_label,
        candidate_rank=args.candidate_rank,
        v5_checkpoint=args.v5_checkpoint,
        v3c_checkpoint=args.v3c_checkpoint,
        v3c_decode_profile=args.v3c_decode_profile,
        v3c_sweep_results=args.v3c_sweep_results,
        v3c_profile_selection_metric=args.v3c_profile_selection_metric,
        disable_v3c_option_b=args.disable_v3c_option_b,
        empty_prediction_distance_penalty_m=args.empty_prediction_distance_penalty_m,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        inference_batch_size=args.inference_batch_size,
        device=args.device,
        prediction_variants=tuple(args.prediction_variants),
        calibration_source=args.calibration_source,
        allocation_mode=args.allocation_mode,
        tile_size_km=args.tile_size_km,
        allocation_smoothing_km=args.allocation_smoothing_km,
        point_allocation_fraction=args.point_allocation_fraction,
        v3c_score_power=args.v3c_score_power,
        v5_local_mass_power=args.v5_local_mass_power,
        bucket_prior_power=args.bucket_prior_power,
        smooth_sigmas_km=tuple(float(v) for v in args.smooth_sigmas_km),
        plot_aggregates=tuple(args.plot_aggregates),
        full_channel_plots=args.full_channel_plots,
        reuse_cache=args.reuse_cache,
        save_cache=args.save_cache,
        nuts3_boundaries=args.nuts3_boundaries,
        bucket_prior_stat=args.bucket_prior_stat,
    )


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    config = config_from_args(build_parser().parse_args(argv))
    device = resolve_device(config.device)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = config.output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = load_training_table(config.training_table)
    nuts3_ids = resolve_nuts3_ids(config)
    boundaries = load_nuts3_boundaries(config.nuts3_boundaries)
    validate_contiguous_nuts3_group(nuts3_ids, boundaries)

    v5_ckpt = load_checkpoint_only(config.v5_checkpoint, device=device)
    v5_cfg = checkpoint_config(v5_ckpt, v5.LocationMassFieldConfig)
    region = build_region_data(df, nuts3_ids=nuts3_ids, grid_resolution_m=float(v5_cfg.grid_resolution_m), boundaries=boundaries)

    v5_target_spec = v5.infer_channel_spec(df, v5_cfg, checkpoint=v5_ckpt)
    v5_feature_columns = v5.select_feature_columns_v5(df, config=v5_cfg, checkpoint=v5_ckpt, target_spec=v5_target_spec)
    v5_ckpt, v5_model = load_v5_model(config.v5_checkpoint, feature_count=len(v5_feature_columns), channel_count=len(v5_target_spec.categories), device=device)
    v5_cfg = checkpoint_config(v5_ckpt, v5.LocationMassFieldConfig)
    if config.inference_batch_size is not None:
        v5_cfg = v5.LocationMassFieldConfig(**{**asdict(v5_cfg), "inference_batch_size": int(config.inference_batch_size)})
    v5_out = infer_v5_on_region(region, df, checkpoint=v5_ckpt, model=v5_model, config=v5_cfg, device=device)
    true_mass = v5_out["true_mass"]

    v3c_ckpt = load_checkpoint_only(config.v3c_checkpoint, device=device)
    v3c_feature_columns = tuple(str(v) for v in v3c_ckpt.get("feature_columns", []))
    if not v3c_feature_columns:
        v3c_feature_columns = tuple(
            c
            for c in df.columns
            if c not in set(v3b.FORBIDDEN_FEATURE_COLUMNS) and pd.api.types.is_numeric_dtype(df[c])
        )
    v3c_ckpt, v3c_model = load_v3c_model(config.v3c_checkpoint, feature_count=len(v3c_feature_columns), device=device)
    v3c_cfg = checkpoint_config(v3c_ckpt, v3c.LocationBackboneConfig)
    if config.inference_batch_size is not None:
        v3c_cfg = v3c.LocationBackboneConfig(**{**asdict(v3c_cfg), "inference_batch_size": int(config.inference_batch_size)})
    selected_profile = choose_v3c_profile(config)
    selected_profile["params_by_bucket"] = normalize_params_by_bucket(selected_profile.get("params_by_bucket") or {})
    write_selected_profile(config.output_dir / "selected_v3c_decode_profile.json", selected_profile)
    v3c_cfg = apply_v3c_profile(v3c_cfg, selected_profile)
    v3c_out = infer_v3c_on_region(region, df, checkpoint=v3c_ckpt, model=v3c_model, config=v3c_cfg, device=device)
    v3c_candidates = decode_v3c_candidates(v3c_out["stitched"], region=region, config=v3c_cfg, profile=selected_profile)

    priors = compute_bucket_channel_priors(
        df,
        target_spec=v5_target_spec,
        bucket_edges=v3c_cfg.bucket_count_edges,
        selected_nuts3_ids=nuts3_ids,
        stat=config.bucket_prior_stat,
    )
    priors.to_csv(config.output_dir / "v3c_bucket_channel_priors.csv", index=False)

    per_channel_factor, global_factor, calibration_note = calibration_from_reference(
        pred_mass=v5_out["pred_mass"],
        true_mass=true_mass if config.calibration_source == "oracle_candidate" else None,
        calibration_source=config.calibration_source if config.calibration_source != "train_folds" else "none",
    )
    pd.DataFrame(
        {"channel": list(v5_target_spec.categories), "per_channel_factor": per_channel_factor, "global_factor": global_factor, "source": calibration_note}
    ).to_csv(config.output_dir / "v5_calibration_factors.csv", index=False)

    plot_region_overview(plots_dir / "selected_region_overview.png", region=region)
    if not v3c_candidates.empty:
        plot_v3c_candidates(plots_dir / "v3c_candidates_overlay.png", region=region, candidates=v3c_candidates)

    selected_meta = {
        "nuts3_ids": list(nuts3_ids),
        "n_cells": int(len(region.subset_df)),
        "grid_shape": [int(region.topology.n_rows), int(region.topology.n_cols)],
        "calibration_source_used": calibration_note,
        "bucket_prior_assignment_note": "approximate_total_animal_bucketization_fallback",
    }
    (config.output_dir / "selected_region_metadata.json").write_text(json.dumps(v3b.to_jsonable(selected_meta), indent=2, sort_keys=True), encoding="utf-8")
    region.cell_frame.to_parquet(config.output_dir / "selected_nuts3_cells.parquet", index=False)
    v3c_candidates.to_parquet(config.output_dir / "v3c_decoded_candidates.parquet", index=False)
    pred_grid: dict[str, Any] = {"row_id": region.subset_df.index.to_numpy()}
    for i, name in enumerate(v5_target_spec.categories):
        safe = sanitize_name(name)
        pred_grid[f"pred_mass_{safe}"] = v5_out["pred_mass"][i, region.rows, region.cols]
        if true_mass is not None:
            pred_grid[f"true_mass_{safe}"] = true_mass[i, region.rows, region.cols]
    pd.DataFrame(pred_grid).to_parquet(config.output_dir / "v5_grid_predictions.parquet", index=False)

    variant_summaries = []
    channel_frames = []
    aggregate_frames = []
    smoothed_frames = []
    capture_frames = []
    combined_rasters: dict[str, np.ndarray] = {}
    residual_rasters: dict[str, np.ndarray] = {}
    group_defs = aggregate_defs(v5_target_spec.categories)

    last_hybrid_points_df = pd.DataFrame()
    for variant in config.prediction_variants:
        v5_mass_variant = apply_variant(v5_out["pred_mass"], variant=variant, per_channel=per_channel_factor, global_factor=global_factor)
        v3c_points_df, v3c_raster = build_v3c_points_only(
            v3c_candidates,
            priors=priors,
            channel_names=v5_target_spec.categories,
            region=region,
            score_power=config.v3c_score_power,
            per_channel_factor=per_channel_factor,
            global_factor=global_factor,
            variant=variant,
        )
        hybrid_points_df, hybrid_residual, hybrid_point_raster, hybrid_combined = build_hybrid(
            v3c_candidates,
            v5_mass=v5_mass_variant,
            priors=priors,
            channel_names=v5_target_spec.categories,
            region=region,
            allocation_mode=config.allocation_mode,
            tile_size_km=config.tile_size_km,
            allocation_smoothing_km=config.allocation_smoothing_km,
            point_allocation_fraction=config.point_allocation_fraction,
            v3c_score_power=config.v3c_score_power,
            v5_local_mass_power=config.v5_local_mass_power,
            bucket_prior_power=config.bucket_prior_power,
        )
        last_hybrid_points_df = hybrid_points_df
        v3c_points_df.to_parquet(config.output_dir / f"v3c_points_only_pseudo_farms__{variant}.parquet", index=False)
        hybrid_points_df.to_parquet(config.output_dir / f"hybrid_pseudo_farms__{variant}.parquet", index=False)

        approach_payloads = {
            "v5_raster_only": v5_mass_variant,
            "v3c_points_only": v3c_raster,
            "hybrid_v3c_v5": hybrid_combined,
        }
        residual_payloads = {
            "v5_raster_only": np.zeros_like(v5_mass_variant),
            "v3c_points_only": np.zeros_like(v3c_raster),
            "hybrid_v3c_v5": hybrid_residual,
        }
        for approach, raster in approach_payloads.items():
            ch_df, agg_df, sm_df, cap_df = compute_metrics_for_raster(
                approach=approach,
                variant=variant,
                pred_mass=raster,
                true_mass=true_mass,
                channel_names=v5_target_spec.categories,
                region=region,
                smooth_sigmas_km=config.smooth_sigmas_km,
            )
            if not ch_df.empty:
                channel_frames.append(ch_df)
                aggregate_frames.append(agg_df)
                smoothed_frames.append(sm_df)
                capture_frames.append(cap_df)
                variant_summaries.append(
                    {
                        "approach": approach,
                        "variant": variant,
                        "score": score_variant(agg_df, sm_df),
                    }
                )
            pred_agg = aggregate_raster(raster, group_defs)
            for aggregate_name in config.plot_aggregates:
                if aggregate_name in pred_agg:
                    plot_map(plots_dir / f"{approach}_{variant}_{aggregate_name}.png", np.log1p(pred_agg[aggregate_name]), valid_mask=region.valid_mask, title=f"{approach} {variant} {aggregate_name}")
            combined_rasters[f"{approach}__{variant}"] = raster.astype(np.float32, copy=False)
            residual_rasters[f"{approach}__{variant}"] = residual_payloads[approach].astype(np.float32, copy=False)

    if true_mass is not None:
        true_agg = aggregate_raster(true_mass, group_defs)
        plot_map(plots_dir / "v5_all_animals_raw.png", np.log1p(aggregate_raster(v5_out["pred_mass"], group_defs)["all_animals"]), valid_mask=region.valid_mask, title="v5 raw all_animals")
        for aggregate_name in config.plot_aggregates:
            if aggregate_name in true_agg:
                plot_map(plots_dir / f"true_{aggregate_name}.png", np.log1p(true_agg[aggregate_name]), valid_mask=region.valid_mask, title=f"true {aggregate_name}")

    variant_summary_df = pd.DataFrame(variant_summaries)
    if not variant_summary_df.empty:
        variant_summary_df.to_csv(config.output_dir / "variant_summary.csv", index=False)
        variant_summary_df.sort_values(["score"], ascending=[False]).to_csv(config.output_dir / "variant_summary_ranked.csv", index=False)
    pd.concat(channel_frames, ignore_index=True).to_csv(config.output_dir / "per_variant_channel_metrics.csv", index=False) if channel_frames else pd.DataFrame().to_csv(config.output_dir / "per_variant_channel_metrics.csv", index=False)
    pd.concat(aggregate_frames, ignore_index=True).to_csv(config.output_dir / "per_variant_aggregate_metrics.csv", index=False) if aggregate_frames else pd.DataFrame().to_csv(config.output_dir / "per_variant_aggregate_metrics.csv", index=False)
    pd.concat(smoothed_frames, ignore_index=True).to_csv(config.output_dir / "per_variant_smoothed_metrics.csv", index=False) if smoothed_frames else pd.DataFrame().to_csv(config.output_dir / "per_variant_smoothed_metrics.csv", index=False)
    pd.concat(capture_frames, ignore_index=True).to_csv(config.output_dir / "cumulative_capture_metrics.csv", index=False) if capture_frames else pd.DataFrame().to_csv(config.output_dir / "cumulative_capture_metrics.csv", index=False)
    save_npz_map(config.output_dir / "combined_mass_rasters.npz", combined_rasters)
    save_npz_map(config.output_dir / "residual_mass_rasters.npz", residual_rasters)
    save_npz_map(config.output_dir / "v5_raster_raw.npz", {"pred_mass": v5_out["pred_mass"].astype(np.float32, copy=False)})
    save_npz_map(config.output_dir / "v3c_points_only_rasterized.npz", {"points_only": combined_rasters.get("v3c_points_only__raw", np.zeros_like(v5_out["pred_mass"]))})
    save_npz_map(config.output_dir / "hybrid_combined_mass_raster.npz", {"hybrid": combined_rasters.get("hybrid_v3c_v5__raw", np.zeros_like(v5_out["pred_mass"]))})
    save_npz_map(config.output_dir / "hybrid_residual_raster.npz", {"hybrid_residual": residual_rasters.get("hybrid_v3c_v5__raw", np.zeros_like(v5_out["pred_mass"]))})
    save_npz_map(
        config.output_dir / "hybrid_rasterized_points.npz",
        {
            "hybrid_points": rasterize_points(
                last_hybrid_points_df,
                n_channels=len(v5_target_spec.categories),
                shape=(region.topology.n_rows, region.topology.n_cols),
                channel_names=v5_target_spec.categories,
            )
        },
    )
    print(json.dumps({"output_dir": str(config.output_dir), "nuts3_ids": list(nuts3_ids)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
