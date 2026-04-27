"""Build final static FMD risk maps for Slovakia, Hungary, and Austria.

Slovakia uses hybrid v3c + v5 inference. Hungary and Austria use observed
farm/herd records. The final risk fields are computed over the combined sample.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio.features
from affine import Affine
from scipy import ndimage

from farmguessr_features.pipeline import PipelineConfig, load_local_herd_records
from farmguessr_ml.benchmark import load_training_table
from farmguessr_models import cnn_autoencode_backbone_spatial_v3c as v3c
from farmguessr_models import cnn_autoencode_backbone_spatial_v5 as v5
from farmguessr_models import fuse_v3c_v5_inference as fusion

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOGGER = logging.getLogger("make_final_hybrid_risk_map")
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_risk_map_2"
DEFAULT_TRAINING_TABLE = PROJECT_ROOT / "outputs" / "ml_prepared" / "training_ml_prepared_grid_level_200m_mass.parquet"
DEFAULT_SLOVAKIA_TABLE = PROJECT_ROOT / "outputs" / "ml_prepared" / "slovakia_ml_prepared_grid_level_200m_mass.parquet"
DEFAULT_BOUNDARIES = PROJECT_ROOT / "cache" / "raw" / "admin" / "NUTS_RG_01M_2021_3035_LEVL_3.geojson"
DEFAULT_V5_CHECKPOINT = PROJECT_ROOT / "outputs" / "cnn_autoencode_backbone_spatial_v5" / "rotating" / "rotating_holdout" / "best_by_cycle_average.pt"
DEFAULT_V3C_CHECKPOINT = PROJECT_ROOT / "outputs" / "cnn_autoencode_backbone_spatial_v3c" / "smooth_count_loss" / "fold_0" / "best_by_validation_score.pt"
DEFAULT_V3C_SWEEP_RESULTS = PROJECT_ROOT / "outputs" / "cnn_autoencode_backbone_spatial_v3c" / "decode_sweeps" / "final_setting_33" / "decode_sweep_v3c_results.csv"
COUNTRIES = ("SK", "HU", "AT")
EPS = 1e-8

CHANNEL_TO_HERD_TYPE = {
    "commercial_small_ruminants": "commercial small ruminants",
    "large_commercial_beef": "large commercial beef",
    "large_commercial_dairy": "large commercial dairy",
    "large_scale_commercial_breeding_pigs": "large-scale commercial breeding pigs",
    "large_scale_commercial_fattening_pigs": "large-scale commercial fattening pigs",
    "small_commercial_beef": "small commercial beef",
    "small_scale_commercial_pig": "small-scale commercial pig",
}

HERD_PARAMS = {
    "large commercial dairy": {"inf_weight": 2.0, "inf_power": 0.35, "susc_weight": 6.0, "susc_power": 0.35},
    "large commercial beef": {"inf_weight": 2.0, "inf_power": 0.35, "susc_weight": 6.0, "susc_power": 0.35},
    "small commercial beef": {"inf_weight": 2.0, "inf_power": 0.35, "susc_weight": 6.0, "susc_power": 0.35},
    "commercial buffalo": {"inf_weight": 2.0, "inf_power": 0.35, "susc_weight": 6.0, "susc_power": 0.35},
    "commercial small ruminants": {"inf_weight": 1.0, "inf_power": 0.35, "susc_weight": 1.0, "susc_power": 0.35},
    "large-scale commercial fattening pigs": {"inf_weight": 4.0, "inf_power": 0.35, "susc_weight": 0.4, "susc_power": 0.35},
    "large-scale commercial breeding pigs": {"inf_weight": 4.0, "inf_power": 0.35, "susc_weight": 0.4, "susc_power": 0.35},
    "small-scale commercial pig": {"inf_weight": 4.0, "inf_power": 0.35, "susc_weight": 0.4, "susc_power": 0.35},
}


@dataclass(frozen=True)
class RiskMapConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    training_table: Path = DEFAULT_TRAINING_TABLE
    slovakia_table: Path = DEFAULT_SLOVAKIA_TABLE
    nuts3_boundaries: Path = DEFAULT_BOUNDARIES
    v5_checkpoint: Path = DEFAULT_V5_CHECKPOINT
    v3c_checkpoint: Path = DEFAULT_V3C_CHECKPOINT
    v3c_decode_profile: Path | None = None
    v3c_sweep_results: Path | None = DEFAULT_V3C_SWEEP_RESULTS
    v3c_profile_selection_metric: str = "weighted_f1_2000m"
    variant: str = "hybrid_v3c_v5"
    prediction_variant: str = "raw"
    calibration_source: str = "none"
    allocation_mode: str = "nuts3"
    tile_size_km: float = 2
    allocation_smoothing_km: float = 5.0
    point_allocation_fraction: float = 0.85
    v3c_score_power: float = 1.0
    v5_local_mass_power: float = 0.5
    bucket_prior_power: float = 1.0
    bucket_prior_stat: str = "hybrid_default"
    sigma_km: float = 7.0
    grid_resolution_m: float = 1000.0
    device: str = "auto"
    percentile_clip: float = 99.5
    log_raw_plots: bool = False
    min_pseudo_mass: float = 1e-6
    save_farm_table: bool = True


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def as_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): as_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_jsonable(v) for v in value]
    return value


def ensure_boundaries_epsg3035(boundaries: gpd.GeoDataFrame, *, source: Path | None = None) -> gpd.GeoDataFrame:
    if boundaries.crs is None:
        label = str(source) if source is not None else "<in-memory boundaries>"
        raise RuntimeError(f"Boundary file has no CRS: {label}")
    if str(boundaries.crs).upper() != "EPSG:3035":
        boundaries = boundaries.to_crs("EPSG:3035")
    return boundaries


def validate_projected_3035_coordinates(frame: pd.DataFrame, *, label: str) -> None:
    required = {"x_3035", "y_3035"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"{label} is missing projected coordinate columns: {sorted(missing)}")
    coords = frame.loc[:, ["x_3035", "y_3035"]].to_numpy(dtype=float)
    if not np.isfinite(coords).all():
        raise RuntimeError(f"{label} contains NaN/inf projected coordinates")
    max_abs_x = float(np.max(np.abs(coords[:, 0]))) if len(coords) else 0.0
    max_abs_y = float(np.max(np.abs(coords[:, 1]))) if len(coords) else 0.0
    # EPSG:3035 coordinates over central Europe are meter-scale and well above
    # raw lon/lat magnitudes; this catches accidental unprojected inputs.
    if max_abs_x < 10_000.0 or max_abs_y < 10_000.0:
        raise RuntimeError(f"{label} does not look like EPSG:3035 coordinates")


def load_country_boundaries(path: Path) -> gpd.GeoDataFrame:
    boundaries = ensure_boundaries_epsg3035(fusion.load_nuts3_boundaries(path), source=path)
    if "CNTR_CODE" not in boundaries.columns:
        boundaries["CNTR_CODE"] = boundaries["NUTS_ID"].astype(str).str[:2]
    selected = boundaries[boundaries["CNTR_CODE"].isin(COUNTRIES)].copy()
    if selected.empty:
        raise RuntimeError(f"No SK/HU/AT boundaries found in {path}")
    return selected.dissolve(by="CNTR_CODE", as_index=False)[["CNTR_CODE", "geometry"]]


def infer_slovakia_hybrid(config: RiskMapConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    LOGGER.info("Running hybrid v3c + v5 inference for Slovakia only")
    device = fusion.resolve_device(config.device)
    training_df = load_training_table(config.training_table)
    slovakia_df = load_training_table(config.slovakia_table)
    sk_nuts3 = fusion.parse_nuts3_tokens(tuple(slovakia_df["nuts3_id"].dropna().astype(str).unique()))
    boundaries = ensure_boundaries_epsg3035(fusion.load_nuts3_boundaries(config.nuts3_boundaries), source=config.nuts3_boundaries)
    fusion.validate_contiguous_nuts3_group(sk_nuts3, boundaries)

    v5_ckpt = fusion.load_checkpoint_only(config.v5_checkpoint, device=device)
    v5_cfg = fusion.checkpoint_config(v5_ckpt, v5.LocationMassFieldConfig)
    region = fusion.build_region_data(
        slovakia_df,
        nuts3_ids=sk_nuts3,
        grid_resolution_m=float(v5_cfg.grid_resolution_m),
        boundaries=boundaries,
    )
    target_spec = v5.infer_channel_spec(training_df, v5_cfg, checkpoint=v5_ckpt)
    feature_columns = v5.select_feature_columns_v5(training_df, config=v5_cfg, checkpoint=v5_ckpt, target_spec=target_spec)
    v5_ckpt, v5_model = fusion.load_v5_model(
        config.v5_checkpoint,
        feature_count=len(feature_columns),
        channel_count=len(target_spec.categories),
        device=device,
    )
    v5_cfg = fusion.checkpoint_config(v5_ckpt, v5.LocationMassFieldConfig)
    v5_out = fusion.infer_v5_on_region(region, training_df, checkpoint=v5_ckpt, model=v5_model, config=v5_cfg, device=device)

    v3c_ckpt = fusion.load_checkpoint_only(config.v3c_checkpoint, device=device)
    v3c_feature_columns = tuple(str(v) for v in v3c_ckpt.get("feature_columns", []))
    if not v3c_feature_columns:
        v3c_feature_columns = tuple(
            c
            for c in training_df.columns
            if c not in set(fusion.v3b.FORBIDDEN_FEATURE_COLUMNS) and pd.api.types.is_numeric_dtype(training_df[c])
        )
    v3c_ckpt, v3c_model = fusion.load_v3c_model(config.v3c_checkpoint, feature_count=len(v3c_feature_columns), device=device)
    v3c_cfg = fusion.checkpoint_config(v3c_ckpt, v3c.LocationBackboneConfig)
    profile_config = fusion.FusionConfig(
        training_table=config.training_table,
        nuts3_ids=sk_nuts3,
        v5_checkpoint=config.v5_checkpoint,
        v3c_checkpoint=config.v3c_checkpoint,
        v3c_decode_profile=config.v3c_decode_profile,
        v3c_sweep_results=config.v3c_sweep_results,
        v3c_profile_selection_metric=config.v3c_profile_selection_metric,
        output_dir=config.output_dir,
        calibration_source=config.calibration_source,
        allocation_mode=config.allocation_mode,
        tile_size_km=config.tile_size_km,
        allocation_smoothing_km=config.allocation_smoothing_km,
        point_allocation_fraction=config.point_allocation_fraction,
        v3c_score_power=config.v3c_score_power,
        v5_local_mass_power=config.v5_local_mass_power,
        bucket_prior_power=config.bucket_prior_power,
        bucket_prior_stat=config.bucket_prior_stat,
    )
    selected_profile = fusion.choose_v3c_profile(profile_config)
    selected_profile["params_by_bucket"] = fusion.normalize_params_by_bucket(selected_profile.get("params_by_bucket") or {})
    fusion.write_selected_profile(config.output_dir / "selected_v3c_decode_profile.json", selected_profile)
    v3c_cfg = fusion.apply_v3c_profile(v3c_cfg, selected_profile)
    v3c_out = fusion.infer_v3c_on_region(region, training_df, checkpoint=v3c_ckpt, model=v3c_model, config=v3c_cfg, device=device)
    v3c_candidates = fusion.decode_v3c_candidates(v3c_out["stitched"], region=region, config=v3c_cfg, profile=selected_profile)

    priors = fusion.compute_bucket_channel_priors(
        training_df,
        target_spec=target_spec,
        bucket_edges=v3c_cfg.bucket_count_edges,
        selected_nuts3_ids=(),
        stat=config.bucket_prior_stat,
    )
    per_channel_factor, global_factor, calibration_note = fusion.calibration_from_reference(
        pred_mass=v5_out["pred_mass"],
        true_mass=None,
        calibration_source=config.calibration_source,
    )
    v5_mass_variant = fusion.apply_variant(
        v5_out["pred_mass"],
        variant=config.prediction_variant,
        per_channel=per_channel_factor,
        global_factor=global_factor,
    )
    hybrid_points, hybrid_residual, hybrid_point_raster, hybrid_combined = fusion.build_hybrid(
        v3c_candidates,
        v5_mass=v5_mass_variant,
        priors=priors,
        channel_names=target_spec.categories,
        region=region,
        allocation_mode=config.allocation_mode,
        tile_size_km=config.tile_size_km,
        allocation_smoothing_km=config.allocation_smoothing_km,
        point_allocation_fraction=config.point_allocation_fraction,
        v3c_score_power=config.v3c_score_power,
        v5_local_mass_power=config.v5_local_mass_power,
        bucket_prior_power=config.bucket_prior_power,
    )
    hybrid_points.to_parquet(config.output_dir / f"slovakia_hybrid_points__{config.prediction_variant}.parquet", index=False)
    np.savez_compressed(
        config.output_dir / f"slovakia_hybrid_rasters__{config.prediction_variant}.npz",
        residual=hybrid_residual.astype(np.float32),
        point_raster=hybrid_point_raster.astype(np.float32),
        combined=hybrid_combined.astype(np.float32),
    )

    point_long = hybrid_points_to_long(hybrid_points, tuple(target_spec.categories), min_mass=config.min_pseudo_mass)
    residual_long = residual_raster_to_long(hybrid_residual, region, tuple(target_spec.categories), min_mass=config.min_pseudo_mass)
    sk_farms = pd.concat([point_long, residual_long], ignore_index=True)
    validate_projected_3035_coordinates(sk_farms, label="Slovakia hybrid farm table")
    metadata = {
        "sk_nuts3_ids": list(sk_nuts3),
        "sk_grid_shape": [int(region.topology.n_rows), int(region.topology.n_cols)],
        "sk_cells": int(len(region.subset_df)),
        "sk_v3c_candidates": int(len(v3c_candidates)),
        "sk_hybrid_point_rows": int(len(point_long)),
        "sk_residual_rows": int(len(residual_long)),
        "calibration_note": calibration_note,
        "channel_names": list(target_spec.categories),
    }
    return sk_farms, metadata


def hybrid_points_to_long(points: pd.DataFrame, channel_names: tuple[str, ...], *, min_mass: float) -> pd.DataFrame:
    rows = []
    if points.empty:
        return pd.DataFrame(columns=["farm_key", "x_3035", "y_3035", "country_code", "herd_type_name", "animal_count", "source"])
    for channel in channel_names:
        herd_type = CHANNEL_TO_HERD_TYPE.get(channel)
        if herd_type is None:
            continue
        values = pd.to_numeric(points[channel], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        mask = np.isfinite(values) & (values > float(min_mass))
        if not bool(mask.any()):
            continue
        subset = points.loc[mask, ["candidate_id", "x_3035", "y_3035"]].copy()
        subset["farm_key"] = "SK_hybrid_point_" + subset["candidate_id"].astype(str)
        subset["country_code"] = "SK"
        subset["herd_type_name"] = herd_type
        subset["animal_count"] = values[mask]
        subset["source"] = "sk_hybrid_point"
        rows.append(subset[["farm_key", "x_3035", "y_3035", "country_code", "herd_type_name", "animal_count", "source"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["farm_key", "x_3035", "y_3035", "country_code", "herd_type_name", "animal_count", "source"])


def residual_raster_to_long(
    residual: np.ndarray,
    region: fusion.RegionData,
    channel_names: tuple[str, ...],
    *,
    min_mass: float,
) -> pd.DataFrame:
    rows = []
    cell_lookup = region.cell_frame.drop_duplicates(subset=["row", "col"])[["row", "col", "x_3035", "y_3035"]]
    for idx, channel in enumerate(channel_names):
        herd_type = CHANNEL_TO_HERD_TYPE.get(channel)
        if herd_type is None:
            continue
        vals = residual[idx, region.rows, region.cols].astype(float)
        mask = np.isfinite(vals) & (vals > float(min_mass))
        if not bool(mask.any()):
            continue
        subset = cell_lookup.loc[mask, ["row", "col", "x_3035", "y_3035"]].copy()
        subset["farm_key"] = "SK_hybrid_residual_" + subset["row"].astype(str) + "_" + subset["col"].astype(str)
        subset["country_code"] = "SK"
        subset["herd_type_name"] = herd_type
        subset["animal_count"] = vals[mask]
        subset["source"] = "sk_hybrid_residual"
        rows.append(subset[["farm_key", "x_3035", "y_3035", "country_code", "herd_type_name", "animal_count", "source"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["farm_key", "x_3035", "y_3035", "country_code", "herd_type_name", "animal_count", "source"])


def load_observed_hu_at() -> tuple[pd.DataFrame, pd.DataFrame]:
    LOGGER.info("Loading observed Hungary and Austria herd records")
    herds = load_local_herd_records(PipelineConfig())
    observed = herds[herds["country_code"].isin(("HU", "AT"))].copy()
    observed["herd_type_name"] = observed["herd_type_name"].astype(str)
    excluded = observed[~observed["herd_type_name"].isin(HERD_PARAMS)].copy()
    observed = observed[observed["herd_type_name"].isin(HERD_PARAMS)].copy()
    observed["animal_count"] = pd.to_numeric(observed["herd_size"], errors="coerce").fillna(0.0).clip(lower=0.0)
    observed = observed[observed["animal_count"] > 0].copy()
    observed["farm_key"] = observed["country_code"].astype(str) + "_farm_" + observed["farm_id"].astype("Int64").astype(str)
    observed["source"] = "observed_farm_record"
    observed = observed[["farm_key", "x_3035", "y_3035", "country_code", "herd_type_name", "animal_count", "source"]].reset_index(drop=True)
    validate_projected_3035_coordinates(observed, label="Observed HU/AT farm table")
    return observed, excluded


def compute_farm_indices(long_farms: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    farms = long_farms.copy()
    farms = farms[farms["herd_type_name"].isin(HERD_PARAMS)].copy()
    farms["animal_count"] = pd.to_numeric(farms["animal_count"], errors="coerce").fillna(0.0).clip(lower=0.0)
    farms = farms[farms["animal_count"] > 0].copy()
    if farms.empty:
        raise RuntimeError("No valid farm/herd rows remain after filtering to supported herd types")
    params = pd.DataFrame.from_dict(HERD_PARAMS, orient="index").rename_axis("herd_type_name").reset_index()
    farms = farms.merge(params, on="herd_type_name", how="left", validate="many_to_one")
    farms["T0_component"] = farms["inf_weight"] * np.power(farms["animal_count"], farms["inf_power"])
    farms["S0_component"] = farms["susc_weight"] * np.power(farms["animal_count"], farms["susc_power"])
    grouped = farms.groupby(["farm_key", "country_code", "source"], as_index=False).agg(
        x_3035=("x_3035", "mean"),
        y_3035=("y_3035", "mean"),
        T0=("T0_component", "sum"),
        S0=("S0_component", "sum"),
        animal_count_total=("animal_count", "sum"),
    )
    mean_t0 = float(grouped["T0"].mean())
    mean_s0 = float(grouped["S0"].mean())
    if not np.isfinite(mean_t0) or mean_t0 <= 0 or not np.isfinite(mean_s0) or mean_s0 <= 0:
        raise RuntimeError("Invalid global T0/S0 means; cannot normalize risk indices")
    grouped["T"] = grouped["T0"] / mean_t0
    grouped["S"] = grouped["S0"] / mean_s0
    if not np.isfinite(grouped[["T0", "S0", "T", "S"]].to_numpy(dtype=float)).all():
        raise RuntimeError("Farm risk indices contain NaN or inf values")
    return farms, grouped


def grid_from_boundaries(boundaries: gpd.GeoDataFrame, *, resolution_m: float, sigma_km: float) -> tuple[Affine, tuple[int, int], tuple[float, float, float, float]]:
    minx, miny, maxx, maxy = boundaries.total_bounds
    pad = max(float(resolution_m), 4.0 * float(sigma_km) * 1000.0)
    minx -= pad
    miny -= pad
    maxx += pad
    maxy += pad
    n_cols = int(math.ceil((maxx - minx) / float(resolution_m)))
    n_rows = int(math.ceil((maxy - miny) / float(resolution_m)))
    maxx = minx + n_cols * float(resolution_m)
    miny = maxy - n_rows * float(resolution_m)
    transform = Affine.translation(minx, maxy) * Affine.scale(float(resolution_m), -float(resolution_m))
    # imshow extent order is (left, right, bottom, top)
    return transform, (n_rows, n_cols), (minx, maxx, miny, maxy)


def rasterize_country_masks(boundaries: gpd.GeoDataFrame, *, transform: Affine, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    masks = {}
    for country, sub in boundaries.groupby("CNTR_CODE"):
        arr = rasterio.features.rasterize(
            [(geom, 1) for geom in sub.geometry if geom is not None and not geom.is_empty],
            out_shape=shape,
            transform=transform,
            fill=0,
            dtype="uint8",
            all_touched=True,
        ).astype(bool)
        masks[str(country)] = arr
    return masks


def rasterize_farm_values(farms: pd.DataFrame, *, transform: Affine, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    validate_projected_3035_coordinates(farms, label="Farm rasterization input")
    t_raster = np.zeros(shape, dtype=np.float32)
    s_raster = np.zeros(shape, dtype=np.float32)
    inv = ~transform
    cols, rows = inv * (farms["x_3035"].to_numpy(dtype=float), farms["y_3035"].to_numpy(dtype=float))
    rr = np.floor(rows).astype(np.int64)
    cc = np.floor(cols).astype(np.int64)
    valid = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
    np.add.at(t_raster, (rr[valid], cc[valid]), farms["T"].to_numpy(dtype=np.float32)[valid])
    np.add.at(s_raster, (rr[valid], cc[valid]), farms["S"].to_numpy(dtype=np.float32)[valid])
    return t_raster, s_raster


def gaussian_field(values: np.ndarray, *, sigma_km: float, resolution_m: float) -> np.ndarray:
    sigma_cells = float(sigma_km) * 1000.0 / float(resolution_m)
    if sigma_cells <= 0:
        return values.astype(np.float32, copy=True)
    smoothed = ndimage.gaussian_filter(values.astype(np.float32), sigma=sigma_cells, mode="constant", cval=0.0)
    kernel_mass = 2.0 * math.pi * sigma_cells * sigma_cells
    return (smoothed * kernel_mass).astype(np.float32, copy=False)


def gaussian_mass_field_within_mask(
    values: np.ndarray,
    *,
    valid_mask: np.ndarray,
    sigma_km: float,
    resolution_m: float,
) -> np.ndarray:
    sigma_cells = float(sigma_km) * 1000.0 / float(resolution_m)
    masked_values = np.where(valid_mask, np.nan_to_num(values, nan=0.0), 0.0).astype(np.float32, copy=False)
    if sigma_cells <= 0:
        out = np.zeros_like(masked_values, dtype=np.float32)
        out[valid_mask] = masked_values[valid_mask]
        return out
    smoothed = ndimage.gaussian_filter(masked_values, sigma=sigma_cells, mode="constant", cval=0.0)
    kernel_mass = 2.0 * math.pi * sigma_cells * sigma_cells
    out = (smoothed * kernel_mass).astype(np.float32, copy=False)
    out[~valid_mask] = 0.0
    return out


def phi_sigmoid(field: np.ndarray) -> np.ndarray:
    clipped = np.clip(field.astype(np.float32, copy=False), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32, copy=False)


def gaussian_field_within_mask(
    values: np.ndarray,
    *,
    valid_mask: np.ndarray,
    sigma_km: float,
    resolution_m: float,
) -> np.ndarray:
    sigma_cells = float(sigma_km) * 1000.0 / float(resolution_m)
    masked_values = np.where(valid_mask, np.nan_to_num(values, nan=0.0), 0.0).astype(np.float32, copy=False)
    if sigma_cells <= 0:
        out = np.zeros_like(masked_values, dtype=np.float32)
        out[valid_mask] = masked_values[valid_mask]
        return out
    num = ndimage.gaussian_filter(masked_values, sigma=sigma_cells, mode="constant", cval=0.0)
    den = ndimage.gaussian_filter(valid_mask.astype(np.float32), sigma=sigma_cells, mode="constant", cval=0.0)
    out = np.divide(num, np.maximum(den, EPS), out=np.zeros_like(num), where=den > EPS)
    out[~valid_mask] = 0.0
    return out.astype(np.float32, copy=False)


def mask_outside_union(field: np.ndarray, country_masks: dict[str, np.ndarray]) -> np.ndarray:
    union = np.zeros_like(field, dtype=bool)
    for mask in country_masks.values():
        union |= mask
    out = field.astype(np.float32, copy=True)
    out[~union] = np.nan
    return out


def normalize_by_country(
    field: np.ndarray,
    country_masks: dict[str, np.ndarray],
    *,
    use_quantiles: bool = False,
    lower_quantile: float = 1.0,
    upper_quantile: float = 99.0,
    prefer_positive: bool = False,
) -> np.ndarray:
    out = np.full_like(field, np.nan, dtype=np.float32)
    for country, mask in country_masks.items():
        values = field[mask]
        values = values[np.isfinite(values)]
        if len(values) == 0:
            continue
        scale_values = values
        if prefer_positive:
            positive = values[values > 0]
            if len(positive) >= 2:
                scale_values = positive
        if use_quantiles and len(scale_values) >= 2:
            lo = float(np.nanpercentile(scale_values, lower_quantile))
            hi = float(np.nanpercentile(scale_values, upper_quantile))
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo = float(np.min(scale_values))
                hi = float(np.max(scale_values))
        else:
            lo = float(np.min(scale_values))
            hi = float(np.max(scale_values))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            out[mask] = 0.0
        else:
            scaled = (field[mask] - lo) / (hi - lo)
            out[mask] = np.clip(scaled, 0.0, 1.0)
    finite = out[np.isfinite(out)]
    if len(finite) and (float(finite.min()) < -1e-6 or float(finite.max()) > 1.0 + 1e-6):
        raise RuntimeError("Country-normalized field is outside [0, 1]")
    return out


def smooth_normalized_by_country(
    field: np.ndarray,
    country_masks: dict[str, np.ndarray],
    *,
    sigma_km: float,
    resolution_m: float,
) -> np.ndarray:
    out = np.full_like(field, np.nan, dtype=np.float32)
    for mask in country_masks.values():
        smoothed = gaussian_field_within_mask(field, valid_mask=mask, sigma_km=sigma_km, resolution_m=resolution_m)
        out[mask] = smoothed[mask]
    return out


def build_country_normalized_visual_fields(
    t_seed: np.ndarray,
    s_seed: np.ndarray,
    country_masks: dict[str, np.ndarray],
    *,
    sigma_km: float,
    resolution_m: float,
) -> dict[str, np.ndarray]:
    t_seed_masked = mask_outside_union(t_seed, country_masks)
    s_seed_masked = mask_outside_union(s_seed, country_masks)
    # First-stage normalization on seed rasters before smoothing guarantees
    # no country can dominate neighboring countries via scale.
    t_seed_normalized = normalize_by_country(t_seed_masked, country_masks)
    s_seed_normalized = normalize_by_country(s_seed_masked, country_masks)
    t_smoothed = smooth_normalized_by_country(
        t_seed_normalized,
        country_masks,
        sigma_km=sigma_km,
        resolution_m=resolution_m,
    )
    s_smoothed = smooth_normalized_by_country(
        s_seed_normalized,
        country_masks,
        sigma_km=sigma_km,
        resolution_m=resolution_m,
    )
    # Second-stage normalization restores per-country visual contrast after
    # smoothing attenuation (important for HU/AT vs SK display balance).
    t_field = normalize_by_country(
        t_smoothed,
        country_masks,
        use_quantiles=True,
        lower_quantile=1.0,
        upper_quantile=99.0,
        prefer_positive=True,
    )
    s_field = normalize_by_country(
        s_smoothed,
        country_masks,
        use_quantiles=True,
        lower_quantile=1.0,
        upper_quantile=99.0,
        prefer_positive=True,
    )
    r_raw = (np.nan_to_num(t_field, nan=0.0) * np.nan_to_num(s_field, nan=0.0)).astype(np.float32, copy=False)
    r_field = normalize_by_country(
        mask_outside_union(r_raw, country_masks),
        country_masks,
        use_quantiles=True,
        lower_quantile=1.0,
        upper_quantile=99.0,
        prefer_positive=True,
    )
    r_field = mask_outside_union(r_field, country_masks)
    return {"T": t_field, "S": s_field, "R": r_field}


def build_country_normalized_visual_fields_from_farms(
    farm_indices: pd.DataFrame,
    *,
    transform: Affine,
    shape: tuple[int, int],
    country_masks: dict[str, np.ndarray],
    sigma_km: float,
    resolution_m: float,
) -> dict[str, np.ndarray]:
    """Build visualization-only fields from per-country seeds to avoid border contamination."""
    out = {
        "T": np.full(shape, np.nan, dtype=np.float32),
        "S": np.full(shape, np.nan, dtype=np.float32),
        "R": np.full(shape, np.nan, dtype=np.float32),
    }
    for country, mask in country_masks.items():
        subset = farm_indices[farm_indices["country_code"].astype(str) == str(country)].copy()
        if subset.empty:
            continue
        t_seed, s_seed = rasterize_farm_values(subset, transform=transform, shape=shape)
        fields = build_country_normalized_visual_fields(
            t_seed,
            s_seed,
            {str(country): mask},
            sigma_km=sigma_km,
            resolution_m=resolution_m,
        )
        for key in ("T", "S", "R"):
            out[key][mask] = fields[key][mask]
    return out


def display_array(field: np.ndarray, *, log_scale: bool) -> np.ndarray:
    data = field.astype(np.float32, copy=True)
    if log_scale:
        data = np.log1p(np.maximum(data, 0.0))
    return data


def crop_field_to_finite_extent(
    field: np.ndarray,
    extent: tuple[float, float, float, float],
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    finite_mask = np.isfinite(field)
    if not finite_mask.any():
        return field, extent
    rows, cols = np.where(finite_mask)
    row0 = int(rows.min())
    row1 = int(rows.max()) + 1
    col0 = int(cols.min())
    col1 = int(cols.max()) + 1
    cropped = field[row0:row1, col0:col1]

    minx, maxx, miny, maxy = extent
    n_rows, n_cols = field.shape
    x_res = (maxx - minx) / float(n_cols)
    y_res = (maxy - miny) / float(n_rows)
    cropped_extent = (
        minx + col0 * x_res,
        minx + col1 * x_res,
        maxy - row1 * y_res,
        maxy - row0 * y_res,
    )
    return cropped, cropped_extent


def plot_three_panel(
    path: Path,
    fields: dict[str, np.ndarray],
    *,
    boundaries: gpd.GeoDataFrame,
    extent: tuple[float, float, float, float],
    title: str,
    subtitle: str,
    percentile_clip: float,
    log_scale: bool,
) -> None:
    panel_defs = [
        ("T", "$T$ fertőzőképesség"),
        ("S", "$S$ fogékonyság"),
        ("R", "$R$ kokázat"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    for ax, (key, panel_title) in zip(axes, panel_defs, strict=True):
        data = display_array(fields[key], log_scale=log_scale)
        data, data_extent = crop_field_to_finite_extent(data, extent)
        finite = data[np.isfinite(data)]
        vmax = float(np.nanpercentile(finite, percentile_clip)) if len(finite) else 1.0
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = None
        im = ax.imshow(data, extent=data_extent, origin="upper", cmap="turbo", vmin=0.0, vmax=vmax)
        boundaries.boundary.plot(ax=ax, color="white", linewidth=1.2, alpha=0.98, zorder=5)
        ax.set_title(panel_title, fontsize=14)
        ax.set_aspect("equal")
        ax.axis("off")
        # fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    # fig.suptitle(f"{title}\n{subtitle}", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=360)
    plt.close(fig)


def plot_points_overlay(
    path: Path,
    risk_field: np.ndarray,
    farms: pd.DataFrame,
    *,
    boundaries: gpd.GeoDataFrame,
    extent: tuple[float, float, float, float],
    percentile_clip: float,
) -> None:
    data = display_array(risk_field, log_scale=True)
    data, data_extent = crop_field_to_finite_extent(data, extent)
    finite = data[np.isfinite(data)]
    vmax = float(np.nanpercentile(finite, percentile_clip)) if len(finite) else None
    fig, ax = plt.subplots(figsize=(9, 8), constrained_layout=True)
    ax.imshow(data, extent=data_extent, origin="upper", cmap="turbo", vmin=0.0, vmax=vmax)
    sample = farms.sample(min(len(farms), 20_000), random_state=42) if len(farms) > 20_000 else farms
    ax.scatter(sample["x_3035"], sample["y_3035"], s=1.0, c="cyan", alpha=0.12, linewidths=0)
    boundaries.boundary.plot(ax=ax, color="white", linewidth=1.2, alpha=0.98, zorder=5)
    ax.set_title("R(v) risk field with farm/pseudo-farm points")
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path, dpi=240)
    plt.close(fig)


def write_summaries(
    output_dir: Path,
    long_farms: pd.DataFrame,
    farm_indices: pd.DataFrame,
    excluded: pd.DataFrame,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    farms_by_country = farm_indices.groupby("country_code").size().rename("farms").reset_index()
    rows_by_country = long_farms.groupby("country_code").size().rename("herd_rows").reset_index()
    herd_counts = long_farms.groupby(["country_code", "herd_type_name"]).size().rename("rows").reset_index()
    totals = long_farms.groupby(["country_code", "herd_type_name"])["animal_count"].sum().reset_index()
    stats = farm_indices[["T0", "S0", "T", "S"]].describe().reset_index()
    farms_by_country.to_csv(output_dir / "farms_by_country.csv", index=False)
    rows_by_country.to_csv(output_dir / "herd_rows_by_country.csv", index=False)
    herd_counts.to_csv(output_dir / "farms_by_herd_type.csv", index=False)
    totals.to_csv(output_dir / "animal_counts_by_country_herd_type.csv", index=False)
    stats.to_csv(output_dir / "risk_index_descriptive_stats.csv", index=False)
    if not excluded.empty:
        excluded.groupby(["country_code", "herd_type_name"]).size().rename("rows").reset_index().to_csv(output_dir / "excluded_herd_types.csv", index=False)
    summary = {
        **metadata,
        "combined_herd_rows": int(len(long_farms)),
        "combined_farms": int(len(farm_indices)),
        "farms_by_country": dict(zip(farms_by_country["country_code"], farms_by_country["farms"], strict=False)),
        "sources_by_country": long_farms.groupby(["country_code", "source"]).size().rename("rows").reset_index().to_dict(orient="records"),
        "excluded_herd_rows": int(len(excluded)),
        "T0_mean": float(farm_indices["T0"].mean()),
        "S0_mean": float(farm_indices["S0"].mean()),
        "T_mean_after_normalization": float(farm_indices["T"].mean()),
        "S_mean_after_normalization": float(farm_indices["S"].mean()),
        "method_confirmation": "Slovakia uses predicted hybrid values; Hungary and Austria use observed herd records.",
    }
    (output_dir / "summary.json").write_text(json.dumps(as_jsonable(summary), indent=2, sort_keys=True), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--training-table", type=Path, default=DEFAULT_TRAINING_TABLE)
    parser.add_argument("--slovakia-table", type=Path, default=DEFAULT_SLOVAKIA_TABLE)
    parser.add_argument("--nuts3-boundaries", type=Path, default=DEFAULT_BOUNDARIES)
    parser.add_argument("--v5-checkpoint", type=Path, default=DEFAULT_V5_CHECKPOINT)
    parser.add_argument("--v3c-checkpoint", type=Path, default=DEFAULT_V3C_CHECKPOINT)
    parser.add_argument("--v3c-decode-profile", type=Path, default=None)
    parser.add_argument("--v3c-sweep-results", type=Path, default=DEFAULT_V3C_SWEEP_RESULTS)
    parser.add_argument("--v3c-profile-selection-metric", default="weighted_f1_2000m")
    parser.add_argument("--variant", choices=("hybrid_v3c_v5",), default="hybrid_v3c_v5")
    parser.add_argument("--prediction-variant", choices=("raw", "global_calibrated", "per_channel_calibrated"), default="raw")
    parser.add_argument("--calibration-source", choices=("none",), default="none")
    parser.add_argument("--allocation-mode", choices=("nuts3", "tile"), default="nuts3")
    parser.add_argument("--tile-size-km", type=float, default=20.0)
    parser.add_argument("--allocation-smoothing-km", type=float, default=5.0)
    parser.add_argument("--point-allocation-fraction", type=float, default=0.85)
    parser.add_argument("--v3c-score-power", type=float, default=.5)
    parser.add_argument("--v5-local-mass-power", type=float, default=1.5)
    parser.add_argument("--bucket-prior-power", type=float, default=1.0)
    parser.add_argument("--bucket-prior-stat", choices=("hybrid_default", "median", "mean", "trimmed_mean", "p75"), default="hybrid_default")
    parser.add_argument("--sigma-km", type=float, default=6.0)
    parser.add_argument("--grid-resolution-m", type=float, default=400.0)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--percentile-clip", type=float, default=99.5)
    parser.add_argument("--log-raw-plots", action="store_true")
    parser.add_argument("--min-pseudo-mass", type=float, default=1e-6)
    parser.add_argument("--no-save-farm-table", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> RiskMapConfig:
    return RiskMapConfig(
        output_dir=args.output_dir,
        training_table=args.training_table,
        slovakia_table=args.slovakia_table,
        nuts3_boundaries=args.nuts3_boundaries,
        v5_checkpoint=args.v5_checkpoint,
        v3c_checkpoint=args.v3c_checkpoint,
        v3c_decode_profile=args.v3c_decode_profile,
        v3c_sweep_results=args.v3c_sweep_results,
        v3c_profile_selection_metric=args.v3c_profile_selection_metric,
        variant=args.variant,
        prediction_variant=args.prediction_variant,
        calibration_source=args.calibration_source,
        allocation_mode=args.allocation_mode,
        tile_size_km=args.tile_size_km,
        allocation_smoothing_km=args.allocation_smoothing_km,
        point_allocation_fraction=args.point_allocation_fraction,
        v3c_score_power=args.v3c_score_power,
        v5_local_mass_power=args.v5_local_mass_power,
        bucket_prior_power=args.bucket_prior_power,
        bucket_prior_stat=args.bucket_prior_stat,
        sigma_km=args.sigma_km,
        grid_resolution_m=args.grid_resolution_m,
        device=args.device,
        percentile_clip=args.percentile_clip,
        log_raw_plots=args.log_raw_plots,
        min_pseudo_mass=args.min_pseudo_mass,
        save_farm_table=not args.no_save_farm_table,
    )


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    config = config_from_args(build_parser().parse_args(argv))
    config.output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = config.output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "run_config.json").write_text(json.dumps(as_jsonable(asdict(config)), indent=2, sort_keys=True), encoding="utf-8")

    sk_farms, sk_metadata = infer_slovakia_hybrid(config)
    observed_farms, excluded = load_observed_hu_at()
    long_farms = pd.concat([sk_farms, observed_farms], ignore_index=True)
    if config.save_farm_table:
        long_farms.to_parquet(config.output_dir / "combined_farm_herd_table.parquet", index=False)

    component_rows, farm_indices = compute_farm_indices(long_farms)
    farm_indices.to_parquet(config.output_dir / "combined_farm_risk_indices.parquet", index=False)
    component_rows.to_parquet(config.output_dir / "combined_farm_herd_components.parquet", index=False)

    boundaries = load_country_boundaries(config.nuts3_boundaries)
    transform, shape, extent = grid_from_boundaries(boundaries, resolution_m=config.grid_resolution_m, sigma_km=config.sigma_km)
    country_masks = rasterize_country_masks(boundaries, transform=transform, shape=shape)
    # Seed rasters (for export/diagnostics and for the visualization-only
    # normalized fields).
    t_seed, s_seed = rasterize_farm_values(farm_indices, transform=transform, shape=shape)

    # Compute *per-country* smoothed fields, then mosaic. This ensures:
    #  - smoothing cannot cross borders
    #  - Slovakia pseudo-farms cannot influence HU/AT via smoothing
    union_mask = np.zeros(shape, dtype=bool)
    for mask in country_masks.values():
        union_mask |= mask

    t_field = np.full(shape, np.nan, dtype=np.float32)
    s_field = np.full(shape, np.nan, dtype=np.float32)
    r_field = np.full(shape, np.nan, dtype=np.float32)
    for country, mask in country_masks.items():
        subset = farm_indices[farm_indices["country_code"].astype(str) == str(country)].copy()
        if subset.empty:
            continue
        t_c_seed, s_c_seed = rasterize_farm_values(subset, transform=transform, shape=shape)
        t_c_mass = gaussian_mass_field_within_mask(t_c_seed, valid_mask=mask, sigma_km=config.sigma_km, resolution_m=config.grid_resolution_m)
        s_c_mass = gaussian_mass_field_within_mask(s_c_seed, valid_mask=mask, sigma_km=config.sigma_km, resolution_m=config.grid_resolution_m)
        t_c = phi_sigmoid(t_c_mass)
        s_c = phi_sigmoid(s_c_mass)
        t_c[~mask] = 0.0
        s_c[~mask] = 0.0
        r_c = (t_c * s_c).astype(np.float32, copy=False)
        t_field[mask] = t_c[mask]
        s_field[mask] = s_c[mask]
        r_field[mask] = r_c[mask]

    for name, arr in {"T": t_field, "S": s_field, "R": r_field}.items():
        if not np.isfinite(arr[union_mask]).all():
            raise RuntimeError(f"{name} field contains NaN or inf inside the country union")

    raw_fields = {
        "T": mask_outside_union(t_field, country_masks),
        "S": mask_outside_union(s_field, country_masks),
        "R": mask_outside_union(r_field, country_masks),
    }
    normalized_fields = build_country_normalized_visual_fields_from_farms(
        farm_indices,
        transform=transform,
        shape=shape,
        country_masks=country_masks,
        sigma_km=config.sigma_km,
        resolution_m=config.grid_resolution_m,
    )
    np.savez_compressed(
        config.output_dir / "risk_fields.npz",
        T=t_field.astype(np.float32),
        S=s_field.astype(np.float32),
        R=r_field.astype(np.float32),
        T_seed=t_seed.astype(np.float32),
        S_seed=s_seed.astype(np.float32),
        T_masked=raw_fields["T"].astype(np.float32),
        S_masked=raw_fields["S"].astype(np.float32),
        R_masked=raw_fields["R"].astype(np.float32),
        T_country_normalized=normalized_fields["T"].astype(np.float32),
        S_country_normalized=normalized_fields["S"].astype(np.float32),
        R_country_normalized=normalized_fields["R"].astype(np.float32),
    )

    subtitle = f"sigma={config.sigma_km:g} km, grid={config.grid_resolution_m:g} m"
    plot_three_panel(
        plots_dir / "risk_fields_raw_common_scale.png",
        raw_fields,
        boundaries=boundaries,
        extent=extent,
        title="Raw/common-scale FMD risk-map fields",
        subtitle=subtitle,
        percentile_clip=config.percentile_clip,
        log_scale=config.log_raw_plots,
    )
    plot_three_panel(
        plots_dir / "risk_fields_country_normalized.png",
        normalized_fields,
        boundaries=boundaries,
        extent=extent,
        title="Per-country normalized FMD risk-map fields",
        subtitle=f"{subtitle}; each country normalized pre/post within-country smoothing for visualization only",
        percentile_clip=100.0,
        log_scale=False,
    )
    plot_points_overlay(
        plots_dir / "risk_field_with_farm_points.png",
        raw_fields["R"],
        farm_indices,
        boundaries=boundaries,
        extent=extent,
        percentile_clip=config.percentile_clip,
    )

    summary = write_summaries(config.output_dir, long_farms, farm_indices, excluded, sk_metadata)
    LOGGER.info("Farm/pseudo-farm counts by country: %s", summary["farms_by_country"])
    LOGGER.info("Slovakia uses predicted hybrid values; Hungary and Austria use observed farm values")
    print(json.dumps(as_jsonable(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
