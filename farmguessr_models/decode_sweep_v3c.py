"""Decode-only sweep harness for v3c checkpoints.

This evaluates decode policy variants on a fixed held-out fold without
training, resuming, or modifying model weights. Stitched neural inference is
run once, then bucket-specific decode settings are swept in memory.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from farmguessr_ml.benchmark import get_or_create_fold_assignments, load_training_table
from farmguessr_representation.torch_cnn_autoencoder_v5 import load_trusted_checkpoint, select_torch_device

from farmguessr_models import cnn_autoencode_backbone_spatial_v3c as v3c
from farmguessr_models.cnn_autoencode_backbone_spatial_v3c import (
    BUCKET_NAMES,
    N_BUCKETS,
    AutoencoderBackboneLocationModelV3C,
    LocationBackboneConfig,
    decode_bucket_candidates,
    model_kwargs_from_config,
    predict_validation_stitched_v3c,
    prepare_fold_data,
    save_bucket_artifacts,
)

LOGGER = v3c.LOGGER
CONFIG_FIELD_NAMES = {f.name for f in fields(LocationBackboneConfig)}
EMPTY_PREDICTION_DISTANCE_PENALTY_M = 10_000.0

PATH_KEYS = {
    "training_table",
    "output_dir",
    "fold_assignment_path",
    "pretrained_checkpoint",
    "resume_from",
}
TUPLE_KEYS = {
    "top_n",
    "decoder_stage_channels",
    "selected_fold_ids",
    "validation_match_radii_m",
    "bucket_count_edges",
    "bucket_loss_weights",
    "bucket_metric_weights",
    "target_sigma_by_bucket_m",
    "supervision_radius_by_bucket_m",
    "decode_threshold_by_bucket",
    "decode_min_distance_by_bucket_cells",
    "decode_smoothing_sigma_by_bucket_cells",
    "decode_peak_window_by_bucket",
    "decode_local_support_window_by_bucket_cells",
}

DECODE_PARAM_FIELDS = (
    "decode_threshold_by_bucket",
    "decode_smoothing_sigma_by_bucket_cells",
    "decode_peak_window_by_bucket",
    "decode_min_distance_by_bucket_cells",
    "decode_local_support_window_by_bucket_cells",
)


def _to_config_value_dict(raw: dict[str, Any]) -> dict[str, Any]:
    values = {k: v for k, v in raw.items() if k in CONFIG_FIELD_NAMES}
    for key in PATH_KEYS:
        if key in values and values[key] not in (None, ""):
            values[key] = Path(values[key]).expanduser()
    for key in TUPLE_KEYS:
        if key in values and values[key] is not None:
            values[key] = tuple(values[key])
    return values


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_path(path: Path | None) -> str | None:
    if path is None:
        return None
    expanded = path.expanduser()
    try:
        return str(expanded.resolve())
    except FileNotFoundError:
        return str(expanded)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = load_trusted_checkpoint(path, map_location=device)
    if "model_state_dict" not in checkpoint:
        raise RuntimeError(f"Checkpoint missing model_state_dict: {path}")
    return checkpoint


def build_base_config(checkpoint: dict[str, Any], args: argparse.Namespace) -> LocationBackboneConfig:
    if checkpoint.get("config") is not None:
        config = LocationBackboneConfig(**_to_config_value_dict(dict(checkpoint["config"])))
    else:
        config = LocationBackboneConfig()

    config.training_table = args.training_table
    config.fold_assignment_path = args.fold_assignment_path
    config.output_dir = args.output_dir
    config.experiment_name = args.experiment_name
    config.selected_fold_ids = (int(args.selected_fold_id),)
    config.num_folds_to_run = 1
    config.rotating_holdout_enabled = False
    config.save_validation_artifacts = bool(args.save_best_artifacts)
    config.save_validation_predictions = False
    config.decode_count_adjust_enabled = bool(args.decode_count_adjust_enabled)
    config.decode_calibration_enabled = bool(args.decode_calibration_enabled)
    return apply_direct_overrides(config, args)


def replace_tuple_value(values: tuple[Any, ...], bucket_idx: int, new_value: Any) -> tuple[Any, ...]:
    updated = list(values)
    updated[int(bucket_idx)] = new_value
    return tuple(updated)


def config_from_values(values: dict[str, Any]) -> LocationBackboneConfig:
    return LocationBackboneConfig(**_to_config_value_dict(values))


def config_with_bucket_decode_params(
    base_config: LocationBackboneConfig,
    bucket_idx: int,
    params: dict[str, Any],
) -> LocationBackboneConfig:
    values = asdict(base_config)
    mapping = {
        "threshold": "decode_threshold_by_bucket",
        "smoothing": "decode_smoothing_sigma_by_bucket_cells",
        "peak_window": "decode_peak_window_by_bucket",
        "min_distance": "decode_min_distance_by_bucket_cells",
        "local_support_window": "decode_local_support_window_by_bucket_cells",
    }
    for short_name, field_name in mapping.items():
        if short_name in params and params[short_name] is not None:
            current = tuple(values[field_name])
            new_value = int(params[short_name]) if short_name in {"peak_window", "local_support_window"} else float(params[short_name])
            values[field_name] = replace_tuple_value(current, bucket_idx, new_value)
    if "decode_count_adjust_enabled" in params:
        values["decode_count_adjust_enabled"] = bool(params["decode_count_adjust_enabled"])
    if "decode_calibration_enabled" in params:
        values["decode_calibration_enabled"] = bool(params["decode_calibration_enabled"])
    return config_from_values(values)


def config_with_all_bucket_decode_params(
    base_config: LocationBackboneConfig,
    params_by_bucket: dict[int, dict[str, Any]],
) -> LocationBackboneConfig:
    config = base_config
    for b, params in params_by_bucket.items():
        config = config_with_bucket_decode_params(config, int(b), params)
    return config


def config_with_decode_params(base_config: LocationBackboneConfig, decode_params: dict[str, Any]) -> LocationBackboneConfig:
    values = asdict(base_config)
    for field_name in DECODE_PARAM_FIELDS:
        if field_name in decode_params:
            values[field_name] = tuple(decode_params[field_name])
    for short_name, field_name in (
        ("threshold", "decode_threshold_by_bucket"),
        ("smoothing", "decode_smoothing_sigma_by_bucket_cells"),
        ("peak_window", "decode_peak_window_by_bucket"),
        ("min_distance", "decode_min_distance_by_bucket_cells"),
        ("local_support_window", "decode_local_support_window_by_bucket_cells"),
    ):
        by_bucket = []
        found = False
        for name in BUCKET_NAMES:
            key = f"{short_name}_{name}"
            if key in decode_params and decode_params[key] is not None:
                found = True
                value = decode_params[key]
            else:
                value = values[field_name][len(by_bucket)]
            by_bucket.append(int(value) if short_name in {"peak_window", "local_support_window"} else float(value))
        if found:
            values[field_name] = tuple(by_bucket)
    if "decode_count_adjust_enabled" in decode_params:
        values["decode_count_adjust_enabled"] = bool(decode_params["decode_count_adjust_enabled"])
    if "decode_calibration_enabled" in decode_params:
        values["decode_calibration_enabled"] = bool(decode_params["decode_calibration_enabled"])
    return config_from_values(values)


def apply_direct_overrides(config: LocationBackboneConfig, args: argparse.Namespace) -> LocationBackboneConfig:
    params: dict[str, Any] = {}
    for name in BUCKET_NAMES:
        for short in ("threshold", "smoothing", "min_distance", "peak_window", "local_support_window"):
            arg_name = f"{name}_{short}"
            value = getattr(args, arg_name, None)
            if value is not None:
                params[f"{short}_{name}"] = value
    return config_with_decode_params(config, params)


def decode_params_from_config(config: LocationBackboneConfig) -> dict[str, Any]:
    out: dict[str, Any] = {
        "decode_count_adjust_enabled": bool(config.decode_count_adjust_enabled),
        "decode_calibration_enabled": bool(config.decode_calibration_enabled),
    }
    sources = {
        "threshold": config.decode_threshold_by_bucket,
        "smoothing": config.decode_smoothing_sigma_by_bucket_cells,
        "peak_window": config.decode_peak_window_by_bucket,
        "min_distance": config.decode_min_distance_by_bucket_cells,
        "local_support_window": config.decode_local_support_window_by_bucket_cells,
    }
    for short, values in sources.items():
        for b, name in enumerate(BUCKET_NAMES):
            out[f"{short}_{name}"] = values[b]
    return out


def row_config_columns(config: LocationBackboneConfig) -> dict[str, Any]:
    return decode_params_from_config(config)


def slim_prepared_for_decode(prepared: v3c.FoldPreparedDataV3C) -> v3c.FoldPreparedDataV3C:
    """Drop training/inference arrays that are not needed after stitching."""
    empty_df = pd.DataFrame()
    empty_f32 = np.zeros((0, 0), dtype=np.float32)
    empty_i32 = np.zeros((0,), dtype=np.int32)
    return v3c.FoldPreparedDataV3C(
        fold_id=prepared.fold_id,
        masks=None,
        topology=prepared.topology,
        train=empty_df,
        validation=empty_df,
        normalizer=None,
        train_features=empty_f32,
        validation_features=empty_f32,
        all_features=empty_f32,
        train_rows=empty_i32,
        train_cols=empty_i32,
        validation_rows=empty_i32,
        validation_cols=empty_i32,
        valid_mask=prepared.valid_mask,
        train_sites_by_bucket={idx: np.zeros((0, 4), dtype=np.float32) for idx in range(N_BUCKETS)},
        validation_sites_by_bucket=prepared.validation_sites_by_bucket,
        train_groups=None,
        center_weight=np.zeros((0, 0), dtype=np.float32),
    )


def quick_profile_grid() -> dict[str, dict[str, list[Any]]]:
    return {
        "small": {
            "threshold": [0.03, 0.04, 0.05, 0.06, 0.08],
            "smoothing": [0.4, 0.6, 0.8],
            "peak_window": [3, 5],
            "min_distance": [1.0, 1.5, 2.0, 2.5],
            "local_support_window": [5, 7],
            "local_support_rescore": [True],
        },
        "medium": {
            "threshold": [0.04, 0.05, 0.06, 0.08, 0.10],
            "smoothing": [0.5, 0.7, 0.9],
            "peak_window": [3, 5],
            "min_distance": [1.5, 2.0, 2.5, 3.0],
            "local_support_window": [5, 7],
            "local_support_rescore": [True],
        },
        "large": {
            "threshold": [0.08, 0.10, 0.12, 0.15, 0.20],
            "smoothing": [0.6, 0.8, 1.0],
            "peak_window": [3, 5, 7],
            "min_distance": [3.0, 4.0, 5.0, 6.0],
            "local_support_window": [5, 7, 9],
            "local_support_rescore": [True],
        },
        "huge": {
            "threshold": [0.10, 0.12, 0.15, 0.20, 0.25],
            "smoothing": [0.8, 1.0, 1.2],
            "peak_window": [5, 7],
            "min_distance": [4.0, 6.0, 8.0, 10.0],
            "local_support_window": [7, 9, 11],
            "local_support_rescore": [True],
        },
    }


def targeted1k_profile_grid() -> dict[str, dict[str, list[Any]]]:
    # 960 total per-bucket evaluations:
    # each bucket has 5 * 3 * 2 * 4 * 2 * 1 = 240 settings
    # four buckets => 960 settings total.
    #
    # Keep local_support_rescore fixed at True because the current v3c decoder
    # always applies local-support rescoring internally.

    return {
        "small": {
            # Small farms are still heavily underdecoded, so push threshold lower.
            "threshold": [0.015, 0.020, 0.025, 0.030, 0.040],
            "smoothing": [0.4, 0.6, 0.8],
            "peak_window": [3, 5],
            "min_distance": [1.0, 1.5, 2.0, 2.5],
            "local_support_window": [5, 7],
            "local_support_rescore": [True],
        },
        "medium": {
            # Medium is closest to calibrated, so search around the default.
            "threshold": [0.050, 0.060, 0.080, 0.100, 0.120],
            "smoothing": [0.5, 0.7, 0.9],
            "peak_window": [3, 5],
            "min_distance": [2.0, 2.5, 3.0, 3.5],
            "local_support_window": [5, 7],
            "local_support_rescore": [True],
        },
        "large": {
            # Large is overdecoded, so use higher thresholds and wider NMS.
            "threshold": [0.100, 0.120, 0.150, 0.200, 0.250],
            "smoothing": [0.8, 1.0, 1.2],
            "peak_window": [5, 7],
            "min_distance": [4.0, 5.0, 6.0, 8.0],
            "local_support_window": [7, 9],
            "local_support_rescore": [True],
        },
        "huge": {
            # Huge is massively overdecoded, so test much stricter decoding.
            "threshold": [0.150, 0.200, 0.300, 0.400, 0.500],
            "smoothing": [1.0, 1.2, 1.5],
            "peak_window": [5, 7],
            "min_distance": [8.0, 10.0, 12.0, 16.0],
            "local_support_window": [9, 11],
            "local_support_rescore": [True],
        },
    }




def standard_profile_grid() -> dict[str, dict[str, list[Any]]]:
    grid = quick_profile_grid()
    extras = {
        "small": [0.025, 0.035, 0.045, 0.07],
        "medium": [0.035, 0.045, 0.07, 0.09, 0.12],
        "large": [0.07, 0.09, 0.11, 0.13, 0.18],
        "huge": [0.09, 0.11, 0.13, 0.18, 0.22, 0.30],
    }
    for name in BUCKET_NAMES:
        grid[name]["threshold"] = sorted(set([*grid[name]["threshold"], *extras[name]]))
        # v3c currently always applies local-support rescoring inside decode_bucket_candidates.
        grid[name]["local_support_rescore"] = [True]
    return grid


def overcount50_profile_grid() -> dict[str, dict[str, list[Any]]]:
    # 50 total per-bucket evaluations:
    # small:  1 baseline sanity case
    # medium: 1 baseline sanity case
    # large:  3 * 2 * 1 * 2 * 2 = 24 stricter cases
    # huge:   3 * 2 * 1 * 2 * 2 = 24 stricter cases
    #
    # This profile is meant to quickly confirm whether large/huge overcounting
    # can be reduced by stricter thresholding and wider NMS.
    #
    # local_support_rescore stays fixed because current v3c always applies it.

    return {
        "small": {
            "threshold": [0.08],
            "smoothing": [1.0],
            "peak_window": [5],
            "min_distance": [2.5],
            "local_support_window": [7],
            "local_support_rescore": [True],
        },
        "medium": {
            "threshold": [0.08],
            "smoothing": [1.0],
            "peak_window": [5],
            "min_distance": [3.0],
            "local_support_window": [7],
            "local_support_rescore": [True],
        },
        "large": {
            # Large is currently overdecoded, so test stricter decoding.
            "threshold": [0.15, 0.25, 0.40],
            "smoothing": [1.0, 1.3],
            "peak_window": [5],
            "min_distance": [6.0, 10.0],
            "local_support_window": [7, 11],
            "local_support_rescore": [True],
        },
        "huge": {
            # Huge is massively overdecoded, so test much stricter decoding.
            "threshold": [0.25, 0.45, 0.70],
            "smoothing": [1.2, 1.6],
            "peak_window": [7],
            "min_distance": [12.0, 20.0],
            "local_support_window": [9, 13],
            "local_support_rescore": [True],
        },
    }


def strict120_profile_grid() -> dict[str, dict[str, list[Any]]]:
    # Total per-bucket evaluations:
    # small:  4 * 2 * 1 * 2 * 1 = 16
    # medium: 4 * 2 * 1 * 2 * 1 = 16
    # large:  5 * 2 * 1 * 2 * 2 = 40
    # huge:   4 * 2 * 1 * 3 * 2 = 48
    # total = 120
    #
    # Purpose:
    # - small is underdecoded, so allow lower thresholds and tighter spacing
    # - medium is close, so tune lightly
    # - large is overdecoded, so use stricter thresholds and wider NMS
    # - huge is massively overdecoded, so use strict thresholds and very wide NMS

    return {
        "small": {
            "threshold": [0.020, 0.030, 0.040, 0.060],
            "smoothing": [0.6, 0.8],
            "peak_window": [3],
            "min_distance": [1.0, 1.5],
            "local_support_window": [7],
            "local_support_rescore": [True],
        },
        "medium": {
            "threshold": [0.060, 0.080, 0.100, 0.120],
            "smoothing": [0.7, 0.9],
            "peak_window": [5],
            "min_distance": [2.5, 3.5],
            "local_support_window": [7],
            "local_support_rescore": [True],
        },
        "large": {
            "threshold": [0.200, 0.250, 0.300, 0.350, 0.400],
            "smoothing": [1.0, 1.2],
            "peak_window": [5],
            "min_distance": [8.0, 12.0],
            "local_support_window": [7, 11],
            "local_support_rescore": [True],
        },
        "huge": {
            "threshold": [0.180, 0.220, 0.250, 0.300],
            "smoothing": [1.2, 1.6],
            "peak_window": [7],
            "min_distance": [12.0, 16.0, 20.0],
            "local_support_window": [9, 13],
            "local_support_rescore": [True],
        },
    }

def generate_manual_joint96_combinations(
    base_config: LocationBackboneConfig,
) -> list[dict[str, Any]]:
    """Hand-picked joint refinement around strict120 per-bucket winners."""

    specs: dict[int, list[dict[str, Any]]] = {
        # small: best strict120 rows were tied across thresholds;
        # keep exact best and slightly more conservative NMS.
        0: [
            {
                "threshold": 0.03,
                "smoothing": 0.6,
                "peak_window": 3,
                "min_distance": 1.0,
                "local_support_window": 7,
            },
            {
                "threshold": 0.03,
                "smoothing": 0.6,
                "peak_window": 3,
                "min_distance": 1.5,
                "local_support_window": 7,
            },
        ],

        # medium: close to calibrated; keep best plus slightly higher-recall variants.
        1: [
            {
                "threshold": 0.08,
                "smoothing": 0.9,
                "peak_window": 5,
                "min_distance": 3.5,
                "local_support_window": 7,
            },
            {
                "threshold": 0.08,
                "smoothing": 0.9,
                "peak_window": 5,
                "min_distance": 2.5,
                "local_support_window": 7,
            },
            {
                "threshold": 0.08,
                "smoothing": 0.7,
                "peak_window": 5,
                "min_distance": 3.5,
                "local_support_window": 7,
            },
        ],

        # large: strict120 found threshold=0.35, smoothing=1.0, min_distance=8
        # as the best calibrated/accurate region.
        2: [
            {
                "threshold": 0.35,
                "smoothing": 1.0,
                "peak_window": 5,
                "min_distance": 8.0,
                "local_support_window": 7,
            },
            {
                "threshold": 0.35,
                "smoothing": 1.0,
                "peak_window": 5,
                "min_distance": 8.0,
                "local_support_window": 11,
            },
            {
                "threshold": 0.35,
                "smoothing": 1.2,
                "peak_window": 5,
                "min_distance": 8.0,
                "local_support_window": 11,
            },
            {
                "threshold": 0.30,
                "smoothing": 1.0,
                "peak_window": 5,
                "min_distance": 12.0,
                "local_support_window": 11,
            },
        ],

        # huge: include one count-calibrated pair and two higher-recall variants.
        3: [
            {
                "threshold": 0.25,
                "smoothing": 1.6,
                "peak_window": 7,
                "min_distance": 16.0,
                "local_support_window": 13,
            },
            {
                "threshold": 0.25,
                "smoothing": 1.6,
                "peak_window": 7,
                "min_distance": 16.0,
                "local_support_window": 9,
            },
            {
                "threshold": 0.25,
                "smoothing": 1.2,
                "peak_window": 7,
                "min_distance": 20.0,
                "local_support_window": 9,
            },
            {
                "threshold": 0.25,
                "smoothing": 1.2,
                "peak_window": 7,
                "min_distance": 16.0,
                "local_support_window": 13,
            },
        ],
    }

    combinations: list[dict[str, Any]] = []
    for values in itertools.product(*(specs[b] for b in range(N_BUCKETS))):
        params_by_bucket = {b: values[b] for b in range(N_BUCKETS)}
        config = config_with_all_bucket_decode_params(base_config, params_by_bucket)
        combinations.append(
            {
                "sweep_mode": "joint",
                "bucket_tuned": "all",
                "bucket_idx": None,
                "bucket_params": params_by_bucket,
                "config": config,
            }
        )

    return combinations

def profile_grid(profile: str) -> dict[str, dict[str, list[Any]]]:
    normalized = profile.strip().lower()
    if normalized in {"quick", "quick_per_bucket"}:
        return quick_profile_grid()
    if normalized in {"standard", "standard_per_bucket"}:
        return standard_profile_grid()
    if normalized in {"targeted1k", "targeted1k_per_bucket"}:
        return targeted1k_profile_grid()
    if normalized in {"overcount50", "overcount50_per_bucket"}:
        return overcount50_profile_grid()
    if normalized in {"strict120", "strict120_per_bucket"}:
        return strict120_profile_grid()
    if normalized == "joint_refine":
        return quick_profile_grid()
    raise ValueError(f"Unsupported grid-search-profile: {profile}")


def product_dict(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid.keys())
    return [{k: v for k, v in zip(keys, values, strict=True)} for values in itertools.product(*(grid[k] for k in keys))]


def generate_per_bucket_combinations(
    base_config: LocationBackboneConfig,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    grid = profile_grid(args.grid_search_profile)
    combinations: list[dict[str, Any]] = []
    for b, name in enumerate(BUCKET_NAMES):
        bucket_grid = grid[name]
        for params in product_dict(bucket_grid):
            config = config_with_bucket_decode_params(base_config, b, params)
            combinations.append(
                {
                    "sweep_mode": "per_bucket",
                    "bucket_tuned": name,
                    "bucket_idx": b,
                    "bucket_params": params,
                    "config": config,
                }
            )
    return combinations


def explicit_single_combination(base_config: LocationBackboneConfig) -> list[dict[str, Any]]:
    return [
        {
            "sweep_mode": "evaluate_single",
            "bucket_tuned": "all",
            "bucket_idx": None,
            "bucket_params": {},
            "config": base_config,
        }
    ]


def bucket_score(metrics: dict[str, Any], bucket_name: str, *, count_weight: float) -> float:
    f1_1000 = float(metrics.get(f"{bucket_name}_weighted_f1_1000m", math.nan))
    f1_2000 = float(metrics.get(f"{bucket_name}_weighted_f1_2000m", math.nan))
    dist = float(metrics.get(f"{bucket_name}_site_nearest_dist_median", math.nan))
    ratio = float(metrics.get(f"{bucket_name}_decoded_count_calibration_ratio", math.nan))
    count_score = math.exp(-abs(math.log(ratio + 1e-6))) if math.isfinite(ratio) else 0.0
    remaining_dist_weight = 0.20 + (0.10 - count_weight)
    return (
        0.45 * (0.0 if math.isnan(f1_1000) else f1_1000)
        + 0.25 * (0.0 if math.isnan(f1_2000) else f1_2000)
        + remaining_dist_weight * math.exp(-(2000.0 if math.isnan(dist) else dist) / 2000.0)
        + count_weight * count_score
    )


def _greedy_match_count_within_radius(
    true_rc: np.ndarray,
    cand_rc: np.ndarray,
    *,
    radius_cells: float,
    chunk_size: int = 2048,
) -> tuple[np.ndarray, int]:
    if len(true_rc) == 0 or len(cand_rc) == 0:
        return np.zeros((0,), dtype=np.int64), 0
    tree = cKDTree(cand_rc)
    nearest_dist, _ = tree.query(true_rc, k=1)
    order = np.argsort(nearest_dist)
    matched_true: list[int] = []
    matched_candidates: set[int] = set()
    for start in range(0, len(order), chunk_size):
        for true_idx in order[start : start + chunk_size]:
            if nearest_dist[true_idx] > radius_cells:
                continue
            candidate_indices = tree.query_ball_point(true_rc[true_idx], r=radius_cells)
            if not candidate_indices:
                continue
            candidate_indices.sort(key=lambda c: float(np.sum((cand_rc[c] - true_rc[true_idx]) ** 2)))
            for cand_idx in candidate_indices:
                if int(cand_idx) not in matched_candidates:
                    matched_candidates.add(int(cand_idx))
                    matched_true.append(int(true_idx))
                    break
    return np.asarray(matched_true, dtype=np.int64), len(matched_candidates)


def evaluate_site_metrics_low_memory(
    candidates: np.ndarray,
    val_positive_sites: np.ndarray,
    config: LocationBackboneConfig,
    patch_preds: np.ndarray,
    patch_trues: np.ndarray,
    *,
    predicted_count_prior: float,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if len(patch_preds) > 0:
        err = patch_preds - patch_trues
        metrics["patch_count_mae"] = float(np.abs(err).mean())
        metrics["patch_count_rmse"] = float(np.sqrt((err**2).mean()))
        if np.std(patch_preds) > 0 and np.std(patch_trues) > 0:
            metrics["patch_count_corr"] = float(np.corrcoef(patch_preds, patch_trues)[0, 1])
        else:
            metrics["patch_count_corr"] = float("nan")
    else:
        metrics["patch_count_mae"] = float("nan")
        metrics["patch_count_rmse"] = float("nan")
        metrics["patch_count_corr"] = float("nan")

    decoded_count = len(candidates)
    true_count = len(val_positive_sites)
    metrics["predicted_count_prior"] = float(predicted_count_prior)
    metrics["decoded_candidate_count"] = float(decoded_count)
    metrics["actual_positive_cell_count"] = float(true_count)
    metrics["predicted_count_prior_calibration_ratio"] = float(predicted_count_prior / max(true_count, 1))
    metrics["decoded_count_calibration_ratio"] = float(decoded_count / max(true_count, 1))
    metrics["val_predicted_count"] = float(decoded_count)
    metrics["val_actual_count"] = float(true_count)
    metrics["val_count_abs_error"] = float(abs(decoded_count - true_count))
    metrics["val_count_rel_error"] = float(metrics["val_count_abs_error"] / max(1, true_count))
    metrics["val_count_calib_ratio"] = float(metrics["decoded_count_calibration_ratio"])

    if true_count > 0 and decoded_count > 0:
        true_rc = val_positive_sites[:, :2].astype(np.float32, copy=False)
        cand_rc = candidates[:, :2].astype(np.float32, copy=False)
        tree = cKDTree(cand_rc)
        min_dist_cells, _ = tree.query(true_rc, k=1)
        min_dists = np.asarray(min_dist_cells, dtype=np.float64) * float(config.grid_resolution_m)
        metrics["site_nearest_dist_mean"] = float(min_dists.mean())
        metrics["site_nearest_dist_median"] = float(np.median(min_dists))
        metrics["site_nearest_dist_p90"] = float(np.percentile(min_dists, 90))
        site_weights = val_positive_sites[:, 2].astype(np.float64)
        metrics["weighted_site_nearest_dist_median"] = v3c.v3b.weighted_median(min_dists.astype(np.float64), site_weights)

        for radius_m in config.validation_match_radii_m:
            matched_rows, num_matched_pred = _greedy_match_count_within_radius(
                true_rc,
                cand_rc,
                radius_cells=float(radius_m) / float(config.grid_resolution_m),
            )
            num_matches = float(len(matched_rows))
            recall = float(num_matches / len(true_rc))
            precision = float(num_matched_pred / len(cand_rc))
            f1 = float(2 * precision * recall / max(1e-6, precision + recall))
            metrics[f"site_recall_{radius_m}m"] = recall
            metrics[f"site_precision_{radius_m}m"] = precision
            metrics[f"site_f1_{radius_m}m"] = f1
            matched_weight = float(site_weights[matched_rows].sum()) if len(matched_rows) else 0.0
            weighted_recall = float(matched_weight / max(1e-6, site_weights.sum()))
            weighted_precision = precision
            metrics[f"weighted_recall_{radius_m}m"] = weighted_recall
            metrics[f"weighted_precision_{radius_m}m"] = weighted_precision
            metrics[f"weighted_f1_{radius_m}m"] = float(
                2.0 * weighted_precision * weighted_recall / max(1e-6, weighted_precision + weighted_recall)
            )
    elif true_count > 0:
        metrics["site_nearest_dist_mean"] = float(EMPTY_PREDICTION_DISTANCE_PENALTY_M)
        metrics["site_nearest_dist_median"] = float(EMPTY_PREDICTION_DISTANCE_PENALTY_M)
        metrics["site_nearest_dist_p90"] = float(EMPTY_PREDICTION_DISTANCE_PENALTY_M)
        metrics["weighted_site_nearest_dist_median"] = float(EMPTY_PREDICTION_DISTANCE_PENALTY_M)
        for radius_m in config.validation_match_radii_m:
            metrics[f"site_recall_{radius_m}m"] = 0.0
            metrics[f"site_precision_{radius_m}m"] = 0.0
            metrics[f"site_f1_{radius_m}m"] = 0.0
            metrics[f"weighted_recall_{radius_m}m"] = 0.0
            metrics[f"weighted_precision_{radius_m}m"] = 0.0
            metrics[f"weighted_f1_{radius_m}m"] = 0.0
    else:
        metrics["site_nearest_dist_mean"] = float("nan")
        metrics["site_nearest_dist_median"] = float("nan")
        metrics["site_nearest_dist_p90"] = float("nan")
        metrics["weighted_site_nearest_dist_median"] = float("nan")
        for radius_m in config.validation_match_radii_m:
            metrics[f"site_recall_{radius_m}m"] = float("nan")
            metrics[f"site_precision_{radius_m}m"] = float("nan")
            metrics[f"site_f1_{radius_m}m"] = float("nan")
            metrics[f"weighted_recall_{radius_m}m"] = float("nan")
            metrics[f"weighted_precision_{radius_m}m"] = float("nan")
            metrics[f"weighted_f1_{radius_m}m"] = float("nan")

    if true_count > 0 and decoded_count == 0:
        count_calibration_score = 0.0
    else:
        count_calibration_score = math.exp(
            -abs(math.log((float(decoded_count) + 1e-6) / (float(true_count) + 1e-6)))
        )
    metrics["count_calibration_score"] = count_calibration_score
    return metrics


def evaluate_bucket_first_metrics_low_memory(
    *,
    prepared: v3c.FoldPreparedDataV3C,
    stitched_outputs: dict[str, Any],
    config: LocationBackboneConfig,
    return_candidates: bool = False,
) -> tuple[dict[str, float], dict[int, np.ndarray]]:
    bucket_metrics: dict[int, dict[str, float]] = {}
    bucket_candidates: dict[int, np.ndarray] = {}
    micro_cands: list[np.ndarray] = []
    micro_pos: list[np.ndarray] = []
    for b in range(N_BUCKETS):
        cands, dbg = decode_bucket_candidates(
            dense_prob=stitched_outputs["dense_prob"][b],
            dense_offsets=stitched_outputs["dense_offsets"][b],
            valid_mask=prepared.valid_mask,
            config=config,
            bucket_idx=b,
            predicted_count_prior=float(stitched_outputs["predicted_count_prior_by_bucket"][b]),
        )
        if return_candidates:
            bucket_candidates[b] = cands
        cell_m = v3c.evaluate_bucket_cell_metrics(
            dense_prob=stitched_outputs["dense_prob"][b],
            valid_mask=prepared.valid_mask,
            bucket_sites=prepared.validation_sites_by_bucket[b],
            config=config,
        )
        sites = prepared.validation_sites_by_bucket[b]
        patch_preds = stitched_outputs["patch_preds_by_bucket"][:, b] if len(stitched_outputs["patch_preds_by_bucket"]) else np.asarray([])
        patch_trues = stitched_outputs["patch_trues_by_bucket"][:, b] if len(stitched_outputs["patch_trues_by_bucket"]) else np.asarray([])
        site_m = evaluate_site_metrics_low_memory(
            cands,
            sites,
            config,
            patch_preds,
            patch_trues,
            predicted_count_prior=float(stitched_outputs["predicted_count_prior_by_bucket"][b]),
        )
        bucket_metrics[b] = {**cell_m, **site_m, **{f"debug_{k}": v for k, v in dbg.items()}}
        if len(cands):
            micro_cands.append(cands[:, :6])
        if len(sites):
            micro_pos.append(sites)
        if not return_candidates:
            del cands

    micro_candidates = np.concatenate(micro_cands, axis=0) if micro_cands else np.zeros((0, 6), dtype=np.float32)
    micro_positives = np.concatenate(micro_pos, axis=0) if micro_pos else np.zeros((0, 4), dtype=np.float32)
    patch_preds_by_bucket = np.asarray(stitched_outputs["patch_preds_by_bucket"], dtype=np.float32)
    patch_trues_by_bucket = np.asarray(stitched_outputs["patch_trues_by_bucket"], dtype=np.float32)
    micro_patch_preds = (
        patch_preds_by_bucket.sum(axis=1) if patch_preds_by_bucket.ndim == 2 and patch_preds_by_bucket.shape[1] == N_BUCKETS else np.asarray([])
    )
    micro_patch_trues = (
        patch_trues_by_bucket.sum(axis=1) if patch_trues_by_bucket.ndim == 2 and patch_trues_by_bucket.shape[1] == N_BUCKETS else np.asarray([])
    )
    micro_m = evaluate_site_metrics_low_memory(
        micro_candidates,
        micro_positives,
        config,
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
    weighted_macro_f1_1000 = v3c.weighted_mean(f1_1000, config.bucket_metric_weights)
    weighted_macro_f1_2000 = v3c.weighted_mean(f1_2000, config.bucket_metric_weights)
    weighted_macro_dist_med = v3c.weighted_mean(dist_med, config.bucket_metric_weights)
    weighted_count_calib = v3c.weighted_mean(calib, config.bucket_metric_weights)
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


def evaluate_decode_config(
    base_config: LocationBackboneConfig,
    prepared: v3c.FoldPreparedDataV3C,
    stitched_outputs: dict[str, Any],
    decode_params: dict[str, Any],
) -> dict[str, Any]:
    config = config_with_decode_params(base_config, decode_params)
    metrics, _ = evaluate_bucket_first_metrics_low_memory(prepared=prepared, stitched_outputs=stitched_outputs, config=config)
    return {**row_config_columns(config), **metrics}


def evaluate_combo(
    idx: int,
    combo: dict[str, Any],
    *,
    prepared: v3c.FoldPreparedDataV3C,
    stitched_outputs: dict[str, Any],
    count_weight: float,
) -> dict[str, Any]:
    config = combo["config"]
    metrics, _ = evaluate_bucket_first_metrics_low_memory(prepared=prepared, stitched_outputs=stitched_outputs, config=config)
    bucket_tuned = str(combo["bucket_tuned"])
    row: dict[str, Any] = {
        "setting_id": int(idx),
        "sweep_mode": combo["sweep_mode"],
        "bucket_tuned": bucket_tuned,
        **row_config_columns(config),
        **metrics,
    }
    if bucket_tuned in BUCKET_NAMES:
        row["bucket_score"] = bucket_score(row, bucket_tuned, count_weight=count_weight)
    else:
        row["bucket_score"] = math.nan
    if "local_support_rescore" in combo.get("bucket_params", {}):
        row["local_support_rescore_requested"] = bool(combo["bucket_params"]["local_support_rescore"])
        row["local_support_rescore_effective"] = True
    return row


def metric_sort(df: pd.DataFrame, primary: str, *, ascending: bool = False) -> pd.DataFrame:
    tie = "v3c_model_selection_score" if primary != "v3c_model_selection_score" else "weighted_macro_f1_1000m"
    cols = [primary] + ([tie] if tie in df.columns else [])
    asc = [ascending] + ([False] if len(cols) > 1 else [])
    return df.sort_values(cols, ascending=asc, na_position="last")


def write_results(run_dir: Path, rows: list[dict[str, Any]], sweep_mode: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Sweep produced no results")
    df.to_csv(run_dir / "decode_sweep_v3c_results.csv", index=False)
    (run_dir / "decode_sweep_v3c_results.json").write_text(
        json.dumps(v3c.v3b.to_jsonable(rows), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if sweep_mode == "per_bucket":
        for name in BUCKET_NAMES:
            subset = df[df["bucket_tuned"] == name]
            if not subset.empty:
                metric_sort(subset, "bucket_score").head(25).to_csv(run_dir / f"best_{name}_decode.csv", index=False)
    if sweep_mode == "joint":
        metric_sort(df, "v3c_model_selection_score").head(25).to_csv(run_dir / "best_joint_by_v3c_score.csv", index=False)
        metric_sort(df, "weighted_macro_f1_1000m").head(25).to_csv(run_dir / "best_joint_by_weighted_macro_f1_1000.csv", index=False)
        metric_sort(df, "weighted_macro_f1_2000m").head(25).to_csv(run_dir / "best_joint_by_weighted_macro_f1_2000.csv", index=False)
        metric_sort(df, "weighted_macro_median_distance", ascending=True).head(25).to_csv(
            run_dir / "best_joint_by_median_distance.csv",
            index=False,
        )
    return df


def cache_metadata(
    *,
    args: argparse.Namespace,
    feature_columns: tuple[str, ...],
    checkpoint_hash: str,
) -> dict[str, Any]:
    return {
        "checkpoint": canonical_path(args.checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "fold_id": int(args.selected_fold_id),
        "training_table": canonical_path(args.training_table),
        "fold_assignment_path": canonical_path(args.fold_assignment_path),
        "feature_columns": list(feature_columns),
    }


def stitched_cache_path(cache_root: Path, fold_id: int) -> Path:
    return cache_root / f"stitched_v3c_fold_{int(fold_id)}.npz"


def save_stitched_cache(path: Path, stitched_outputs: dict[str, Any], metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        metadata=np.asarray(json.dumps(v3c.v3b.to_jsonable(metadata), sort_keys=True)),
        dense_prob=stitched_outputs["dense_prob"].astype(np.float32, copy=False),
        dense_offsets=stitched_outputs["dense_offsets"].astype(np.float32, copy=False),
        dense_count_rate=stitched_outputs["dense_count_rate"].astype(np.float32, copy=False),
        predicted_count_prior_by_bucket=np.asarray(stitched_outputs["predicted_count_prior_by_bucket"], dtype=np.float32),
        patch_preds_by_bucket=np.asarray(stitched_outputs["patch_preds_by_bucket"], dtype=np.float32),
        patch_trues_by_bucket=np.asarray(stitched_outputs["patch_trues_by_bucket"], dtype=np.float32),
        validation_prob_by_bucket=np.asarray(stitched_outputs["validation_prob_by_bucket"], dtype=np.float32),
    )


def load_stitched_cache(path: Path, expected_metadata: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Stitched cache not found: {path}")
    data = np.load(path, allow_pickle=False)
    if "metadata" not in data:
        raise RuntimeError(f"Stitched cache missing metadata: {path}")
    actual_metadata = json.loads(str(np.asarray(data["metadata"]).item()))
    mismatches = []
    for key, expected in expected_metadata.items():
        if actual_metadata.get(key) != expected:
            mismatches.append((key, expected, actual_metadata.get(key)))
    if mismatches:
        details = "; ".join(f"{k}: expected={e!r} actual={a!r}" for k, e, a in mismatches)
        raise RuntimeError(f"Stitched cache metadata mismatch for {path}: {details}")
    return (
        {
            "dense_prob": np.asarray(data["dense_prob"], dtype=np.float32),
            "dense_offsets": np.asarray(data["dense_offsets"], dtype=np.float32),
            "dense_count_rate": np.asarray(data["dense_count_rate"], dtype=np.float32),
            "predicted_count_prior_by_bucket": np.asarray(data["predicted_count_prior_by_bucket"], dtype=np.float32),
            "patch_preds_by_bucket": np.asarray(data["patch_preds_by_bucket"], dtype=np.float32),
            "patch_trues_by_bucket": np.asarray(data["patch_trues_by_bucket"], dtype=np.float32),
            "validation_prob_by_bucket": np.asarray(data["validation_prob_by_bucket"], dtype=np.float32),
        },
        actual_metadata,
    )


def load_or_run_stitched(
    *,
    args: argparse.Namespace,
    checkpoint: dict[str, Any],
    checkpoint_hash: str,
    base_config: LocationBackboneConfig,
    prepared: v3c.FoldPreparedDataV3C,
    feature_columns: tuple[str, ...],
    device: torch.device,
    cache_root: Path,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    metadata = cache_metadata(args=args, feature_columns=feature_columns, checkpoint_hash=checkpoint_hash)
    cache_path = stitched_cache_path(cache_root, int(args.selected_fold_id))
    if args.reuse_stitched_cache:
        LOGGER.info("Loading stitched cache: %s", cache_path)
        return load_stitched_cache(cache_path, metadata)

    model_kwargs = model_kwargs_from_config(base_config, feature_channels=len(feature_columns), checkpoint=checkpoint)
    model = AutoencoderBackboneLocationModelV3C(**model_kwargs).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    LOGGER.info("Running stitched v3c inference once on held-out fold %s", args.selected_fold_id)
    stitched_outputs = predict_validation_stitched_v3c(
        model,
        all_features=prepared.all_features,
        all_rows=np.concatenate([prepared.train_rows, prepared.validation_rows]).astype(np.int32, copy=False),
        all_cols=np.concatenate([prepared.train_cols, prepared.validation_cols]).astype(np.int32, copy=False),
        validation_rows=prepared.validation_rows,
        validation_cols=prepared.validation_cols,
        topology=prepared.topology,
        config=base_config,
        center_weight=prepared.center_weight,
        validation_sites_by_bucket=prepared.validation_sites_by_bucket,
        valid_mask=prepared.valid_mask,
        device=device,
    )
    if args.cache_stitched_arrays:
        LOGGER.info("Saving stitched cache: %s", cache_path)
        save_stitched_cache(cache_path, stitched_outputs, metadata)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return stitched_outputs, metadata if args.cache_stitched_arrays else None


def read_per_bucket_results(args: argparse.Namespace, run_dir: Path) -> pd.DataFrame:
    candidates = []
    if args.per_bucket_results is not None:
        candidates.append(args.per_bucket_results)
    candidates.append(run_dir / "decode_sweep_v3c_results.csv")
    candidates.extend(sorted(args.output_dir.glob("*/decode_sweep_v3c_results.csv"), key=lambda p: p.stat().st_mtime, reverse=True))
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            if "bucket_tuned" in df.columns and set(df["bucket_tuned"].dropna()).intersection(BUCKET_NAMES):
                LOGGER.info("Using per-bucket results for joint refine: %s", path)
                return df
    raise FileNotFoundError(
        "joint_refine requires prior per-bucket results. Pass --per-bucket-results or run per_bucket first under --output-dir."
    )


def params_by_bucket_from_row(row: pd.Series) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for b, name in enumerate(BUCKET_NAMES):
        out[b] = {
            "threshold": float(row[f"threshold_{name}"]),
            "smoothing": float(row[f"smoothing_{name}"]),
            "peak_window": int(row[f"peak_window_{name}"]),
            "min_distance": float(row[f"min_distance_{name}"]),
            "local_support_window": int(row[f"local_support_window_{name}"]),
        }
    return out


def generate_joint_combinations(
    base_config: LocationBackboneConfig,
    args: argparse.Namespace,
    run_dir: Path,
) -> list[dict[str, Any]]:
    source = read_per_bucket_results(args, run_dir)
    top_by_bucket: dict[int, list[dict[str, Any]]] = {}
    for b, name in enumerate(BUCKET_NAMES):
        subset = source[source["bucket_tuned"] == name].copy()
        if subset.empty:
            raise RuntimeError(f"Per-bucket results do not contain bucket_tuned={name}")
        if "bucket_score" not in subset.columns:
            subset["bucket_score"] = subset.apply(lambda r: bucket_score(r.to_dict(), name, count_weight=float(args.bucket_count_score_weight)), axis=1)
        top_by_bucket[b] = [
            params_by_bucket_from_row(row)[b]
            for _, row in metric_sort(subset, "bucket_score").head(max(1, int(args.joint_top_k))).iterrows()
        ]

    combos: list[dict[str, Any]] = []
    for values in itertools.product(*(top_by_bucket[b] for b in range(N_BUCKETS))):
        params_by_bucket = {b: values[b] for b in range(N_BUCKETS)}
        config = config_with_all_bucket_decode_params(base_config, params_by_bucket)
        combos.append(
            {
                "sweep_mode": "joint",
                "bucket_tuned": "all",
                "bucket_idx": None,
                "bucket_params": params_by_bucket,
                "config": config,
            }
        )
        if len(combos) >= max(1, int(args.joint_max_combinations)):
            break
    return combos


def save_artifacts_for_top_configs(
    *,
    run_dir: Path,
    df: pd.DataFrame,
    combinations: list[dict[str, Any]],
    prepared: v3c.FoldPreparedDataV3C,
    stitched_outputs: dict[str, Any],
    top_k: int,
) -> None:
    if df.empty:
        return
    if "v3c_model_selection_score" in df.columns:
        top_rows = metric_sort(df, "v3c_model_selection_score").head(max(1, int(top_k)))
    elif "bucket_score" in df.columns:
        top_rows = metric_sort(df, "bucket_score").head(max(1, int(top_k)))
    else:
        top_rows = df.head(max(1, int(top_k)))
    root = run_dir / "artifacts"
    root.mkdir(parents=True, exist_ok=True)
    for rank, (_, row) in enumerate(top_rows.iterrows(), start=1):
        setting_id = int(row["setting_id"])
        config = combinations[setting_id - 1]["config"]
        _, bucket_candidates = evaluate_bucket_first_metrics_low_memory(
            prepared=prepared,
            stitched_outputs=stitched_outputs,
            config=config,
            return_candidates=True,
        )
        out_dir = root / f"rank_{rank:03d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "decode_config.json").write_text(
            json.dumps(v3c.v3b.to_jsonable(row.to_dict()), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        artifact_config = config_from_values({**asdict(config), "save_validation_artifacts": True})
        save_bucket_artifacts(
            out_dir,
            prepared=prepared,
            stitched_outputs=stitched_outputs,
            bucket_candidates=bucket_candidates,
            config=artifact_config,
        )


def build_combinations(base_config: LocationBackboneConfig, args: argparse.Namespace, run_dir: Path) -> list[dict[str, Any]]:
    mode = args.sweep_mode.strip().lower()
    profile = args.grid_search_profile.strip().lower()

    if mode == "evaluate_single" or profile == "evaluate_single":
        return explicit_single_combination(base_config)

    if profile in {"manual_joint96", "joint96"}:
        return generate_manual_joint96_combinations(base_config)

    if mode == "joint" or profile == "joint_refine":
        return generate_joint_combinations(base_config, args, run_dir)

    if mode == "per_bucket":
        return generate_per_bucket_combinations(base_config, args)

    raise ValueError(f"Unsupported sweep-mode: {args.sweep_mode}")


def run_decode_sweep(args: argparse.Namespace) -> dict[str, Any]:
    start = time.time()
    device = select_torch_device()
    checkpoint_hash = checkpoint_sha256(args.checkpoint)
    checkpoint = load_checkpoint(args.checkpoint, device)
    base_config = build_base_config(checkpoint, args)
    run_dir = args.output_dir / args.experiment_name if args.experiment_name else args.output_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_root = args.output_dir / "_stitched_cache_v3c"

    LOGGER.info(
        "Decode-only v3c sweep checkpoint=%s fold=%s profile=%s mode=%s",
        args.checkpoint,
        args.selected_fold_id,
        args.grid_search_profile,
        args.sweep_mode,
    )

    df = load_training_table(base_config.training_table)
    if checkpoint.get("feature_columns") is not None:
        feature_columns = tuple(str(c) for c in checkpoint["feature_columns"])
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            raise RuntimeError(f"Checkpoint feature columns missing from table: {missing[:10]}")
    else:
        feature_columns = v3c.v3b.select_feature_columns(df, config=base_config, checkpoint=checkpoint)  # type: ignore[arg-type]

    benchmark_config = v3c.v3b.make_benchmark_config(base_config)  # type: ignore[arg-type]
    folds = get_or_create_fold_assignments(df, benchmark_config)
    prepared = prepare_fold_data(
        df=df,
        folds=folds,
        feature_columns=feature_columns,
        checkpoint=checkpoint,
        config=base_config,
        fold_id=int(args.selected_fold_id),
    )
    if not bool(prepared.valid_mask.any()):
        raise RuntimeError(f"Held-out valid mask is empty for fold {args.selected_fold_id}")
    LOGGER.info(
        "Prepared fold=%s train_rows=%s validation_rows=%s valid_cells=%s",
        args.selected_fold_id,
        len(prepared.train),
        len(prepared.validation),
        int(prepared.valid_mask.sum()),
    )

    stitched_outputs, used_cache_metadata = load_or_run_stitched(
        args=args,
        checkpoint=checkpoint,
        checkpoint_hash=checkpoint_hash,
        base_config=base_config,
        prepared=prepared,
        feature_columns=feature_columns,
        device=device,
        cache_root=cache_root,
    )
    prepared = slim_prepared_for_decode(prepared)
    del checkpoint, df, folds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    combinations = build_combinations(base_config, args, run_dir)
    if not combinations:
        raise RuntimeError("No decode combinations generated")
    LOGGER.info("Decode combinations to evaluate: %s", len(combinations))

    rows: list[dict[str, Any]] = []
    best_score = -math.inf
    progress_every = max(1, int(args.progress_every))
    for idx, combo in enumerate(combinations, start=1):
        row = evaluate_combo(
            idx,
            combo,
            prepared=prepared,
            stitched_outputs=stitched_outputs,
            count_weight=float(args.bucket_count_score_weight),
        )
        rows.append(row)
        score = float(row.get("v3c_model_selection_score", row.get("bucket_score", math.nan)))
        if math.isfinite(score):
            best_score = max(best_score, score)
        if idx == 1 or idx % progress_every == 0 or idx == len(combinations):
            LOGGER.info(
                "Sweep progress %s/%s bucket=%s score=%.5f best=%.5f wf1@1000=%.4f wf1@2000=%.4f",
                idx,
                len(combinations),
                row.get("bucket_tuned"),
                score,
                best_score,
                float(row.get("weighted_macro_f1_1000m", math.nan)),
                float(row.get("weighted_macro_f1_2000m", math.nan)),
            )

    results_df = write_results(run_dir, rows, args.sweep_mode.strip().lower())
    if args.save_best_artifacts:
        save_artifacts_for_top_configs(
            run_dir=run_dir,
            df=results_df,
            combinations=combinations,
            prepared=prepared,
            stitched_outputs=stitched_outputs,
            top_k=int(args.top_k_plots),
        )

    metadata = {
        "checkpoint": canonical_path(args.checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "selected_fold_id": int(args.selected_fold_id),
        "training_table": canonical_path(args.training_table),
        "fold_assignment_path": canonical_path(args.fold_assignment_path),
        "number_of_combinations": int(len(combinations)),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "grid_search_profile": args.grid_search_profile,
        "sweep_mode": args.sweep_mode,
        "site_matching": "low_memory_kdtree_greedy",
        "config_snapshot": v3c.serialize_config(base_config),
        "cache_metadata": used_cache_metadata,
        "results_csv": str(run_dir / "decode_sweep_v3c_results.csv"),
        "results_json": str(run_dir / "decode_sweep_v3c_results.json"),
        "elapsed_s": float(time.time() - start),
    }
    (run_dir / "sweep_metadata.json").write_text(
        json.dumps(v3c.v3b.to_jsonable(metadata), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return metadata


def add_bucket_override_args(parser: argparse.ArgumentParser) -> None:
    for name in BUCKET_NAMES:
        parser.add_argument(f"--{name}-threshold", type=float, default=None)
        parser.add_argument(f"--{name}-smoothing", type=float, default=None)
        parser.add_argument(f"--{name}-min-distance", type=float, default=None)
        parser.add_argument(f"--{name}-peak-window", type=int, default=None)
        parser.add_argument(f"--{name}-local-support-window", type=int, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-table", type=Path, required=True)
    parser.add_argument("--fold-assignment-path", type=Path, required=True)
    parser.add_argument("--selected-fold-id", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument(
        "--grid-search-profile",
        choices=(
            "quick_per_bucket",
            "standard_per_bucket",
            "targeted1k_per_bucket",
            "overcount50_per_bucket",
            "strict120_per_bucket",
            "manual_joint96",
            "joint96",
            "joint_refine",
            "evaluate_single",
            "quick",
            "standard",
            "targeted1k",
            "overcount50",
            "strict120",
        ),
        default="quick_per_bucket",
    )
    parser.add_argument(
        "--sweep-mode",
        choices=("per_bucket", "joint", "evaluate_single"),
        default="per_bucket",
    )

    parser.add_argument("--cache-stitched-arrays", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--reuse-stitched-cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save-best-artifacts", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--top-k-plots", type=int, default=5)

    add_bucket_override_args(parser)
    parser.add_argument("--decode-count-adjust-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--decode-calibration-enabled", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--bucket-count-score-weight", type=float, default=0.05)
    parser.add_argument("--joint-top-k", type=int, default=5)
    parser.add_argument("--joint-max-combinations", type=int, default=500)
    parser.add_argument("--per-bucket-results", type=Path, default=None)
    parser.add_argument("--progress-every", type=int, default=25)
    return parser


def main(argv: list[str] | None = None) -> None:
    v3c.configure_logging()
    args = build_parser().parse_args(argv)
    result = run_decode_sweep(args)
    print(json.dumps(v3c.v3b.to_jsonable(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
