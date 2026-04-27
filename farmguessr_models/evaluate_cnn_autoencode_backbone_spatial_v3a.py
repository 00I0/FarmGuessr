from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from farmguessr_ml.benchmark import (
    NEGATIVE_LABEL,
    build_spatial_topology,
    default_fold_assignment_path,
    get_or_create_fold_assignments,
    load_training_table,
    make_fold_masks,
)
from farmguessr_models.cnn_autoencode_backbone_spatial_v3a import (
    AutoencoderBackboneLocationModelV3,
    LocationBackboneConfig,
    evaluate_location_predictions,
    evaluate_site_metrics,
    extract_candidates,
    extract_positive_sites,
    fit_feature_normalizer,
    make_benchmark_config,
    make_gaussian_center_weight,
    model_kwargs_from_config,
    predict_validation_stitched_v3,
    select_feature_columns,
    set_random_seed,
    to_jsonable,
    transform_features,
)
from farmguessr_representation.torch_cnn_autoencoder_v5 import load_trusted_checkpoint, select_torch_device


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cnn_autoencode_backbone_spatial_v3a" / "eval_maps"
DEFAULT_CHECKPOINT_ROOT = PROJECT_ROOT / "outputs" / "cnn_autoencode_backbone_spatial_v3a"
DEFAULT_MPLCONFIGDIR = PROJECT_ROOT / "outputs" / ".matplotlib"

try:
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_MPLCONFIGDIR))
    DEFAULT_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
except Exception:
    pass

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

try:
    from scipy.ndimage import gaussian_filter
    from scipy.optimize import linear_sum_assignment

    SCIPY_AVAILABLE = True
except Exception:  # pragma: no cover
    gaussian_filter = None
    linear_sum_assignment = None
    SCIPY_AVAILABLE = False

try:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover
    IsotonicRegression = None
    LogisticRegression = None
    SKLEARN_AVAILABLE = False


@dataclass
class EvalMapsConfig:
    checkpoint: Path | None = None
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT
    output_dir: Path = DEFAULT_OUTPUT_DIR
    run_name: str = "eval_maps"
    fold_ids: tuple[int, ...] = (0,)
    match_radius_m: float = 2000.0

    training_table: Path | None = None
    fold_assignment_path: Path | None = None

    enable_calibration: bool = False
    calibration_method: str = "isotonic"  # isotonic | platt
    tune_decoding: bool = False
    threshold_candidates: tuple[float, ...] = (0.05, 0.08, 0.10, 0.12, 0.15)
    sigma_candidates: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0)
    nms_min_distance_candidates: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0, 8.0)

    top_peaks_n: int = 500
    save_zoom_maps: bool = True
    zoom_region_count: int = 3
    zoom_window_cells: int = 220

    random_seed: int = 42


@dataclass
class CalibrationBundle:
    enabled: bool
    method: str
    threshold: float
    sigma: float
    nms_min_distance: float


@dataclass
class FoldPrepared:
    fold_id: int
    train_cfg: LocationBackboneConfig
    df: pd.DataFrame
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    topology: Any
    feature_columns: tuple[str, ...]
    normalizer: Any
    train_rows: np.ndarray
    train_cols: np.ndarray
    val_rows: np.ndarray
    val_cols: np.ndarray
    valid_mask: np.ndarray
    train_labels: np.ndarray
    val_labels: np.ndarray
    train_positive_sites: np.ndarray
    val_positive_sites: np.ndarray
    X_train: np.ndarray
    X_val: np.ndarray
    all_features: np.ndarray
    all_rows: np.ndarray
    all_cols: np.ndarray


class IdentityCalibrator:
    def transform(self, logits: np.ndarray) -> np.ndarray:
        logits = np.asarray(logits, dtype=np.float32)
        logits = np.clip(logits, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_bool(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_csv_ints(value: str) -> tuple[int, ...]:
    result = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not result:
        raise argparse.ArgumentTypeError("Expected at least one integer")
    return result


def parse_csv_floats(value: str) -> tuple[float, ...]:
    result = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    if not result:
        raise argparse.ArgumentTypeError("Expected at least one float")
    return result


def make_valid_cell_mask(shape: tuple[int, int], rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Build a reusable valid-cell mask from sparse row/col indices."""
    mask = np.zeros(shape, dtype=bool)
    if len(rows) == 0:
        return mask
    mask[np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)] = True
    return mask


def config_from_checkpoint(checkpoint: dict[str, Any]) -> LocationBackboneConfig:
    raw = dict(checkpoint.get("config", {}))
    defaults = asdict(LocationBackboneConfig())
    defaults.update(raw)
    path_fields = {
        "training_table",
        "output_dir",
        "pretrained_checkpoint",
        "fold_assignment_path",
        "resume_from",
    }
    tuple_fields = {
        "top_n",
        "selected_fold_ids",
        "decoder_stage_channels",
    }
    for key in path_fields:
        value = defaults.get(key)
        if value is not None and value != "":
            defaults[key] = Path(value)
        elif value == "":
            defaults[key] = None
    for key in tuple_fields:
        value = defaults.get(key)
        if value is not None and not isinstance(value, tuple):
            defaults[key] = tuple(value)
    return LocationBackboneConfig(**defaults)


def discover_checkpoint_for_fold(root: Path, fold_id: int) -> Path:
    candidates = sorted(
        root.glob(f"**/fold_{fold_id}/best_by_validation_score.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"Could not find fold_{fold_id} checkpoint under {root}. "
            "Pass --checkpoint explicitly or verify outputs/cnn_autoencode_backbone_spatial_v3a."
        )
    return candidates[0]


def load_model_from_checkpoint(checkpoint: dict[str, Any], device: torch.device) -> AutoencoderBackboneLocationModelV3:
    train_cfg = config_from_checkpoint(checkpoint)
    feature_columns = tuple(checkpoint["feature_columns"])
    kwargs = model_kwargs_from_config(train_cfg, feature_channels=len(feature_columns), checkpoint=checkpoint)
    model = AutoencoderBackboneLocationModelV3(**kwargs).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def prepare_fold_data(
    *,
    checkpoint: dict[str, Any],
    eval_cfg: EvalMapsConfig,
    fold_id: int,
) -> FoldPrepared:
    train_cfg = config_from_checkpoint(checkpoint)
    if eval_cfg.training_table is not None:
        train_cfg.training_table = eval_cfg.training_table
    if eval_cfg.fold_assignment_path is not None:
        train_cfg.fold_assignment_path = eval_cfg.fold_assignment_path

    df = load_training_table(train_cfg.training_table)
    benchmark_cfg = make_benchmark_config(train_cfg)
    folds = get_or_create_fold_assignments(df, benchmark_cfg)
    masks = make_fold_masks(df, folds, benchmark_cfg, fold_id)
    train_df = df.loc[masks.train_mask].copy()
    val_df = df.loc[masks.validation_mask].copy()
    if train_df.empty or val_df.empty:
        raise RuntimeError(f"Fold {fold_id} has empty train or validation split")

    topology = build_spatial_topology(df, masks, benchmark_cfg)
    if topology is None:
        raise RuntimeError("Spatial topology was not created")

    feature_columns = select_feature_columns(df, config=train_cfg, checkpoint=checkpoint)
    normalizer = fit_feature_normalizer(
        train_df.loc[:, feature_columns],
        checkpoint=checkpoint,
        use_checkpoint_normalization=train_cfg.use_checkpoint_normalization,
    )

    X_train = transform_features(train_df.loc[:, feature_columns], normalizer)
    X_val = transform_features(val_df.loc[:, feature_columns], normalizer)

    train_pos = topology.subset_positions(train_df.index)
    val_pos = topology.subset_positions(val_df.index)
    train_rows = train_pos["grid_row"].to_numpy(dtype=np.int32)
    train_cols = train_pos["grid_col"].to_numpy(dtype=np.int32)
    val_rows = val_pos["grid_row"].to_numpy(dtype=np.int32)
    val_cols = val_pos["grid_col"].to_numpy(dtype=np.int32)
    valid_mask = make_valid_cell_mask((int(topology.n_rows), int(topology.n_cols)), val_rows, val_cols)

    train_labels = train_df["herd_type_label"].ne(NEGATIVE_LABEL).to_numpy(dtype=np.int8)
    val_labels = val_df["herd_type_label"].ne(NEGATIVE_LABEL).to_numpy(dtype=np.int8)
    train_positive_sites = extract_positive_sites(train_df, topology, train_cfg)
    val_positive_sites = extract_positive_sites(val_df, topology, train_cfg)

    all_features = np.vstack([X_train, X_val]).astype(np.float32, copy=False)
    all_rows = np.concatenate([train_rows, val_rows]).astype(np.int32, copy=False)
    all_cols = np.concatenate([train_cols, val_cols]).astype(np.int32, copy=False)

    return FoldPrepared(
        fold_id=fold_id,
        train_cfg=train_cfg,
        df=df,
        train_df=train_df,
        val_df=val_df,
        topology=topology,
        feature_columns=feature_columns,
        normalizer=normalizer,
        train_rows=train_rows,
        train_cols=train_cols,
        val_rows=val_rows,
        val_cols=val_cols,
        valid_mask=valid_mask,
        train_labels=train_labels,
        val_labels=val_labels,
        train_positive_sites=train_positive_sites,
        val_positive_sites=val_positive_sites,
        X_train=X_train,
        X_val=X_val,
        all_features=all_features,
        all_rows=all_rows,
        all_cols=all_cols,
    )


def masked_gaussian_smooth(prob_map: np.ndarray, valid_mask: np.ndarray | None, sigma_cells: float) -> np.ndarray:
    """Smooth probabilities without leaking mass into invalid cells."""
    values = np.asarray(prob_map, dtype=np.float32).copy()
    if valid_mask is not None:
        values[~valid_mask] = 0.0
    if sigma_cells <= 0.0:
        return values
    if not SCIPY_AVAILABLE or gaussian_filter is None:
        LOGGER.warning("Smoothing requested but scipy is unavailable; using unsmoothed probabilities")
        return values
    if valid_mask is None:
        return gaussian_filter(values, sigma=float(sigma_cells), mode="nearest")

    maskf = valid_mask.astype(np.float32, copy=False)
    num = gaussian_filter(values * maskf, sigma=float(sigma_cells), mode="nearest")
    den = gaussian_filter(maskf, sigma=float(sigma_cells), mode="nearest")
    smoothed = np.divide(num, np.maximum(den, 1e-6), out=np.zeros_like(num), where=den > 1e-6)
    smoothed[~valid_mask] = 0.0
    return smoothed.astype(np.float32, copy=False)


def probs_to_logits(prob: np.ndarray) -> np.ndarray:
    p = np.asarray(prob, dtype=np.float32)
    # Guard against NaN/inf from stitched maps before logit conversion.
    p = np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0)
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype(np.float32)


def sanitize_logits(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=30.0, neginf=-30.0)
    return np.clip(x, -30.0, 30.0)


def sanitize_probabilities(values: np.ndarray) -> np.ndarray:
    p = np.asarray(values, dtype=np.float64)
    p = np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0)
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def fit_calibrator(
    method: str,
    train_logits: np.ndarray,
    train_labels: np.ndarray,
):
    method = method.strip().lower()
    if method == "raw":
        return IdentityCalibrator()
    if not SKLEARN_AVAILABLE:
        raise RuntimeError("Calibration requested but sklearn is unavailable")
    logits = sanitize_logits(train_logits).reshape(-1)
    labels = np.asarray(train_labels, dtype=np.int8).reshape(-1)

    if method == "isotonic":
        probs = 1.0 / (1.0 + np.exp(-logits))
        probs = sanitize_probabilities(probs)
        model = IsotonicRegression(out_of_bounds="clip")
        model.fit(probs, labels)

        class IsoCalibrator:
            def transform(self, test_logits: np.ndarray) -> np.ndarray:
                x = sanitize_logits(test_logits)
                p = 1.0 / (1.0 + np.exp(-x))
                p = sanitize_probabilities(p)
                calibrated = model.predict(p)
                return sanitize_probabilities(calibrated).astype(np.float32)

        return IsoCalibrator()

    if method in {"platt", "logistic"}:
        lr = LogisticRegression(solver="lbfgs", max_iter=500)
        lr.fit(logits.reshape(-1, 1), labels)

        class PlattCalibrator:
            def transform(self, test_logits: np.ndarray) -> np.ndarray:
                x = sanitize_logits(test_logits).reshape(-1, 1)
                calibrated = lr.predict_proba(x)[:, 1]
                return sanitize_probabilities(calibrated).astype(np.float32)

        return PlattCalibrator()

    raise ValueError(f"Unsupported calibration method: {method}")


def filter_candidates_to_valid_mask(candidates: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Keep refined candidates only when nearest grid cell remains valid."""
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


def decode_candidates(
    *,
    prob_map: np.ndarray,
    offset_map: np.ndarray,
    threshold: float,
    min_distance_cells: float,
    sigma_cells: float,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    masked_prob = np.asarray(prob_map, dtype=np.float32).copy()
    if valid_mask is not None:
        masked_prob[~valid_mask] = 0.0

    used_prob = masked_gaussian_smooth(masked_prob, valid_mask, sigma_cells=sigma_cells)
    decode_prob = used_prob
    if valid_mask is not None:
        # Enforce peak-search support to valid cells only.
        decode_prob = used_prob.copy()
        decode_prob[~valid_mask] = -1.0

    raw_candidates = extract_candidates(
        decode_prob,
        offset_map,
        threshold=float(threshold),
        min_distance=float(min_distance_cells),
    )
    candidates = raw_candidates
    if valid_mask is not None:
        candidates = filter_candidates_to_valid_mask(raw_candidates, valid_mask)

    debug = {
        "raw_candidate_count_before_mask": float(len(raw_candidates)),
        "candidate_count_after_mask": float(len(candidates)),
        "invalid_candidates_removed": float(max(0, len(raw_candidates) - len(candidates))),
    }
    return candidates, debug


def one_to_one_matches(
    *,
    candidates: np.ndarray,
    positives: np.ndarray,
    grid_resolution_m: float,
    radius_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(candidates) == 0:
        return (
            np.zeros((0, 2), dtype=np.int64),
            np.arange(0, 0, dtype=np.int64),
            np.arange(len(positives), dtype=np.int64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((len(positives),), dtype=np.float64),
        )
    if len(positives) == 0:
        return (
            np.zeros((0, 2), dtype=np.int64),
            np.arange(len(candidates), dtype=np.int64),
            np.arange(0, 0, dtype=np.int64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )

    cand_rc = candidates[:, :2].astype(np.float64)
    true_rc = positives[:, :2].astype(np.float64)
    dist_m = np.sqrt(((cand_rc[:, None, :] - true_rc[None, :, :]) ** 2).sum(axis=2)) * float(grid_resolution_m)
    nearest_pred_dist = dist_m.min(axis=1)
    nearest_true_dist = dist_m.min(axis=0)

    if not SCIPY_AVAILABLE or linear_sum_assignment is None:
        # Greedy fallback if scipy is unavailable.
        order = np.argsort(-candidates[:, 2])
        used_true = np.zeros(len(positives), dtype=bool)
        pairs: list[tuple[int, int]] = []
        for pred_idx in order:
            true_idx = int(np.argmin(dist_m[pred_idx]))
            if used_true[true_idx]:
                continue
            if dist_m[pred_idx, true_idx] <= radius_m:
                used_true[true_idx] = True
                pairs.append((int(pred_idx), true_idx))
        pair_arr = np.asarray(pairs, dtype=np.int64) if pairs else np.zeros((0, 2), dtype=np.int64)
    else:
        cost = dist_m.copy()
        cost[cost > radius_m] = 1e12
        row_ind, col_ind = linear_sum_assignment(cost)
        valid = cost[row_ind, col_ind] <= radius_m
        if valid.any():
            pair_arr = np.column_stack([row_ind[valid], col_ind[valid]]).astype(np.int64)
        else:
            pair_arr = np.zeros((0, 2), dtype=np.int64)

    matched_pred = pair_arr[:, 0] if len(pair_arr) else np.asarray([], dtype=np.int64)
    matched_true = pair_arr[:, 1] if len(pair_arr) else np.asarray([], dtype=np.int64)

    unmatched_pred = np.setdiff1d(np.arange(len(candidates), dtype=np.int64), matched_pred, assume_unique=False)
    unmatched_true = np.setdiff1d(np.arange(len(positives), dtype=np.int64), matched_true, assume_unique=False)
    matched_dist_m = dist_m[matched_pred, matched_true] if len(pair_arr) else np.asarray([], dtype=np.float64)
    return pair_arr, unmatched_pred, unmatched_true, matched_dist_m, nearest_true_dist


def precision_recall_f1_from_pairs(
    *,
    n_matches: int,
    n_pred: int,
    n_true: int,
) -> tuple[float, float, float]:
    precision = float(n_matches / n_pred) if n_pred > 0 else 0.0
    recall = float(n_matches / n_true) if n_true > 0 else 0.0
    f1 = float(2 * precision * recall / max(precision + recall, 1e-12))
    return precision, recall, f1


def compute_metrics(
    *,
    prepared: FoldPrepared,
    dense_logits: np.ndarray,
    dense_prob: np.ndarray,
    dense_offsets: np.ndarray,
    patch_preds: np.ndarray,
    patch_trues: np.ndarray,
    candidates: np.ndarray,
    match_radius_m: float,
) -> tuple[dict[str, Any], dict[float, dict[str, float]], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cfg = prepared.train_cfg
    val_probs = dense_prob[prepared.val_rows, prepared.val_cols]
    location_metrics = evaluate_location_predictions(prepared.val_df, location_probability=val_probs, config=cfg)
    site_metrics = evaluate_site_metrics(
        candidates=candidates,
        val_positive_sites=prepared.val_positive_sites,
        config=cfg,
        patch_preds=patch_preds,
        patch_trues=patch_trues,
    )

    radii = (200.0, 400.0, 1000.0, 2000.0, 5000.0)
    by_radius: dict[float, dict[str, float]] = {}
    for radius_m in radii:
        pairs, _, _, _, _ = one_to_one_matches(
            candidates=candidates,
            positives=prepared.val_positive_sites,
            grid_resolution_m=cfg.grid_resolution_m,
            radius_m=radius_m,
        )
        precision, recall, f1 = precision_recall_f1_from_pairs(
            n_matches=int(len(pairs)),
            n_pred=int(len(candidates)),
            n_true=int(len(prepared.val_positive_sites)),
        )
        by_radius[radius_m] = {"precision": precision, "recall": recall, "f1": f1}

    pairs, unmatched_pred, unmatched_true, matched_dist_m, nearest_true_dist = one_to_one_matches(
        candidates=candidates,
        positives=prepared.val_positive_sites,
        grid_resolution_m=cfg.grid_resolution_m,
        radius_m=match_radius_m,
    )

    summary: dict[str, Any] = {
        "val_v3_score": float(site_metrics.get("v3_site_score", math.nan)),
        "val_ap": float(location_metrics.get("location_average_precision", math.nan)),
        "f1_2000m": float(site_metrics.get("site_f1_2000m", math.nan)),
        "median_nearest_distance_m": float(site_metrics.get("site_nearest_dist_median", math.nan)),
        "mean_nearest_distance_m": float(site_metrics.get("site_nearest_dist_mean", math.nan)),
        "predicted_candidate_count": float(len(candidates)),
        "actual_positive_cell_count": float(len(prepared.val_positive_sites)),
        "count_calibration_ratio": float(len(candidates) / max(1, len(prepared.val_positive_sites))),
        "patch_count_mae": float(site_metrics.get("patch_count_mae", math.nan)),
        "patch_count_rmse": float(site_metrics.get("patch_count_rmse", math.nan)),
        "patch_count_corr": float(site_metrics.get("patch_count_corr", math.nan)),
        "match_radius_m": float(match_radius_m),
        "matched_pairs_at_match_radius": float(len(pairs)),
    }
    for radius_m, vals in by_radius.items():
        tag = f"{int(radius_m)}m"
        summary[f"precision_{tag}"] = float(vals["precision"])
        summary[f"recall_{tag}"] = float(vals["recall"])
        summary[f"f1_{tag}"] = float(vals["f1"])

    # Mirror the exact names requested by the training logs.
    summary["dist_med"] = summary["median_nearest_distance_m"]
    summary["patch_count_mae"] = float(site_metrics.get("patch_count_mae", math.nan))
    summary["patch_count_rmse"] = float(site_metrics.get("patch_count_rmse", math.nan))
    summary["patch_count_corr"] = float(site_metrics.get("patch_count_corr", math.nan))

    return summary, by_radius, pairs, unmatched_pred, unmatched_true, matched_dist_m, nearest_true_dist


def _scatter_xy(ax, rows: np.ndarray, cols: np.ndarray, grid_resolution_m: float, **kwargs: Any) -> None:
    x = cols.astype(np.float64) * grid_resolution_m / 1000.0
    y = rows.astype(np.float64) * grid_resolution_m / 1000.0
    ax.scatter(x, y, **kwargs)


def save_plot_probability_heatmap(
    out_path: Path,
    *,
    dense_prob: np.ndarray,
    val_rows: np.ndarray,
    val_cols: np.ndarray,
    grid_resolution_m: float,
) -> None:
    if not MATPLOTLIB_AVAILABLE:
        return
    heat = np.full_like(dense_prob, np.nan, dtype=np.float32)
    heat[val_rows, val_cols] = dense_prob[val_rows, val_cols]
    fig, ax = plt.subplots(figsize=(10, 10))
    extent = (
        0.0,
        dense_prob.shape[1] * grid_resolution_m / 1000.0,
        0.0,
        dense_prob.shape[0] * grid_resolution_m / 1000.0,
    )
    im = ax.imshow(heat, origin="lower", cmap="viridis", extent=extent, interpolation="nearest")
    fig.colorbar(im, ax=ax, label="Predicted probability")
    ax.set_title("Held-out fold probability heatmap")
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
    _scatter_xy(ax, rows, cols, grid_resolution_m, s=size, alpha=0.7, marker=marker, c=color, label=label)
    ax.set_title(title)
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_aspect("equal", adjustable="box")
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
        _scatter_xy(ax, true_rows, true_cols, grid_resolution_m, s=8.0, alpha=0.4, marker="o", c="tab:blue", label="Actual positive cells")
    if len(pred_rows):
        _scatter_xy(ax, pred_rows, pred_cols, grid_resolution_m, s=20.0, alpha=0.7, marker="x", c="tab:red", label="Predicted candidates")
    ax.set_title(title)
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_aspect("equal", adjustable="box")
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
        _scatter_xy(
            ax,
            matched_pred[:, 0],
            matched_pred[:, 1],
            grid_resolution_m,
            s=22.0,
            alpha=0.8,
            marker="x",
            c="tab:green",
            label="Matched predictions",
        )
    if len(unmatched_pred):
        up = candidates[unmatched_pred, :2]
        _scatter_xy(ax, up[:, 0], up[:, 1], grid_resolution_m, s=20.0, alpha=0.8, marker="x", c="tab:red", label="Unmatched predictions")
    if len(unmatched_true):
        ut = positives[unmatched_true, :2]
        _scatter_xy(ax, ut[:, 0], ut[:, 1], grid_resolution_m, s=12.0, alpha=0.6, marker="o", c="tab:blue", label="Unmatched actual positives")

    ax.set_title(f"Matched vs unmatched (radius={match_radius_m:.0f} m)")
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_aspect("equal", adjustable="box")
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
    if len(candidates) > 0:
        order = np.argsort(-candidates[:, 2])
        keep = order[: max(1, min(int(top_n), len(order)))]
        top = candidates[keep]
    else:
        top = np.zeros((0, 3), dtype=np.float32)

    fig, ax = plt.subplots(figsize=(10, 10))
    if len(positives):
        _scatter_xy(ax, positives[:, 0], positives[:, 1], grid_resolution_m, s=8.0, alpha=0.35, marker="o", c="tab:blue", label="Actual positive cells")
    if len(top):
        sizes = np.clip(12.0 + top[:, 2] * 48.0, 10.0, 70.0)
        x = top[:, 1].astype(np.float64) * grid_resolution_m / 1000.0
        y = top[:, 0].astype(np.float64) * grid_resolution_m / 1000.0
        ax.scatter(x, y, s=sizes, alpha=0.75, marker="x", c="tab:orange", label=f"Top {len(top)} predicted peaks")
    ax.set_title("Top predicted peaks vs actual positives")
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_zoom_maps(
    out_dir: Path,
    *,
    candidates: np.ndarray,
    positives: np.ndarray,
    grid_resolution_m: float,
    n_regions: int,
    window_cells: int,
) -> list[Path]:
    written: list[Path] = []
    if not MATPLOTLIB_AVAILABLE:
        return written
    if len(positives) == 0:
        return written

    rows = positives[:, 0].astype(np.int32)
    cols = positives[:, 1].astype(np.int32)
    row_min, row_max = int(rows.min()), int(rows.max())
    col_min, col_max = int(cols.min()), int(cols.max())
    if row_max <= row_min or col_max <= col_min:
        return written

    bin_size = max(20, window_cells // 2)
    r_bin = (rows - row_min) // bin_size
    c_bin = (cols - col_min) // bin_size
    density = pd.Series(1, index=pd.MultiIndex.from_arrays([r_bin, c_bin])).groupby(level=[0, 1]).sum()
    top_bins = density.sort_values(ascending=False).head(max(1, n_regions))

    for idx, ((rb, cb), _) in enumerate(top_bins.items(), start=1):
        center_r = row_min + int(rb) * bin_size + bin_size // 2
        center_c = col_min + int(cb) * bin_size + bin_size // 2
        half = max(20, window_cells // 2)
        r0, r1 = center_r - half, center_r + half
        c0, c1 = center_c - half, center_c + half

        true_mask = (positives[:, 0] >= r0) & (positives[:, 0] <= r1) & (positives[:, 1] >= c0) & (positives[:, 1] <= c1)
        pred_mask = np.zeros(0, dtype=bool)
        if len(candidates):
            pred_mask = (candidates[:, 0] >= r0) & (candidates[:, 0] <= r1) & (candidates[:, 1] >= c0) & (candidates[:, 1] <= c1)

        fig, ax = plt.subplots(figsize=(8, 8))
        if true_mask.any():
            local_true = positives[true_mask]
            _scatter_xy(ax, local_true[:, 0], local_true[:, 1], grid_resolution_m, s=14.0, alpha=0.6, marker="o", c="tab:blue", label="Actual")
        if len(candidates) and pred_mask.any():
            local_pred = candidates[pred_mask]
            _scatter_xy(ax, local_pred[:, 0], local_pred[:, 1], grid_resolution_m, s=24.0, alpha=0.75, marker="x", c="tab:red", label="Pred")

        ax.set_title(f"Dense region zoom {idx}")
        ax.set_xlabel("X (km)")
        ax.set_ylabel("Y (km)")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="best")
        fig.tight_layout()
        out_path = out_dir / f"zoom_dense_region_{idx}.png"
        fig.savefig(out_path, dpi=220)
        plt.close(fig)
        written.append(out_path)

    return written


def tune_decoding_params(
    *,
    train_prob_map: np.ndarray,
    train_offsets: np.ndarray,
    train_positive_sites: np.ndarray,
    grid_resolution_m: float,
    match_radius_m: float,
    threshold_candidates: tuple[float, ...],
    sigma_candidates: tuple[float, ...],
    nms_min_distance_candidates: tuple[float, ...],
    train_valid_mask: np.ndarray,
) -> tuple[float, float, float]:
    best_score = -math.inf
    best = (0.10, 0.0, 3.0)
    for sigma in sigma_candidates:
        for threshold in threshold_candidates:
            for nms in nms_min_distance_candidates:
                cands, _ = decode_candidates(
                    prob_map=train_prob_map,
                    offset_map=train_offsets,
                    threshold=float(threshold),
                    min_distance_cells=float(nms),
                    sigma_cells=float(sigma),
                    valid_mask=train_valid_mask,
                )
                pairs, _, _, _, _ = one_to_one_matches(
                    candidates=cands,
                    positives=train_positive_sites,
                    grid_resolution_m=grid_resolution_m,
                    radius_m=match_radius_m,
                )
                precision, recall, f1 = precision_recall_f1_from_pairs(
                    n_matches=int(len(pairs)),
                    n_pred=int(len(cands)),
                    n_true=int(len(train_positive_sites)),
                )
                score = f1 + 1e-3 * precision + 1e-4 * recall
                if score > best_score:
                    best_score = score
                    best = (float(threshold), float(sigma), float(nms))
    return best


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")


def run_fold_evaluation(
    *,
    checkpoint_path: Path,
    eval_cfg: EvalMapsConfig,
    fold_id: int,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = load_trusted_checkpoint(checkpoint_path, map_location=device)
    model = load_model_from_checkpoint(checkpoint, device=device)
    prepared = prepare_fold_data(checkpoint=checkpoint, eval_cfg=eval_cfg, fold_id=fold_id)

    center_weight = make_gaussian_center_weight(prepared.train_cfg.patch_size, prepared.train_cfg.center_weight_sigma_fraction)

    val_pred = predict_validation_stitched_v3(
        model,
        all_features=prepared.all_features,
        all_rows=prepared.all_rows,
        all_cols=prepared.all_cols,
        validation_rows=prepared.val_rows,
        validation_cols=prepared.val_cols,
        topology=prepared.topology,
        config=prepared.train_cfg,
        center_weight=center_weight,
        val_positive_sites=prepared.val_positive_sites,
        device=device,
    )

    calibration = CalibrationBundle(
        enabled=False,
        method="raw",
        threshold=float(prepared.train_cfg.candidate_prob_threshold),
        sigma=0.0,
        nms_min_distance=3.0,
    )

    if eval_cfg.enable_calibration:
        LOGGER.info("Fold %s calibration enabled (%s)", fold_id, eval_cfg.calibration_method)
        train_valid_mask = make_valid_cell_mask(
            (int(prepared.topology.n_rows), int(prepared.topology.n_cols)),
            prepared.train_rows,
            prepared.train_cols,
        )
        train_pred = predict_validation_stitched_v3(
            model,
            all_features=prepared.X_train,
            all_rows=prepared.train_rows,
            all_cols=prepared.train_cols,
            validation_rows=prepared.train_rows,
            validation_cols=prepared.train_cols,
            topology=prepared.topology,
            config=prepared.train_cfg,
            center_weight=center_weight,
            val_positive_sites=prepared.train_positive_sites,
            device=device,
        )

        calibrator = fit_calibrator(
            eval_cfg.calibration_method,
            train_logits=train_pred["validation_logits"],
            train_labels=prepared.train_labels,
        )
        val_logit_map = probs_to_logits(val_pred["dense_prob"])
        val_prob_map = calibrator.transform(val_logit_map.reshape(-1)).reshape(val_pred["dense_prob"].shape)
        val_prob_map = sanitize_probabilities(val_prob_map).astype(np.float32, copy=False)

        threshold = float(prepared.train_cfg.candidate_prob_threshold)
        sigma = 0.0
        nms = 3.0
        if eval_cfg.tune_decoding:
            train_logit_map = probs_to_logits(train_pred["dense_prob"])
            train_prob_map = calibrator.transform(train_logit_map.reshape(-1)).reshape(train_pred["dense_prob"].shape)
            train_prob_map = sanitize_probabilities(train_prob_map).astype(np.float32, copy=False)
            threshold, sigma, nms = tune_decoding_params(
                train_prob_map=train_prob_map,
                train_offsets=train_pred["dense_offsets"],
                train_positive_sites=prepared.train_positive_sites,
                grid_resolution_m=prepared.train_cfg.grid_resolution_m,
                match_radius_m=eval_cfg.match_radius_m,
                threshold_candidates=eval_cfg.threshold_candidates,
                sigma_candidates=eval_cfg.sigma_candidates,
                nms_min_distance_candidates=eval_cfg.nms_min_distance_candidates,
                train_valid_mask=train_valid_mask,
            )

        calibration = CalibrationBundle(
            enabled=True,
            method=eval_cfg.calibration_method,
            threshold=float(threshold),
            sigma=float(sigma),
            nms_min_distance=float(nms),
        )
        dense_prob = val_prob_map.astype(np.float32, copy=False)
    else:
        dense_prob = sanitize_probabilities(val_pred["dense_prob"]).astype(np.float32, copy=False)

    candidates, decode_debug = decode_candidates(
        prob_map=dense_prob,
        offset_map=val_pred["dense_offsets"],
        threshold=calibration.threshold,
        sigma_cells=calibration.sigma,
        min_distance_cells=calibration.nms_min_distance,
        valid_mask=prepared.valid_mask,
    )

    summary_metrics, by_radius, pair_idx, unmatched_pred, unmatched_true, matched_dist_m, nearest_true_dist = compute_metrics(
        prepared=prepared,
        dense_logits=val_pred["validation_logits"],
        dense_prob=dense_prob,
        dense_offsets=val_pred["dense_offsets"],
        patch_preds=val_pred["patch_preds"],
        patch_trues=val_pred["patch_trues"],
        candidates=candidates,
        match_radius_m=eval_cfg.match_radius_m,
    )
    summary_metrics = dict(summary_metrics)

    out_root = eval_cfg.output_dir / eval_cfg.run_name / f"fold_{fold_id}"
    out_root.mkdir(parents=True, exist_ok=True)

    # Required table artifacts.
    cand_df = pd.DataFrame(
        {
            "pred_idx": np.arange(len(candidates), dtype=np.int64),
            "grid_row": candidates[:, 0] if len(candidates) else np.asarray([], dtype=np.float32),
            "grid_col": candidates[:, 1] if len(candidates) else np.asarray([], dtype=np.float32),
            "score": candidates[:, 2] if len(candidates) else np.asarray([], dtype=np.float32),
        }
    )
    cand_df["x_m"] = cand_df["grid_col"] * float(prepared.train_cfg.grid_resolution_m)
    cand_df["y_m"] = cand_df["grid_row"] * float(prepared.train_cfg.grid_resolution_m)
    cand_df.to_csv(out_root / "predicted_candidates.csv", index=False)

    positives = prepared.val_positive_sites
    truth_df = pd.DataFrame(
        {
            "true_idx": np.arange(len(positives), dtype=np.int64),
            "grid_row": positives[:, 0] if len(positives) else np.asarray([], dtype=np.float32),
            "grid_col": positives[:, 1] if len(positives) else np.asarray([], dtype=np.float32),
            "site_weight": positives[:, 2] if len(positives) else np.asarray([], dtype=np.float32),
        }
    )
    truth_df["x_m"] = truth_df["grid_col"] * float(prepared.train_cfg.grid_resolution_m)
    truth_df["y_m"] = truth_df["grid_row"] * float(prepared.train_cfg.grid_resolution_m)
    truth_df.to_csv(out_root / "actual_positive_cells.csv", index=False)

    if len(pair_idx):
        pairs_df = pd.DataFrame(
            {
                "pred_idx": pair_idx[:, 0],
                "true_idx": pair_idx[:, 1],
                "distance_m": matched_dist_m,
                "pred_grid_row": candidates[pair_idx[:, 0], 0],
                "pred_grid_col": candidates[pair_idx[:, 0], 1],
                "true_grid_row": positives[pair_idx[:, 1], 0],
                "true_grid_col": positives[pair_idx[:, 1], 1],
            }
        )
    else:
        pairs_df = pd.DataFrame(
            columns=["pred_idx", "true_idx", "distance_m", "pred_grid_row", "pred_grid_col", "true_grid_row", "true_grid_col"]
        )
    pairs_df.to_csv(out_root / "matched_pairs.csv", index=False)

    # Required map artifacts.
    if not MATPLOTLIB_AVAILABLE:
        LOGGER.warning("Matplotlib unavailable, PNG map export is skipped: %s", MATPLOTLIB_IMPORT_ERROR)
    else:
        save_plot_probability_heatmap(
            out_root / "heldout_probability_heatmap.png",
            dense_prob=dense_prob,
            val_rows=prepared.val_rows,
            val_cols=prepared.val_cols,
            grid_resolution_m=prepared.train_cfg.grid_resolution_m,
        )
        save_plot_points_only(
            out_root / "heldout_actual_positive_cells.png",
            rows=positives[:, 0] if len(positives) else np.asarray([], dtype=np.float32),
            cols=positives[:, 1] if len(positives) else np.asarray([], dtype=np.float32),
            grid_resolution_m=prepared.train_cfg.grid_resolution_m,
            title="Held-out actual positive grid cells",
            label="Actual positive cells",
            color="tab:blue",
            marker="o",
            size=10.0,
        )
        save_plot_points_only(
            out_root / "heldout_predicted_candidates.png",
            rows=candidates[:, 0] if len(candidates) else np.asarray([], dtype=np.float32),
            cols=candidates[:, 1] if len(candidates) else np.asarray([], dtype=np.float32),
            grid_resolution_m=prepared.train_cfg.grid_resolution_m,
            title="Held-out predicted candidates",
            label="Predicted candidates",
            color="tab:red",
            marker="x",
            size=20.0,
        )
        save_plot_overlay(
            out_root / "heldout_predicted_vs_actual.png",
            pred_rows=candidates[:, 0] if len(candidates) else np.asarray([], dtype=np.float32),
            pred_cols=candidates[:, 1] if len(candidates) else np.asarray([], dtype=np.float32),
            true_rows=positives[:, 0] if len(positives) else np.asarray([], dtype=np.float32),
            true_cols=positives[:, 1] if len(positives) else np.asarray([], dtype=np.float32),
            grid_resolution_m=prepared.train_cfg.grid_resolution_m,
            title="Held-out: predicted candidates vs actual positive cells",
        )
        save_plot_matched_unmatched(
            out_root / "heldout_matched_vs_unmatched.png",
            candidates=candidates,
            positives=positives,
            pair_indices=pair_idx,
            unmatched_pred=unmatched_pred,
            unmatched_true=unmatched_true,
            grid_resolution_m=prepared.train_cfg.grid_resolution_m,
            match_radius_m=eval_cfg.match_radius_m,
        )
        save_plot_top_peaks(
            out_root / "heldout_top_peaks_vs_actual.png",
            candidates=candidates,
            positives=positives,
            grid_resolution_m=prepared.train_cfg.grid_resolution_m,
            top_n=eval_cfg.top_peaks_n,
        )
        if eval_cfg.save_zoom_maps:
            save_zoom_maps(
                out_root,
                candidates=candidates,
                positives=positives,
                grid_resolution_m=prepared.train_cfg.grid_resolution_m,
                n_regions=eval_cfg.zoom_region_count,
                window_cells=eval_cfg.zoom_window_cells,
            )

    summary_metrics["fold_id"] = float(fold_id)
    summary_metrics["calibration_enabled"] = float(calibration.enabled)
    summary_metrics["decode_threshold"] = float(calibration.threshold)
    summary_metrics["decode_sigma_cells"] = float(calibration.sigma)
    summary_metrics["decode_nms_min_distance_cells"] = float(calibration.nms_min_distance)
    summary_metrics["heldout_positive_cells"] = float(len(positives))
    summary_metrics["raw_candidate_count_before_mask"] = float(decode_debug["raw_candidate_count_before_mask"])
    summary_metrics["candidate_count_after_mask"] = float(decode_debug["candidate_count_after_mask"])
    summary_metrics["invalid_candidates_removed"] = float(decode_debug["invalid_candidates_removed"])
    summary_metrics["valid_cell_fraction"] = float(prepared.valid_mask.mean())

    write_json(out_root / "summary_metrics.json", summary_metrics)
    pd.DataFrame([summary_metrics]).to_csv(out_root / "summary_metrics.csv", index=False)

    details = {
        "fold_id": fold_id,
        "checkpoint": str(checkpoint_path),
        "training_table": str(prepared.train_cfg.training_table),
        "fold_assignment_path": str(default_fold_assignment_path(make_benchmark_config(prepared.train_cfg))),
        "match_radius_m": eval_cfg.match_radius_m,
        "calibration": asdict(calibration),
        "metrics": summary_metrics,
        "metrics_by_radius": {str(int(k)): v for k, v in by_radius.items()},
        "artifact_dir": str(out_root),
        "artifacts": {
            "predicted_candidates_csv": str(out_root / "predicted_candidates.csv"),
            "actual_positive_cells_csv": str(out_root / "actual_positive_cells.csv"),
            "matched_pairs_csv": str(out_root / "matched_pairs.csv"),
            "summary_metrics_json": str(out_root / "summary_metrics.json"),
            "summary_metrics_csv": str(out_root / "summary_metrics.csv"),
            "heldout_probability_heatmap_png": str(out_root / "heldout_probability_heatmap.png"),
            "heldout_actual_positive_cells_png": str(out_root / "heldout_actual_positive_cells.png"),
            "heldout_predicted_candidates_png": str(out_root / "heldout_predicted_candidates.png"),
            "heldout_predicted_vs_actual_png": str(out_root / "heldout_predicted_vs_actual.png"),
            "heldout_matched_vs_unmatched_png": str(out_root / "heldout_matched_vs_unmatched.png"),
            "heldout_top_peaks_vs_actual_png": str(out_root / "heldout_top_peaks_vs_actual.png"),
        },
        "notes": {
            "eval_only": True,
            "no_training_performed": True,
            "heldout_logic": "Uses v3a fold assignments and make_fold_masks split logic.",
            "ground_truth_sites": "Positive held-out grid-cell centers from v3a extract_positive_sites.",
            "decoding": "Uses v3a extract_candidates with optional train-side-only calibration/tuning.",
        },
    }
    write_json(out_root / "evaluation_details.json", details)
    return details


def run_evaluation(eval_cfg: EvalMapsConfig) -> dict[str, Any]:
    set_random_seed(eval_cfg.random_seed)
    device = select_torch_device()
    all_results: list[dict[str, Any]] = []

    for fold_id in eval_cfg.fold_ids:
        if eval_cfg.checkpoint is not None:
            checkpoint_path = eval_cfg.checkpoint
        else:
            checkpoint_path = discover_checkpoint_for_fold(eval_cfg.checkpoint_root, fold_id)

        LOGGER.info("Evaluating fold %s using checkpoint %s", fold_id, checkpoint_path)
        result = run_fold_evaluation(
            checkpoint_path=checkpoint_path,
            eval_cfg=eval_cfg,
            fold_id=fold_id,
            device=device,
        )
        all_results.append(result)

    aggregate_rows = [result.get("metrics", {}) for result in all_results]
    aggregate_df = pd.DataFrame(aggregate_rows)
    aggregate_out = eval_cfg.output_dir / eval_cfg.run_name
    aggregate_out.mkdir(parents=True, exist_ok=True)
    if not aggregate_df.empty:
        aggregate_df.to_csv(aggregate_out / "all_folds_summary_metrics.csv", index=False)

    payload = {
        "run_name": eval_cfg.run_name,
        "output_dir": str(aggregate_out),
        "fold_ids": list(eval_cfg.fold_ids),
        "device": str(device),
        "results": all_results,
    }
    write_json(aggregate_out / "evaluation_run_summary.json", payload)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluation-only held-out-fold maps for v3a checkpoints: "
            "probability maps, predicted candidates, actual positive grid cells, and matching overlays."
        )
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to a trained v3a checkpoint. If unset, auto-discover by fold.")
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT, help="Root used for auto-discovering fold checkpoints.")
    parser.add_argument("--fold-ids", default="0", help="Comma-separated held-out fold IDs, e.g. 0 or 0,2,4")
    parser.add_argument("--run-name", default="eval_maps_calib_and_tune")
    parser.add_argument("--match-radius-m", type=float, default=2000.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--training-table", type=Path, default=None)
    parser.add_argument("--fold-assignment-path", type=Path, default=None)

    parser.add_argument("--enable-calibration", type=parse_bool, default=True, help="true/false")
    parser.add_argument("--calibration-method", choices=("isotonic", "platt"), default="isotonic")
    parser.add_argument("--tune-decoding", type=parse_bool, default=True, help="Train-side-only threshold/smoothing/NMS tuning")
    parser.add_argument("--threshold-candidates", default="0.05,0.08,0.10,0.12,0.15")
    parser.add_argument("--sigma-candidates", default="0.0,0.5,1.0,2.0")
    parser.add_argument("--nms-min-distance-candidates", default="2,3,4,5,8")

    parser.add_argument("--top-peaks-n", type=int, default=500)
    parser.add_argument("--save-zoom-maps", type=parse_bool, default=False, help="true/false")
    parser.add_argument("--zoom-region-count", type=int, default=3)
    parser.add_argument("--zoom-window-cells", type=int, default=220)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser


def config_from_args(args: argparse.Namespace) -> EvalMapsConfig:
    return EvalMapsConfig(
        checkpoint=args.checkpoint,
        checkpoint_root=args.checkpoint_root,
        output_dir=args.output_dir,
        run_name=str(args.run_name),
        fold_ids=parse_csv_ints(args.fold_ids),
        match_radius_m=float(args.match_radius_m),
        training_table=args.training_table,
        fold_assignment_path=args.fold_assignment_path,
        enable_calibration=bool(args.enable_calibration),
        calibration_method=str(args.calibration_method),
        tune_decoding=bool(args.tune_decoding),
        threshold_candidates=parse_csv_floats(args.threshold_candidates),
        sigma_candidates=parse_csv_floats(args.sigma_candidates),
        nms_min_distance_candidates=parse_csv_floats(args.nms_min_distance_candidates),
        top_peaks_n=int(args.top_peaks_n),
        save_zoom_maps=bool(args.save_zoom_maps),
        zoom_region_count=int(args.zoom_region_count),
        zoom_window_cells=int(args.zoom_window_cells),
        random_seed=int(args.random_seed),
    )


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    summary = run_evaluation(cfg)
    print(json.dumps(to_jsonable(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

