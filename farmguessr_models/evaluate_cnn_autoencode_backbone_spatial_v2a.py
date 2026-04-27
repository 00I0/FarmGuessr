from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable
import numpy as np
import pandas as pd
import torch

# Make repo imports work when this script lives outside the project tree.
SCRIPT_PATH = Path(__file__).resolve()
CANDIDATE_ROOTS = [Path.cwd(), *SCRIPT_PATH.parents]
for root in CANDIDATE_ROOTS:
    if (root / "farmguessr_models").exists() and str(root) not in sys.path:
        sys.path.insert(0, str(root))

from farmguessr_ml.benchmark import (  # type: ignore
    NEGATIVE_LABEL,
    build_spatial_topology,
    get_or_create_fold_assignments,
    load_training_table,
    make_fold_masks,
)
from farmguessr_models.cnn_autoencode_backbone_spatial_v2 import (  # type: ignore
    AutoencoderBackboneLocationModelV2,
)
from farmguessr_models.cnn_autoencode_backbone_spatial_v2a import (  # type: ignore
    AutoencoderBackboneLocationModelV2a,
    LocationBackboneConfig,
    evaluate_location_predictions,
    fit_feature_normalizer,
    load_pretrained_encoder,
    load_trusted_checkpoint,
    make_benchmark_config,
    make_prediction_frame,
    model_kwargs_from_config,
    predict_validation_stitched,
    select_feature_columns,
    set_random_seed,
    sigmoid_np,
    to_jsonable,
    transform_features,
)
from farmguessr_representation.torch_cnn_autoencoder_v5 import select_torch_device  # type: ignore

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = SCRIPT_PATH.parents[1]
DEFAULT_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "cnn_autoencode_backbone_spatial_v2a"
    / "dev"
    / "fold_0"
    / "best_by_validation_ap.pt"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cnn_autoencode_backbone_spatial_v2a" / "dev" / "evaluation"
DEFAULT_MPLCONFIGDIR = PROJECT_ROOT / "outputs" / ".matplotlib"
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_MPLCONFIGDIR))
DEFAULT_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)

try:
    from scipy import ndimage, optimize
    from scipy.spatial import cKDTree
    SCIPY_AVAILABLE = True
except Exception:  # pragma: no cover - optional
    ndimage = None
    optimize = None
    cKDTree = None
    SCIPY_AVAILABLE = False

try:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, precision_recall_curve
    from sklearn.neighbors import NearestNeighbors
    SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover - optional
    IsotonicRegression = None
    LogisticRegression = None
    average_precision_score = None
    balanced_accuracy_score = None
    f1_score = None
    precision_recall_curve = None
    NearestNeighbors = None
    SKLEARN_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
    MATPLOTLIB_IMPORT_ERROR: str | None = None
except Exception:  # pragma: no cover - optional
    plt = None
    MATPLOTLIB_AVAILABLE = False
    MATPLOTLIB_IMPORT_ERROR = "matplotlib is not installed or could not be imported"


@dataclass
class EvalConfig:
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH
    output_dir: Path = DEFAULT_OUTPUT_DIR
    fold_id: int | None = None
    training_table: Path | None = None
    fold_assignment_path: Path | None = None
    calibration_methods: tuple[str, ...] = ("raw", "temperature", "platt", "isotonic")
    calibration_max_samples: int = 500_000
    threshold_objectives: tuple[str, ...] = ("f1", "balanced_accuracy", "prevalence_match")
    threshold_precision_floor: float = 0.50
    radii_m: tuple[float, ...] = (200.0, 400.0, 1000.0, 2000.0, 5000.0)
    top_budgets: tuple[int, ...] = (100, 500, 1000, 5000)
    local_max_enable: bool = True
    local_max_sigma_cells: tuple[float, ...] = (0.0, 1.0, 2.0)
    local_max_min_distance_cells: tuple[int, ...] = (1, 2, 3, 5, 8, 10)
    local_max_threshold_quantiles: tuple[float, ...] = (0.99, 0.995, 0.997, 0.999, 0.9995)
    local_max_objective_radius_m: float = 1000.0
    local_max_max_candidates_multiplier: float = 2.0
    save_maps: bool = True
    save_predictions: bool = True
    top_map_budget_mode: str = "P"  # or integer string
    random_seed: int = 42


@dataclass
class SplitPredictionBundle:
    rows: np.ndarray
    cols: np.ndarray
    logits: np.ndarray
    probs: np.ndarray
    labels: np.ndarray
    dataframe: pd.DataFrame


@dataclass
class CalibratorResult:
    name: str
    transform_logits: Callable[[np.ndarray], np.ndarray]
    metadata: dict[str, Any]


@dataclass
class CandidateSet:
    name: str
    rows: np.ndarray
    cols: np.ndarray
    scores: np.ndarray
    metadata: dict[str, Any]


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_tuple(text: str, cast: Callable[[str], Any]) -> tuple[Any, ...]:
    if not text:
        return tuple()
    return tuple(cast(part.strip()) for part in text.split(",") if part.strip())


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
        if value is not None:
            defaults[key] = Path(value)
    for key in tuple_fields:
        value = defaults.get(key)
        if value is not None and not isinstance(value, tuple):
            defaults[key] = tuple(value)
    if defaults.get("selected_fold_ids") is None:
        defaults["selected_fold_ids"] = None
    return LocationBackboneConfig(**defaults)


def eval_config_from_args(args: argparse.Namespace) -> EvalConfig:
    return EvalConfig(
        checkpoint_path=Path(args.checkpoint_path),
        output_dir=Path(args.output_dir),
        fold_id=args.fold_id,
        training_table=Path(args.training_table) if args.training_table else None,
        fold_assignment_path=Path(args.fold_assignment_path) if args.fold_assignment_path else None,
        calibration_methods=parse_tuple(args.calibration_methods, str),
        calibration_max_samples=int(args.calibration_max_samples),
        threshold_objectives=parse_tuple(args.threshold_objectives, str),
        threshold_precision_floor=float(args.threshold_precision_floor),
        radii_m=parse_tuple(args.radii_m, float),
        top_budgets=parse_tuple(args.top_budgets, int),
        local_max_enable=bool(args.local_max_enable),
        local_max_sigma_cells=parse_tuple(args.local_max_sigma_cells, float),
        local_max_min_distance_cells=parse_tuple(args.local_max_min_distance_cells, int),
        local_max_threshold_quantiles=parse_tuple(args.local_max_threshold_quantiles, float),
        local_max_objective_radius_m=float(args.local_max_objective_radius_m),
        local_max_max_candidates_multiplier=float(args.local_max_max_candidates_multiplier),
        save_maps=bool(args.save_maps),
        save_predictions=bool(args.save_predictions),
        top_map_budget_mode=str(args.top_map_budget_mode),
        random_seed=int(args.random_seed),
    )


def pick_device() -> torch.device:
    return select_torch_device()


def load_model_from_checkpoint(
    checkpoint: dict[str, Any],
    device: torch.device,
) -> AutoencoderBackboneLocationModelV2 | AutoencoderBackboneLocationModelV2a:
    ckpt_cfg = config_from_checkpoint(checkpoint)
    feature_columns = tuple(checkpoint["feature_columns"])
    model_kwargs = model_kwargs_from_config(
        ckpt_cfg,
        feature_channels=len(feature_columns),
        checkpoint=checkpoint,
    )
    checkpoint_format = str(checkpoint.get("format", ""))
    if checkpoint_format == "farmguessr_cnn_autoencode_backbone_spatial_v2":
        model = AutoencoderBackboneLocationModelV2(**model_kwargs).to(device)
    else:
        model = AutoencoderBackboneLocationModelV2a(**model_kwargs).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def prepare_fold_data(
    checkpoint: dict[str, Any],
    device: torch.device,
    eval_cfg: EvalConfig,
) -> dict[str, Any]:
    train_cfg = config_from_checkpoint(checkpoint)
    if eval_cfg.training_table is not None:
        train_cfg.training_table = eval_cfg.training_table
    if eval_cfg.fold_assignment_path is not None:
        train_cfg.fold_assignment_path = eval_cfg.fold_assignment_path
    fold_id = int(eval_cfg.fold_id if eval_cfg.fold_id is not None else checkpoint.get("fold_id", 0))

    df = load_training_table(train_cfg.training_table)
    feature_columns = select_feature_columns(df, config=train_cfg, checkpoint=checkpoint)
    benchmark_cfg = make_benchmark_config(train_cfg)
    folds = get_or_create_fold_assignments(df, benchmark_cfg)
    masks = make_fold_masks(df, folds, benchmark_cfg, fold_id)
    topology = build_spatial_topology(df, masks, benchmark_cfg)
    if topology is None:
        raise RuntimeError("Spatial topology was not created")

    train_df = df.loc[masks.train_mask].copy()
    val_df = df.loc[masks.validation_mask].copy()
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

    train_labels = train_df["herd_type_label"].ne(NEGATIVE_LABEL).to_numpy(dtype=np.int8)
    val_labels = val_df["herd_type_label"].ne(NEGATIVE_LABEL).to_numpy(dtype=np.int8)

    all_features = np.vstack([X_train, X_val]).astype(np.float32, copy=False)
    all_rows = np.concatenate([train_rows, val_rows]).astype(np.int32, copy=False)
    all_cols = np.concatenate([train_cols, val_cols]).astype(np.int32, copy=False)

    return {
        "train_cfg": train_cfg,
        "fold_id": fold_id,
        "df": df,
        "folds": folds,
        "masks": masks,
        "topology": topology,
        "feature_columns": feature_columns,
        "train_df": train_df,
        "val_df": val_df,
        "train_rows": train_rows,
        "train_cols": train_cols,
        "val_rows": val_rows,
        "val_cols": val_cols,
        "train_labels": train_labels,
        "val_labels": val_labels,
        "X_train": X_train,
        "X_val": X_val,
        "all_features": all_features,
        "all_rows": all_rows,
        "all_cols": all_cols,
    }


def predict_split(
    model: AutoencoderBackboneLocationModelV2 | AutoencoderBackboneLocationModelV2a,
    *,
    split_df: pd.DataFrame,
    split_rows: np.ndarray,
    split_cols: np.ndarray,
    split_labels: np.ndarray,
    prepared: dict[str, Any],
    device: torch.device,
    all_features: np.ndarray,
    all_rows: np.ndarray,
    all_cols: np.ndarray,
) -> SplitPredictionBundle:
    cfg: LocationBackboneConfig = prepared["train_cfg"]
    from farmguessr_models.cnn_autoencode_backbone_spatial_v2a import make_gaussian_center_weight  # type: ignore

    center_weight = make_gaussian_center_weight(cfg.patch_size, cfg.center_weight_sigma_fraction)
    logits, probs = predict_validation_stitched(
        model,
        all_features=all_features,
        all_rows=all_rows,
        all_cols=all_cols,
        validation_rows=split_rows,
        validation_cols=split_cols,
        topology=prepared["topology"],
        config=cfg,
        center_weight=center_weight,
        device=device,
    )
    pred_df = make_prediction_frame(
        validation=split_df,
        fold_id=int(prepared["fold_id"]),
        logits=logits,
        probability=probs,
    )
    return SplitPredictionBundle(
        rows=split_rows,
        cols=split_cols,
        logits=logits,
        probs=probs,
        labels=split_labels.astype(np.int8, copy=False),
        dataframe=pred_df,
    )


def maybe_subsample(scores: np.ndarray, labels: np.ndarray, max_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if len(scores) <= max_samples:
        return scores, labels
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(labels > 0)
    neg_idx = np.flatnonzero(labels <= 0)
    pos_take = min(len(pos_idx), max_samples // 2)
    neg_take = max_samples - pos_take
    chosen = np.concatenate([
        rng.choice(pos_idx, size=pos_take, replace=False) if pos_take > 0 else np.asarray([], dtype=np.int64),
        rng.choice(neg_idx, size=min(len(neg_idx), neg_take), replace=False) if neg_take > 0 else np.asarray([], dtype=np.int64),
    ])
    rng.shuffle(chosen)
    return scores[chosen], labels[chosen]


def fit_temperature(train_logits: np.ndarray, train_labels: np.ndarray) -> CalibratorResult:
    if not SCIPY_AVAILABLE or optimize is None:
        return CalibratorResult("temperature_unavailable", lambda x: x, {"available": False})

    logits = train_logits.astype(np.float64, copy=False)
    labels = train_labels.astype(np.float64, copy=False)

    def objective(log_temp: float) -> float:
        temp = math.exp(log_temp)
        probs = sigmoid_np((logits / temp).astype(np.float32)).astype(np.float64)
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        return float(-(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs)).mean())

    result = optimize.minimize_scalar(objective, bounds=(-3.0, 3.0), method="bounded")
    log_temp = float(result.x)
    temperature = float(math.exp(log_temp))

    def transform(raw_logits: np.ndarray) -> np.ndarray:
        return sigmoid_np((raw_logits / temperature).astype(np.float32))

    return CalibratorResult("temperature", transform, {"temperature": temperature, "objective": float(result.fun)})


def fit_platt(train_logits: np.ndarray, train_labels: np.ndarray) -> CalibratorResult:
    if not SKLEARN_AVAILABLE or LogisticRegression is None:
        return CalibratorResult("platt_unavailable", lambda x: x, {"available": False})
    model = LogisticRegression(solver="lbfgs", max_iter=500)
    model.fit(train_logits.reshape(-1, 1), train_labels)

    def transform(raw_logits: np.ndarray) -> np.ndarray:
        return model.predict_proba(raw_logits.reshape(-1, 1))[:, 1].astype(np.float32)

    return CalibratorResult(
        "platt",
        transform,
        {
            "coef": float(model.coef_[0, 0]),
            "intercept": float(model.intercept_[0]),
        },
    )


def fit_isotonic(train_probs: np.ndarray, train_labels: np.ndarray) -> CalibratorResult:
    if not SKLEARN_AVAILABLE or IsotonicRegression is None:
        return CalibratorResult("isotonic_unavailable", lambda x: x, {"available": False})
    model = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    model.fit(train_probs, train_labels)

    def transform(raw_logits: np.ndarray) -> np.ndarray:
        raw_probs = sigmoid_np(raw_logits)
        return np.asarray(model.predict(raw_probs), dtype=np.float32)

    return CalibratorResult("isotonic", transform, {})


def build_calibrators(train_bundle: SplitPredictionBundle, cfg: EvalConfig) -> list[CalibratorResult]:
    sampled_logits, sampled_labels = maybe_subsample(
        train_bundle.logits,
        train_bundle.labels,
        cfg.calibration_max_samples,
        cfg.random_seed,
    )
    sampled_probs = sigmoid_np(sampled_logits)
    results: list[CalibratorResult] = []
    for method in cfg.calibration_methods:
        name = method.lower()
        if name == "raw":
            results.append(CalibratorResult("raw", lambda raw_logits: sigmoid_np(raw_logits), {}))
        elif name == "temperature":
            results.append(fit_temperature(sampled_logits, sampled_labels))
        elif name == "platt":
            results.append(fit_platt(sampled_logits, sampled_labels))
        elif name == "isotonic":
            results.append(fit_isotonic(sampled_probs, sampled_labels))
        else:
            LOGGER.warning("Unknown calibration method %s; skipping", method)
    return results


def threshold_candidates(scores: np.ndarray) -> np.ndarray:
    qs = np.asarray(
        [0.50, 0.70, 0.80, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.997, 0.999, 0.9995, 0.9999],
        dtype=np.float64,
    )
    vals = np.quantile(scores, qs)
    vals = np.unique(np.concatenate([vals, np.asarray([0.5], dtype=np.float64)]))
    return vals.astype(np.float64)


def tune_threshold(train_scores: np.ndarray, train_labels: np.ndarray, objective: str, precision_floor: float) -> dict[str, Any]:
    thresholds = threshold_candidates(train_scores)
    best: dict[str, Any] | None = None
    prevalence = float(train_labels.mean())
    for threshold in thresholds:
        pred = train_scores >= threshold
        tp = int(np.sum(pred & (train_labels > 0)))
        fp = int(np.sum(pred & (train_labels <= 0)))
        fn = int(np.sum((~pred) & (train_labels > 0)))
        tn = int(np.sum((~pred) & (train_labels <= 0)))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        bal = 0.5 * ((tp / max(tp + fn, 1)) + (tn / max(tn + fp, 1)))
        pred_rate = float(pred.mean())
        if objective == "f1":
            score = f1
        elif objective == "balanced_accuracy":
            score = bal
        elif objective == "precision_floor":
            score = recall if precision >= precision_floor else -math.inf
        elif objective == "prevalence_match":
            score = -abs(pred_rate - prevalence)
        else:
            raise ValueError(f"Unsupported threshold objective {objective!r}")
        candidate = {
            "objective": objective,
            "threshold": float(threshold),
            "score": float(score),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "balanced_accuracy": float(bal),
            "predicted_positive_rate": float(pred_rate),
            "predicted_positive_count": int(pred.sum()),
        }
        if best is None or candidate["score"] > best["score"]:
            best = candidate
    assert best is not None
    return best


def maybe_build_smoothed_scores(
    rows: np.ndarray,
    cols: np.ndarray,
    scores: np.ndarray,
    *,
    n_rows: int,
    n_cols: int,
    sigma_cells: float,
) -> np.ndarray:
    if sigma_cells <= 0 or not SCIPY_AVAILABLE or ndimage is None:
        return scores.astype(np.float32, copy=False)
    value_grid = np.zeros((n_rows, n_cols), dtype=np.float32)
    mask_grid = np.zeros((n_rows, n_cols), dtype=np.float32)
    value_grid[rows, cols] = scores.astype(np.float32, copy=False)
    mask_grid[rows, cols] = 1.0
    smooth_values = ndimage.gaussian_filter(value_grid, sigma=float(sigma_cells), mode="constant", cval=0.0)
    smooth_mask = ndimage.gaussian_filter(mask_grid, sigma=float(sigma_cells), mode="constant", cval=0.0)
    smooth_mask = np.maximum(smooth_mask, 1e-6)
    smooth = smooth_values / smooth_mask
    return smooth[rows, cols].astype(np.float32, copy=False)


def nms_select(
    rows: np.ndarray,
    cols: np.ndarray,
    scores: np.ndarray,
    *,
    n_rows: int,
    n_cols: int,
    threshold: float,
    min_distance_cells: int,
    max_candidates: int | None,
) -> np.ndarray:
    keep_mask = scores >= threshold
    idx = np.flatnonzero(keep_mask)
    if len(idx) == 0:
        return idx
    order = idx[np.argsort(scores[idx])[::-1]]
    accepted_mask = np.zeros((n_rows, n_cols), dtype=bool)
    accepted: list[int] = []
    radius = int(max(0, min_distance_cells))
    for i in order:
        r = int(rows[i])
        c = int(cols[i])
        if radius > 0:
            r0 = max(0, r - radius)
            r1 = min(n_rows, r + radius + 1)
            c0 = max(0, c - radius)
            c1 = min(n_cols, c + radius + 1)
            local = accepted_mask[r0:r1, c0:c1]
            if local.any():
                rr, cc = np.nonzero(local)
                rr = rr + r0
                cc = cc + c0
                if np.any((rr - r) ** 2 + (cc - c) ** 2 <= radius * radius):
                    continue
        accepted.append(int(i))
        accepted_mask[r, c] = True
        if max_candidates is not None and len(accepted) >= max_candidates:
            break
    return np.asarray(accepted, dtype=np.int64)


def nearest_distances(source_rows: np.ndarray, source_cols: np.ndarray, target_rows: np.ndarray, target_cols: np.ndarray, grid_resolution_m: float) -> np.ndarray:
    if len(source_rows) == 0 or len(target_rows) == 0:
        return np.full(len(source_rows), np.inf, dtype=np.float64)
    source_xy = np.column_stack([source_rows, source_cols]).astype(np.float64) * float(grid_resolution_m)
    target_xy = np.column_stack([target_rows, target_cols]).astype(np.float64) * float(grid_resolution_m)
    if cKDTree is not None:
        tree = cKDTree(target_xy)
        dist, _ = tree.query(source_xy, k=1)
        return np.asarray(dist, dtype=np.float64)
    if NearestNeighbors is not None:
        nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
        nn.fit(target_xy)
        dist, _ = nn.kneighbors(source_xy)
        return dist[:, 0].astype(np.float64)
    raise RuntimeError("Neither scipy nor sklearn nearest-neighbor backend is available")


def candidate_metrics(
    candidate_rows: np.ndarray,
    candidate_cols: np.ndarray,
    candidate_scores: np.ndarray,
    truth_rows: np.ndarray,
    truth_cols: np.ndarray,
    *,
    radii_m: Iterable[float],
    grid_resolution_m: float,
    prefix: str,
) -> dict[str, float]:
    metrics: dict[str, float] = {
        f"{prefix}_candidate_count": float(len(candidate_rows)),
    }
    truth_to_pred = nearest_distances(truth_rows, truth_cols, candidate_rows, candidate_cols, grid_resolution_m)
    pred_to_truth = nearest_distances(candidate_rows, candidate_cols, truth_rows, truth_cols, grid_resolution_m)
    finite_truth_to_pred = truth_to_pred[np.isfinite(truth_to_pred)]
    if len(finite_truth_to_pred):
        metrics[f"{prefix}_truth_to_candidate_mean_m"] = float(np.mean(finite_truth_to_pred))
        metrics[f"{prefix}_truth_to_candidate_median_m"] = float(np.median(finite_truth_to_pred))
        metrics[f"{prefix}_truth_to_candidate_p90_m"] = float(np.quantile(finite_truth_to_pred, 0.90))
    else:
        metrics[f"{prefix}_truth_to_candidate_mean_m"] = math.inf
        metrics[f"{prefix}_truth_to_candidate_median_m"] = math.inf
        metrics[f"{prefix}_truth_to_candidate_p90_m"] = math.inf
    for radius in radii_m:
        hit = float(np.mean(truth_to_pred <= radius)) if len(truth_to_pred) else 0.0
        precision = float(np.mean(pred_to_truth <= radius)) if len(pred_to_truth) else 0.0
        f1 = 2 * precision * hit / max(precision + hit, 1e-12)
        tag = f"r{int(radius)}m"
        metrics[f"{prefix}_recall_{tag}"] = hit
        metrics[f"{prefix}_precision_{tag}"] = precision
        metrics[f"{prefix}_f1_{tag}"] = f1
    if len(candidate_scores):
        metrics[f"{prefix}_score_mean"] = float(np.mean(candidate_scores))
        metrics[f"{prefix}_score_median"] = float(np.median(candidate_scores))
    return metrics


def top_budget_candidate_set(bundle: SplitPredictionBundle, budget: int) -> CandidateSet:
    budget = max(1, min(int(budget), len(bundle.probs)))
    idx = np.argpartition(bundle.probs, -budget)[-budget:]
    idx = idx[np.argsort(bundle.probs[idx])[::-1]]
    return CandidateSet(
        name=f"top_{budget}",
        rows=bundle.rows[idx],
        cols=bundle.cols[idx],
        scores=bundle.probs[idx],
        metadata={"budget": int(budget)},
    )


def tune_local_maxima(
    train_bundle: SplitPredictionBundle,
    topology,
    cfg: EvalConfig,
    calibrated_train_scores: np.ndarray,
) -> dict[str, Any] | None:
    if not cfg.local_max_enable:
        return None
    objective_radius = float(cfg.local_max_objective_radius_m)
    best: dict[str, Any] | None = None
    max_candidates = int(max(1, cfg.local_max_max_candidates_multiplier * max(np.sum(train_bundle.labels > 0), 1)))
    threshold_values = np.unique(np.quantile(calibrated_train_scores, np.asarray(cfg.local_max_threshold_quantiles)))
    for sigma in cfg.local_max_sigma_cells:
        candidate_scores = maybe_build_smoothed_scores(
            train_bundle.rows,
            train_bundle.cols,
            calibrated_train_scores,
            n_rows=topology.n_rows,
            n_cols=topology.n_cols,
            sigma_cells=float(sigma),
        )
        for min_distance in cfg.local_max_min_distance_cells:
            for threshold in threshold_values:
                idx = nms_select(
                    train_bundle.rows,
                    train_bundle.cols,
                    candidate_scores,
                    n_rows=topology.n_rows,
                    n_cols=topology.n_cols,
                    threshold=float(threshold),
                    min_distance_cells=int(min_distance),
                    max_candidates=max_candidates,
                )
                cand_rows = train_bundle.rows[idx]
                cand_cols = train_bundle.cols[idx]
                cand_scores = candidate_scores[idx]
                truth_rows = train_bundle.rows[train_bundle.labels > 0]
                truth_cols = train_bundle.cols[train_bundle.labels > 0]
                metrics = candidate_metrics(
                    cand_rows,
                    cand_cols,
                    cand_scores,
                    truth_rows,
                    truth_cols,
                    radii_m=cfg.radii_m,
                    grid_resolution_m=topology.grid_resolution_m,
                    prefix="train_local_max",
                )
                score = metrics.get(f"train_local_max_f1_r{int(objective_radius)}m", -math.inf)
                result = {
                    "sigma_cells": float(sigma),
                    "min_distance_cells": int(min_distance),
                    "threshold": float(threshold),
                    "score": float(score),
                    "candidate_count": int(len(idx)),
                }
                if best is None or result["score"] > best["score"]:
                    best = result
    return best


def apply_local_maxima(
    bundle: SplitPredictionBundle,
    topology,
    cfg: EvalConfig,
    calibrated_scores: np.ndarray,
    params: dict[str, Any],
) -> CandidateSet:
    sigma = float(params.get("sigma_cells", 0.0))
    min_distance = int(params.get("min_distance_cells", 1))
    threshold = float(params.get("threshold", np.quantile(calibrated_scores, 0.999)))
    max_candidates = int(max(1, cfg.local_max_max_candidates_multiplier * max(np.sum(bundle.labels > 0), 1)))
    used_scores = maybe_build_smoothed_scores(
        bundle.rows,
        bundle.cols,
        calibrated_scores,
        n_rows=topology.n_rows,
        n_cols=topology.n_cols,
        sigma_cells=sigma,
    )
    idx = nms_select(
        bundle.rows,
        bundle.cols,
        used_scores,
        n_rows=topology.n_rows,
        n_cols=topology.n_cols,
        threshold=threshold,
        min_distance_cells=min_distance,
        max_candidates=max_candidates,
    )
    return CandidateSet(
        name="local_maxima_tuned",
        rows=bundle.rows[idx],
        cols=bundle.cols[idx],
        scores=used_scores[idx],
        metadata={
            "sigma_cells": sigma,
            "min_distance_cells": min_distance,
            "threshold": threshold,
            "max_candidates": max_candidates,
        },
    )


def probability_summary_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    labels = labels.astype(bool, copy=False)
    metrics: dict[str, float] = {
        "mean_pred_positive": float(np.mean(probs[labels])) if labels.any() else math.nan,
        "mean_pred_negative": float(np.mean(probs[~labels])) if (~labels).any() else math.nan,
        "p95_pred_negative": float(np.quantile(probs[~labels], 0.95)) if (~labels).any() else math.nan,
        "p99_pred_negative": float(np.quantile(probs[~labels], 0.99)) if (~labels).any() else math.nan,
        "score_sum": float(np.sum(probs)),
        "predicted_positive_rate_at_0.5": float(np.mean(probs >= 0.5)),
    }
    return metrics


def maybe_precision_recall_curve(labels: np.ndarray, probs: np.ndarray) -> pd.DataFrame:
    if not SKLEARN_AVAILABLE or precision_recall_curve is None:
        return pd.DataFrame()
    precision, recall, thresholds = precision_recall_curve(labels.astype(np.int8), probs.astype(np.float64))
    thresholds = np.concatenate([thresholds, np.asarray([1.0])])
    return pd.DataFrame({"threshold": thresholds, "precision": precision, "recall": recall})


def plot_probability_heatmap(
    out_path: Path,
    bundle: SplitPredictionBundle,
    *,
    grid_resolution_m: float,
    actual_label_mask: np.ndarray,
    bins: int = 700,
) -> None:
    if not MATPLOTLIB_AVAILABLE:
        return
    x = bundle.cols.astype(np.float64) * grid_resolution_m / 1000.0
    y = bundle.rows.astype(np.float64) * grid_resolution_m / 1000.0
    x_pos = x[actual_label_mask]
    y_pos = y[actual_label_mask]
    sum_grid, xedges, yedges = np.histogram2d(x, y, bins=bins, weights=bundle.probs)
    count_grid, _, _ = np.histogram2d(x, y, bins=[xedges, yedges])
    mean_grid = np.divide(sum_grid, np.maximum(count_grid, 1), out=np.full_like(sum_grid, np.nan), where=count_grid > 0)
    plt.figure(figsize=(10, 10))
    plt.imshow(
        mean_grid.T,
        origin="lower",
        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
        interpolation="nearest",
        aspect="equal",
    )
    plt.colorbar(label="Mean predicted probability")
    if len(x_pos):
        plt.scatter(x_pos, y_pos, s=1.0, alpha=0.35)
    plt.title("Held-out fold probability heatmap with actual farms")
    plt.xlabel("X (km)")
    plt.ylabel("Y (km)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_actual_vs_candidates(
    out_path: Path,
    actual_rows: np.ndarray,
    actual_cols: np.ndarray,
    candidates: CandidateSet,
    *,
    grid_resolution_m: float,
    title: str,
) -> None:
    if not MATPLOTLIB_AVAILABLE:
        return
    x_true = actual_cols.astype(np.float64) * grid_resolution_m / 1000.0
    y_true = actual_rows.astype(np.float64) * grid_resolution_m / 1000.0
    x_pred = candidates.cols.astype(np.float64) * grid_resolution_m / 1000.0
    y_pred = candidates.rows.astype(np.float64) * grid_resolution_m / 1000.0
    plt.figure(figsize=(10, 10))
    if len(x_true):
        plt.scatter(x_true, y_true, s=1.0, alpha=0.25, label="Actual farm cells")
    if len(x_pred):
        plt.scatter(x_pred, y_pred, s=8.0, alpha=0.6, marker="x", label=f"Predicted {candidates.name}")
    plt.legend(loc="best")
    plt.title(title)
    plt.xlabel("X (km)")
    plt.ylabel("Y (km)")
    plt.gca().set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_score_distributions(out_path: Path, labels: np.ndarray, probs: np.ndarray) -> None:
    if not MATPLOTLIB_AVAILABLE:
        return
    pos = probs[labels > 0]
    neg = probs[labels <= 0]
    plt.figure(figsize=(8, 5))
    if len(neg):
        plt.hist(neg, bins=100, density=True, alpha=0.6, label="Negative cells")
    if len(pos):
        plt.hist(pos, bins=100, density=True, alpha=0.6, label="Positive cells")
    plt.legend(loc="best")
    plt.xlabel("Predicted probability")
    plt.ylabel("Density")
    plt.title("Held-out fold score distributions")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_pr_curve(out_path: Path, pr_df: pd.DataFrame) -> None:
    if not MATPLOTLIB_AVAILABLE or pr_df.empty:
        return
    plt.figure(figsize=(6, 6))
    plt.plot(pr_df["recall"], pr_df["precision"])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curve on held-out fold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def record_image_if_written(image_paths: list[Path], path: Path) -> None:
    if path.exists():
        image_paths.append(path)
    else:
        LOGGER.warning("Requested map was not written: %s", path)


def make_jsonable(obj: Any) -> Any:
    return to_jsonable(obj)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(make_jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")


def write_markdown_report(
    path: Path,
    *,
    checkpoint_path: Path,
    fold_id: int,
    raw_metrics: dict[str, Any],
    calibration_results: list[dict[str, Any]],
    image_paths: list[Path],
) -> None:
    lines = [
        f"# CNN autoencoder-backbone held-out-fold evaluation\n",
        f"- Checkpoint: `{checkpoint_path}`",
        f"- Evaluated fold: `{fold_id}`",
        "",
        "## Most useful metrics first",
        "",
        f"- Average precision: **{raw_metrics.get('location_average_precision', math.nan):.6f}**",
        f"- Recall@P: **{raw_metrics.get('location_recall_at_num_positives', math.nan):.6f}**",
        f"- Mean nearest distance (top-P): **{raw_metrics.get('nearest_pred_dist_mean_m', math.nan):.1f} m**",
        f"- Median nearest distance (top-P): **{raw_metrics.get('nearest_pred_dist_median_m', math.nan):.1f} m**",
        f"- P90 nearest distance (top-P): **{raw_metrics.get('nearest_pred_dist_p90_m', math.nan):.1f} m**",
        f"- Count calibration ratio: **{raw_metrics.get('location_count_calibration_ratio', math.nan):.3f}**",
        "",
        "## Post-hoc tuning results",
        "",
    ]
    for block in calibration_results:
        lines.append(f"### {block['name']}")
        lines.append("")
        lines.append(f"- AP: {block['validation_metrics'].get('location_average_precision', math.nan):.6f}")
        lines.append(f"- Mean predicted positive: {block['validation_metrics'].get('mean_pred_positive', math.nan):.6f}")
        lines.append(f"- Mean predicted negative: {block['validation_metrics'].get('mean_pred_negative', math.nan):.6f}")
        if block.get("threshold_results"):
            for thr in block["threshold_results"]:
                lines.append(
                    f"- Threshold `{thr['objective']}` -> threshold={thr['threshold']:.6f}, train_score={thr['score']:.6f}"
                )
        if block.get("candidate_results"):
            for cand in block["candidate_results"]:
                mean_key = next((k for k in cand['metrics'] if k.endswith('_truth_to_candidate_mean_m')), None)
                mean_distance = cand['metrics'].get(mean_key, math.nan) if mean_key else math.nan
                lines.append(
                    f"- Candidate set `{cand['name']}` -> mean distance={mean_distance:.1f} m"
                )
        lines.append("")
    if image_paths:
        lines.append("## Generated images")
        lines.append("")
        for image in image_paths:
            lines.append(f"- `{image.name}`")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_evaluation(eval_cfg: EvalConfig) -> dict[str, Any]:
    set_random_seed(eval_cfg.random_seed)
    device = pick_device()
    checkpoint = load_trusted_checkpoint(eval_cfg.checkpoint_path, map_location=device)
    model = load_model_from_checkpoint(checkpoint, device)
    prepared = prepare_fold_data(checkpoint, device, eval_cfg)
    out_dir = eval_cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_bundle = predict_split(
        model,
        split_df=prepared["train_df"],
        split_rows=prepared["train_rows"],
        split_cols=prepared["train_cols"],
        split_labels=prepared["train_labels"],
        prepared=prepared,
        device=device,
        all_features=prepared["X_train"],
        all_rows=prepared["train_rows"],
        all_cols=prepared["train_cols"],
    )
    val_bundle = predict_split(
        model,
        split_df=prepared["val_df"],
        split_rows=prepared["val_rows"],
        split_cols=prepared["val_cols"],
        split_labels=prepared["val_labels"],
        prepared=prepared,
        device=device,
        all_features=prepared["all_features"],
        all_rows=prepared["all_rows"],
        all_cols=prepared["all_cols"],
    )

    cfg: LocationBackboneConfig = prepared["train_cfg"]
    raw_metrics = evaluate_location_predictions(prepared["val_df"], location_probability=val_bundle.probs, config=cfg)
    raw_metrics.update(probability_summary_metrics(val_bundle.labels, val_bundle.probs))

    train_truth_rows = train_bundle.rows[train_bundle.labels > 0]
    train_truth_cols = train_bundle.cols[train_bundle.labels > 0]
    val_truth_rows = val_bundle.rows[val_bundle.labels > 0]
    val_truth_cols = val_bundle.cols[val_bundle.labels > 0]

    budgets = list(eval_cfg.top_budgets)
    budgets.append(int(max(1, np.sum(val_bundle.labels > 0))))
    budgets = sorted(set(int(b) for b in budgets))
    for budget in budgets:
        cand = top_budget_candidate_set(val_bundle, budget)
        metrics = candidate_metrics(
            cand.rows,
            cand.cols,
            cand.scores,
            val_truth_rows,
            val_truth_cols,
            radii_m=eval_cfg.radii_m,
            grid_resolution_m=cfg.grid_resolution_m,
            prefix=cand.name,
        )
        raw_metrics.update(metrics)

    calibrators = build_calibrators(train_bundle, eval_cfg)
    calibration_blocks: list[dict[str, Any]] = []
    image_paths: list[Path] = []
    if eval_cfg.save_maps and not MATPLOTLIB_AVAILABLE:
        LOGGER.warning("Map generation requested, but matplotlib is unavailable: %s", MATPLOTLIB_IMPORT_ERROR)

    chosen_budget = int(max(1, np.sum(val_bundle.labels > 0))) if eval_cfg.top_map_budget_mode.upper() == "P" else int(eval_cfg.top_map_budget_mode)

    for calibrator in calibrators:
        train_scores = calibrator.transform_logits(train_bundle.logits)
        val_scores = calibrator.transform_logits(val_bundle.logits)
        block: dict[str, Any] = {
            "name": calibrator.name,
            "metadata": calibrator.metadata,
            "validation_metrics": evaluate_location_predictions(prepared["val_df"], location_probability=val_scores, config=cfg),
            "threshold_results": [],
            "candidate_results": [],
        }
        block["validation_metrics"].update(probability_summary_metrics(val_bundle.labels, val_scores))

        for objective in eval_cfg.threshold_objectives:
            tuned = tune_threshold(train_scores, train_bundle.labels, objective, eval_cfg.threshold_precision_floor)
            val_pred = val_scores >= tuned["threshold"]
            tuned["validation_predicted_positive_count"] = int(val_pred.sum())
            tuned["validation_predicted_positive_rate"] = float(val_pred.mean())
            tuned["validation_precision_exact_cell"] = float(np.mean(val_bundle.labels[val_pred] > 0)) if val_pred.any() else 0.0
            tuned["validation_recall_exact_cell"] = float(np.mean(val_pred[val_bundle.labels > 0])) if np.any(val_bundle.labels > 0) else 0.0
            block["threshold_results"].append(tuned)

        if eval_cfg.local_max_enable:
            tuning = tune_local_maxima(train_bundle, prepared["topology"], eval_cfg, train_scores)
            if tuning is not None:
                val_cand = apply_local_maxima(val_bundle, prepared["topology"], eval_cfg, val_scores, tuning)
                val_metrics = candidate_metrics(
                    val_cand.rows,
                    val_cand.cols,
                    val_cand.scores,
                    val_truth_rows,
                    val_truth_cols,
                    radii_m=eval_cfg.radii_m,
                    grid_resolution_m=cfg.grid_resolution_m,
                    prefix=val_cand.name,
                )
                block["local_max_tuning"] = tuning
                block["candidate_results"].append({"name": val_cand.name, "metadata": val_cand.metadata, "metrics": val_metrics})
                if eval_cfg.save_maps:
                    img = out_dir / f"map_actual_vs_{calibrator.name}_local_maxima.png"
                    plot_actual_vs_candidates(
                        img,
                        actual_rows=val_truth_rows,
                        actual_cols=val_truth_cols,
                        candidates=val_cand,
                        grid_resolution_m=cfg.grid_resolution_m,
                        title=f"Held-out fold: actual farms vs tuned local maxima ({calibrator.name})",
                    )
                    record_image_if_written(image_paths, img)

        topp = top_budget_candidate_set(
            SplitPredictionBundle(val_bundle.rows, val_bundle.cols, val_bundle.logits, val_scores, val_bundle.labels, val_bundle.dataframe),
            chosen_budget,
        )
        top_metrics = candidate_metrics(
            topp.rows,
            topp.cols,
            topp.scores,
            val_truth_rows,
            val_truth_cols,
            radii_m=eval_cfg.radii_m,
            grid_resolution_m=cfg.grid_resolution_m,
            prefix=f"{calibrator.name}_{topp.name}",
        )
        block["candidate_results"].append({"name": f"{calibrator.name}_{topp.name}", "metadata": topp.metadata, "metrics": top_metrics})

        calibration_blocks.append(block)

    if eval_cfg.save_predictions:
        for name, df_pred in (("train_predictions", train_bundle.dataframe), ("validation_predictions", val_bundle.dataframe)):
            parquet_path = out_dir / f"{name}.parquet"
            try:
                df_pred.to_parquet(parquet_path, index=False)
            except Exception:
                df_pred.to_csv(out_dir / f"{name}.csv", index=False)

    if eval_cfg.save_maps:
        heatmap_path = out_dir / "map_probability_heatmap_actual.png"
        plot_probability_heatmap(
            heatmap_path,
            val_bundle,
            grid_resolution_m=cfg.grid_resolution_m,
            actual_label_mask=val_bundle.labels > 0,
        )
        record_image_if_written(image_paths, heatmap_path)
        raw_top = top_budget_candidate_set(val_bundle, chosen_budget)
        overlay_path = out_dir / "map_actual_vs_top_budget.png"
        plot_actual_vs_candidates(
            overlay_path,
            actual_rows=val_truth_rows,
            actual_cols=val_truth_cols,
            candidates=raw_top,
            grid_resolution_m=cfg.grid_resolution_m,
            title=f"Held-out fold: actual farms vs top-{chosen_budget} scored cells",
        )
        record_image_if_written(image_paths, overlay_path)
        dist_path = out_dir / "score_distributions.png"
        plot_score_distributions(dist_path, val_bundle.labels, val_bundle.probs)
        record_image_if_written(image_paths, dist_path)
        pr_df = maybe_precision_recall_curve(val_bundle.labels, val_bundle.probs)
        pr_path = out_dir / "precision_recall_curve.png"
        plot_pr_curve(pr_path, pr_df)
        record_image_if_written(image_paths, pr_path)

    summary = {
        "checkpoint_path": str(eval_cfg.checkpoint_path),
        "fold_id": int(prepared["fold_id"]),
        "device": str(device),
        "raw_validation_metrics": raw_metrics,
        "calibration_results": calibration_blocks,
        "train_size": int(len(prepared["train_df"])),
        "validation_size": int(len(prepared["val_df"])),
        "train_positive_count": int(np.sum(train_bundle.labels > 0)),
        "validation_positive_count": int(np.sum(val_bundle.labels > 0)),
        "images": [str(p) for p in image_paths],
        "map_generation": {
            "requested": bool(eval_cfg.save_maps),
            "matplotlib_available": bool(MATPLOTLIB_AVAILABLE),
            "matplotlib_import_error": MATPLOTLIB_IMPORT_ERROR,
            "written_count": int(len(image_paths)),
        },
        "notes": {
            "holdout_policy": "Exactly the same left-out fold as the saved checkpoint.",
            "posthoc_tuning": "All sklearn/scipy tuning is fit on the training side only, but it remains optimistic because the frozen NN was trained on those rows.",
            "no_nn_training": True,
            "nearest_distance_metrics_priority": True,
        },
    }
    write_json(out_dir / "evaluation_summary.json", summary)
    if calibration_blocks:
        pd.json_normalize(calibration_blocks, sep=".").to_csv(out_dir / "calibration_results.csv", index=False)
    pd.DataFrame([raw_metrics]).to_csv(out_dir / "raw_validation_metrics.csv", index=False)
    write_markdown_report(
        out_dir / "evaluation_report.md",
        checkpoint_path=eval_cfg.checkpoint_path,
        fold_id=int(prepared["fold_id"]),
        raw_metrics=raw_metrics,
        calibration_results=calibration_blocks,
        image_paths=image_paths,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detailed held-out-fold evaluation for a saved v2/v2a model checkpoint")
    parser.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fold-id", type=int, default=None)
    parser.add_argument("--training-table", default=None)
    parser.add_argument("--fold-assignment-path", default=None)
    parser.add_argument("--calibration-methods", default="raw,temperature,platt,isotonic")
    parser.add_argument("--calibration-max-samples", type=int, default=500000)
    parser.add_argument("--threshold-objectives", default="f1,balanced_accuracy,prevalence_match")
    parser.add_argument("--threshold-precision-floor", type=float, default=0.50)
    parser.add_argument("--radii-m", default="200,400,1000,2000,5000")
    parser.add_argument("--top-budgets", default="100,500,1000,5000")
    parser.add_argument("--local-max-enable", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--local-max-sigma-cells", default="0,1,2")
    parser.add_argument("--local-max-min-distance-cells", default="1,2,3,5,8,10")
    parser.add_argument("--local-max-threshold-quantiles", default="0.99,0.995,0.997,0.999,0.9995")
    parser.add_argument("--local-max-objective-radius-m", type=float, default=1000.0)
    parser.add_argument("--local-max-max-candidates-multiplier", type=float, default=2.0)
    parser.add_argument("--save-maps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--top-map-budget-mode", default="P")
    parser.add_argument("--random-seed", type=int, default=42)
    return parser


def main() -> None:
    configure_logging()
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = eval_config_from_args(args)
    summary = run_evaluation(cfg)
    print(json.dumps(make_jsonable(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
