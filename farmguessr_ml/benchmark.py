"""Model-agnostic FarmGuessr training and evaluation runner.

This file owns experiment orchestration only:

* deterministic spatial grouped fold creation/reuse
* strict fold-by-fold fresh model construction
* leakage checks around validation targets
* optional boundary-buffer exclusion around held-out validation cells
* common metrics and composite scoring
* detailed logging and JSON/CSV benchmark outputs

It intentionally contains no concrete model implementation.
"""

from __future__ import annotations

import argparse
import inspect
import importlib
import json
import logging
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from farmguessr_ml.model_interface import FoldContext, PredictionBundle, SpatialTopology, TargetBundle


LOGGER = logging.getLogger("farmguessr_benchmark")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# DEFAULT_TRAINING_TABLE = PROJECT_ROOT / "outputs" / "ml_prepared" / "training_ml_prepared.parquet"
DEFAULT_TRAINING_TABLE = PROJECT_ROOT / "outputs" / "ml_prepared" / "training_ml_prepared_grid_level_200m.parquet"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "benchmarks" / 'grid_based'
NEGATIVE_LABEL = "no_herd"
TARGET_COLUMNS = ("herd_type_label", "herd_size")
FORBIDDEN_FEATURE_COLUMNS = {
    "herd_type_label",
    "herd_size",
    "herd_long",
    "herd_lat",
    "x_3035",
    "y_3035",
}


@dataclass
class BenchmarkConfig:
    """Configuration for one benchmark run."""

    training_table: Path = DEFAULT_TRAINING_TABLE
    output_dir: Path = DEFAULT_OUTPUT_DIR
    experiment_name: str = "experiment"
    group_column: str = "nuts3_id"
    n_folds: int = 5
    patches_per_fold: int = 4
    fold_seed: int = 42
    boundary_buffer_m: float = 0.0
    grid_resolution_m: float = 500.0
    provide_topology: bool = True
    top_n: tuple[int, ...] = (100, 500, 1000, 5000)
    composite_weights: dict[str, float] = field(
        default_factory=lambda: {"location": 0.60, "farm_type": 0.25, "herd_size": 0.15}
    )
    location_score_weights: dict[str, float] = field(
        default_factory=lambda: {"ap": 0.55, "recall_at_p": 0.25, "nearest_distance": 0.20}
    )
    type_score_weights: dict[str, float] = field(
        default_factory=lambda: {"macro_f1": 0.75, "log_loss": 0.25}
    )
    tau_loc_m: float = 5_000.0
    tau_type: float = 1.0
    tau_size: float = 1.0
    fold_assignment_path: Path | None = None
    model_factory: str | None = None
    model_config_path: Path | None = None
    git_label: str | None = None
    require_clean_git: bool = False
    dry_run: bool = False
    no_save: bool = False


@dataclass
class FoldMasks:
    """Boolean row masks for one fold."""

    fold_id: int
    train_mask: np.ndarray
    validation_mask: np.ndarray
    buffer_excluded_mask: np.ndarray


def configure_logging() -> None:
    """Configure human-readable logging."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parquet_columns(path: Path) -> list[str]:
    """Return Parquet columns without reading data."""

    return list(pq.ParquetFile(path).schema_arrow.names)


def load_training_table(path: Path) -> pd.DataFrame:
    """Read the prepared training table."""

    if not path.exists():
        raise FileNotFoundError(f"Training table does not exist: {path}")
    return pd.read_parquet(path)


def feature_columns(df: pd.DataFrame, group_column: str) -> list[str]:
    """Return model feature columns, excluding targets and grouping metadata."""

    excluded = set(FORBIDDEN_FEATURE_COLUMNS) | {group_column}
    features = [col for col in df.columns if col not in excluded]
    leaked = sorted(FORBIDDEN_FEATURE_COLUMNS.intersection(features))
    if leaked:
        raise RuntimeError(f"Leakage check failed; forbidden target columns in features: {leaked}")
    return features


def build_group_summary(df: pd.DataFrame, group_column: str) -> pd.DataFrame:
    """Aggregate row-level data to spatial groups for fold construction."""

    required = {group_column, "x_3035", "y_3035", "herd_type_label", "herd_size"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Training table is missing required columns: {sorted(missing)}")

    tmp = df[[group_column, "x_3035", "y_3035", "herd_type_label", "herd_size"]].copy()
    tmp["_is_positive"] = tmp["herd_type_label"].ne(NEGATIVE_LABEL)
    summary = tmp.groupby(group_column, dropna=False).agg(
        x_3035=("x_3035", "mean"),
        y_3035=("y_3035", "mean"),
        rows=("x_3035", "size"),
        positives=("_is_positive", "sum"),
        herd_size_sum=("herd_size", "sum"),
    )
    summary = summary.reset_index().sort_values(group_column).reset_index(drop=True)
    summary["area_proxy_m2"] = summary["rows"] * 250_000
    return summary


def farthest_point_seeds(coords: np.ndarray, n_seeds: int, rng: np.random.Generator) -> list[int]:
    """Choose spatially dispersed seed groups using farthest-point sampling."""

    if n_seeds >= len(coords):
        return list(range(len(coords)))
    center = coords.mean(axis=0)
    first = int(np.argmin(np.linalg.norm(coords - center, axis=1)))
    seeds = [first]
    min_dist = np.linalg.norm(coords - coords[first], axis=1)
    while len(seeds) < n_seeds:
        max_dist = np.max(min_dist)
        candidates = np.flatnonzero(np.isclose(min_dist, max_dist))
        chosen = int(rng.choice(candidates))
        seeds.append(chosen)
        min_dist = np.minimum(min_dist, np.linalg.norm(coords - coords[chosen], axis=1))
    return seeds


def assign_groups_to_balanced_patches(
    group_summary: pd.DataFrame,
    *,
    n_patches: int,
    seed: int,
) -> pd.DataFrame:
    """Assign spatial groups to local, area-balanced patches.

    This uses approximate spatial patching from group centroids. It does not rely
    on NUTS2 and avoids making each fold one contiguous country-sized block.
    """

    rng = np.random.default_rng(seed)
    n_patches = max(1, min(n_patches, len(group_summary)))
    coords = group_summary[["x_3035", "y_3035"]].to_numpy(dtype=float)
    seeds = farthest_point_seeds(coords, n_patches, rng)
    seed_coords = coords[seeds]
    distances = np.linalg.norm(coords[:, None, :] - seed_coords[None, :, :], axis=2)
    patch_loads = np.zeros(n_patches, dtype=float)
    target_load = float(group_summary["rows"].sum() / n_patches)
    assignments = np.full(len(group_summary), -1, dtype=int)

    order = np.argsort(-group_summary["rows"].to_numpy())
    for idx in order:
        nearest_patches = np.argsort(distances[idx])
        group_weight = float(group_summary.loc[idx, "rows"])
        chosen = None
        for patch_id in nearest_patches:
            if patch_loads[patch_id] + group_weight <= target_load * 1.25 or patch_loads[patch_id] == 0:
                chosen = int(patch_id)
                break
        if chosen is None:
            load_penalty = patch_loads / max(target_load, 1.0)
            chosen = int(min(nearest_patches, key=lambda patch_id: distances[idx, patch_id] / 50_000 + load_penalty[patch_id]))
        assignments[idx] = chosen
        patch_loads[chosen] += group_weight

    result = group_summary.copy()
    result["patch_id"] = assignments
    return result


def assign_patches_to_folds(patched_groups: pd.DataFrame, *, n_folds: int) -> pd.DataFrame:
    """Assign patches to folds with spatial dispersion and row-count balance."""

    patch_summary = patched_groups.groupby("patch_id").agg(
        x_3035=("x_3035", "mean"),
        y_3035=("y_3035", "mean"),
        rows=("rows", "sum"),
        positives=("positives", "sum"),
    )
    patch_summary = patch_summary.reset_index()
    patch_summary["angle"] = np.arctan2(
        patch_summary["y_3035"] - patch_summary["y_3035"].mean(),
        patch_summary["x_3035"] - patch_summary["x_3035"].mean(),
    )
    patch_summary = patch_summary.sort_values(["angle", "x_3035", "y_3035"]).reset_index(drop=True)

    fold_loads = np.zeros(n_folds, dtype=float)
    patch_to_fold: dict[int, int] = {}
    for rank, row in patch_summary.iterrows():
        candidate_order = [(rank + offset) % n_folds for offset in range(n_folds)]
        fold_id = min(candidate_order, key=lambda candidate: fold_loads[candidate])
        patch_to_fold[int(row["patch_id"])] = int(fold_id)
        fold_loads[fold_id] += float(row["rows"])

    result = patched_groups.copy()
    result["fold_id"] = result["patch_id"].map(patch_to_fold).astype(int)
    return result


def default_fold_assignment_path(config: BenchmarkConfig) -> Path:
    """Return the stable fold-assignment path for this configuration."""

    if config.fold_assignment_path is not None:
        return config.fold_assignment_path
    file_name = (
        f"folds_{config.group_column}_k{config.n_folds}_"
        f"patches{config.patches_per_fold}_seed{config.fold_seed}.csv"
    )
    return config.output_dir / file_name


def get_or_create_fold_assignments(df: pd.DataFrame, config: BenchmarkConfig) -> pd.DataFrame:
    """Load existing fold assignments or create deterministic new ones."""

    if not config.no_save:
        config.output_dir.mkdir(parents=True, exist_ok=True)
    fold_path = default_fold_assignment_path(config)
    current_group_summary = build_group_summary(df, config.group_column)
    if fold_path.exists():
        LOGGER.info("Using existing fold assignments: %s", fold_path)
        folds = pd.read_csv(fold_path)
        required = {config.group_column, "patch_id", "fold_id"}
        missing = required - set(folds.columns)
        if missing:
            raise ValueError(f"Fold assignment file is missing columns: {sorted(missing)}")
        validate_fold_assignments(folds, current_group_summary, config)
        return folds

    n_patches = config.n_folds * config.patches_per_fold
    patched = assign_groups_to_balanced_patches(current_group_summary, n_patches=n_patches, seed=config.fold_seed)
    folds = assign_patches_to_folds(patched, n_folds=config.n_folds)
    if not config.no_save:
        folds.to_csv(fold_path, index=False)
        LOGGER.info("Wrote fold assignments: %s", fold_path)
    else:
        LOGGER.info("Generated fold assignments (not saved due to --no-save)")
    return folds


def validate_fold_assignments(
    folds: pd.DataFrame,
    current_group_summary: pd.DataFrame,
    config: BenchmarkConfig,
) -> None:
    """Validate that a reused fold file exactly matches the current table."""

    group_col = config.group_column
    duplicate_groups = folds.loc[folds[group_col].astype(str).duplicated(), group_col].astype(str).tolist()
    if duplicate_groups:
        raise ValueError(
            f"Fold assignment file has duplicate {group_col} values; examples: {duplicate_groups[:10]}"
        )

    fold_groups = set(folds[group_col].astype(str))
    current_groups = set(current_group_summary[group_col].astype(str))
    missing_from_folds = sorted(current_groups - fold_groups)
    extra_in_folds = sorted(fold_groups - current_groups)
    if missing_from_folds or extra_in_folds:
        raise ValueError(
            "Existing fold assignment file does not match the current training table. "
            f"Missing groups in fold file: {missing_from_folds[:20]} "
            f"(n={len(missing_from_folds)}); extra groups in fold file: {extra_in_folds[:20]} "
            f"(n={len(extra_in_folds)}). Delete/regenerate the fold file or pass a matching "
            "--fold-assignment-path."
        )

    expected_folds = set(range(config.n_folds))
    observed_folds = set(pd.to_numeric(folds["fold_id"], errors="raise").astype(int))
    if observed_folds != expected_folds:
        raise ValueError(
            f"Fold assignment file has fold IDs {sorted(observed_folds)}, "
            f"but expected {sorted(expected_folds)} for n_folds={config.n_folds}."
        )

    expected_rows = current_group_summary.set_index(group_col)["rows"].astype(int)
    actual_rows = folds.set_index(group_col)["rows"].astype(int) if "rows" in folds.columns else None
    if actual_rows is not None:
        row_mismatch = expected_rows.compare(actual_rows.reindex(expected_rows.index))
        if not row_mismatch.empty:
            examples = row_mismatch.head(10).to_dict(orient="index")
            raise ValueError(
                "Existing fold assignment file has stale group row counts for the current training table. "
                f"Examples: {examples}. Regenerate folds."
            )


def summarize_folds(folds: pd.DataFrame) -> pd.DataFrame:
    """Summarize group-level fold assignments."""

    return folds.groupby("fold_id").agg(
        groups=("fold_id", "size"),
        patches=("patch_id", "nunique"),
        rows=("rows", "sum"),
        positives=("positives", "sum"),
        area_proxy_km2=("area_proxy_m2", lambda value: value.sum() / 1_000_000),
    ).reset_index()


def make_fold_masks(df: pd.DataFrame, folds: pd.DataFrame, config: BenchmarkConfig, fold_id: int) -> FoldMasks:
    """Create train/validation masks for one fold, with optional boundary buffer."""

    fold_groups = set(folds.loc[folds["fold_id"].eq(fold_id), config.group_column].astype(str))
    groups = df[config.group_column].astype(str)
    validation_mask = groups.isin(fold_groups).to_numpy()
    train_mask = ~validation_mask
    buffer_excluded = np.zeros(len(df), dtype=bool)

    if config.boundary_buffer_m > 0:
        validation_coords = df.loc[validation_mask, ["x_3035", "y_3035"]].to_numpy(dtype=float)
        train_coords = df.loc[train_mask, ["x_3035", "y_3035"]].to_numpy(dtype=float)
        if len(validation_coords) and len(train_coords):
            tree = cKDTree(validation_coords)
            distances, _ = tree.query(train_coords, k=1, distance_upper_bound=config.boundary_buffer_m)
            train_indices = np.flatnonzero(train_mask)
            excluded_indices = train_indices[np.isfinite(distances)]
            buffer_excluded[excluded_indices] = True
            train_mask[excluded_indices] = False
    return FoldMasks(
        fold_id=fold_id,
        train_mask=train_mask,
        validation_mask=validation_mask,
        buffer_excluded_mask=buffer_excluded,
    )


def build_spatial_topology(df: pd.DataFrame, masks: FoldMasks, config: BenchmarkConfig) -> SpatialTopology | None:
    """Build fold-local topology without exposing raw coordinates as features."""

    if not config.provide_topology:
        return None
    required = {"x_3035", "y_3035"}
    missing = required - set(df.columns)
    if missing:
        LOGGER.warning("Topology disabled because coordinate metadata is missing: %s", sorted(missing))
        return None

    res = float(config.grid_resolution_m)
    x_min = float(df["x_3035"].min())
    y_min = float(df["y_3035"].min())
    grid_col = np.rint((df["x_3035"].to_numpy(dtype=float) - x_min) / res).astype(np.int32)
    grid_row = np.rint((df["y_3035"].to_numpy(dtype=float) - y_min) / res).astype(np.int32)
    split = np.full(len(df), "unused", dtype=object)
    split[masks.train_mask] = "train"
    split[masks.validation_mask] = "validation"
    split[masks.buffer_excluded_mask] = "buffer"
    positions = pd.DataFrame(
        {
            "grid_row": grid_row,
            "grid_col": grid_col,
            "split": split,
        },
        index=df.index,
    )
    return SpatialTopology(
        grid_resolution_m=res,
        n_rows=int(grid_row.max()) + 1,
        n_cols=int(grid_col.max()) + 1,
        positions=positions,
    )


def load_model_config(path: Path | None) -> dict[str, Any]:
    """Load model config JSON when provided."""

    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def parse_model_factory_spec(factory_spec: str) -> tuple[str, str]:
    """Parse ``module`` or ``module:function`` model factory specs."""

    if ":" in factory_spec:
        module_name, function_name = factory_spec.split(":", 1)
    else:
        module_name, function_name = factory_spec, "create_model"
    return module_name, function_name


def load_model_factory(factory_spec: str | None) -> Callable[[dict[str, Any]], Any] | None:
    """Load a model factory from ``module`` or ``module:function``."""

    if not factory_spec:
        return None
    module_name, function_name = parse_model_factory_spec(factory_spec)
    module = importlib.import_module(module_name)
    factory = getattr(module, function_name)
    if not callable(factory):
        raise TypeError(f"Model factory is not callable: {factory_spec}")
    return factory


def resolve_model_source_path(factory_spec: str | None) -> Path | None:
    """Resolve the source file for a configured model factory."""

    if not factory_spec:
        return None
    module_name, function_name = parse_model_factory_spec(factory_spec)
    module = importlib.import_module(module_name)
    factory = getattr(module, function_name)
    source = inspect.getsourcefile(factory) or getattr(module, "__file__", None)
    return Path(source).resolve() if source else None


def run_git(path: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a git command at or below ``path``."""

    workdir = path if path.is_dir() else path.parent
    return subprocess.run(
        ["git", "-C", str(workdir), *args],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def collect_git_metadata(path: Path, *, require_clean: bool, label: str) -> dict[str, Any]:
    """Collect git metadata for a path when it belongs to a git repository."""

    resolved = path.resolve()
    root_proc = run_git(resolved, ["rev-parse", "--show-toplevel"])
    if root_proc.returncode != 0:
        if require_clean:
            raise RuntimeError(f"{label} path is not inside a git repository: {resolved}")
        return {
            "available": False,
            "label": label,
            "path": str(resolved),
            "reason": root_proc.stderr.strip() or "not a git repository",
        }

    repo_root = Path(root_proc.stdout.strip()).resolve()

    def git_value(args: list[str]) -> str | None:
        proc = run_git(repo_root, args)
        if proc.returncode != 0:
            return None
        return proc.stdout.strip()

    status = git_value(["status", "--porcelain"]) or ""
    branch = git_value(["rev-parse", "--abbrev-ref", "HEAD"])
    commit = git_value(["rev-parse", "HEAD"])
    short_commit = git_value(["rev-parse", "--short", "HEAD"])
    remote = git_value(["config", "--get", "remote.origin.url"])
    tracked_diff_names = git_value(["diff", "--name-only"]) or ""
    staged_diff_names = git_value(["diff", "--cached", "--name-only"]) or ""
    dirty = bool(status)
    if require_clean and dirty:
        changed = [line for line in status.splitlines()[:20]]
        raise RuntimeError(
            f"{label} git repository has uncommitted changes: {repo_root}. "
            f"Examples: {changed}. Commit/stash changes or rerun without --require-clean-git."
        )

    return {
        "available": True,
        "label": label,
        "path": str(resolved),
        "repo_root": str(repo_root),
        "branch": branch,
        "commit": commit,
        "short_commit": short_commit,
        "remote_origin_url": remote,
        "dirty": dirty,
        "status_porcelain": status.splitlines(),
        "tracked_modified_files": tracked_diff_names.splitlines(),
        "staged_modified_files": staged_diff_names.splitlines(),
    }


def normalize_prediction_bundle(predictions: PredictionBundle | dict[str, Any], index: pd.Index) -> PredictionBundle:
    """Normalize and validate the required three-component prediction bundle."""

    if isinstance(predictions, dict):
        predictions = PredictionBundle(**predictions)
    location_score = pd.Series(predictions.location_score, dtype=float)
    if len(location_score) != len(index):
        raise ValueError("location_score length does not match validation rows")
    location_score.index = index

    if predictions.herd_type_label is None:
        raise ValueError("Model predictions must include herd_type_label for every validation row")
    herd_type_label = pd.Series(predictions.herd_type_label, dtype="string")
    if len(herd_type_label) != len(index):
        raise ValueError("herd_type_label length does not match validation rows")
    herd_type_label.index = index
    if herd_type_label.isna().any():
        raise ValueError("herd_type_label predictions contain missing values")

    if predictions.herd_size is None:
        raise ValueError("Model predictions must include herd_size for every validation row")
    herd_size = pd.Series(predictions.herd_size, dtype=float).clip(lower=0)
    if len(herd_size) != len(index):
        raise ValueError("herd_size length does not match validation rows")
    herd_size.index = index
    if herd_size.isna().any():
        raise ValueError("herd_size predictions contain missing values")

    if predictions.herd_type_proba is None:
        raise ValueError("Model predictions must include herd_type_proba for every validation row")
    herd_type_proba = pd.DataFrame(predictions.herd_type_proba)
    herd_type_proba.columns = herd_type_proba.columns.astype(str)
    if len(herd_type_proba) != len(index):
        raise ValueError("herd_type_proba row count does not match validation rows")
    herd_type_proba.index = index
    if herd_type_proba.empty:
        raise ValueError("herd_type_proba must contain at least one class column")
    if herd_type_proba.isna().any().any():
        raise ValueError("herd_type_proba predictions contain missing values")
    if (herd_type_proba < 0).any().any():
        raise ValueError("herd_type_proba predictions contain negative probabilities")
    proba_row_sums = herd_type_proba.sum(axis=1)
    if (~np.isfinite(proba_row_sums)).any() or (proba_row_sums <= 0).any():
        raise ValueError("herd_type_proba rows must have positive finite probability mass")
    herd_type_proba = herd_type_proba.div(proba_row_sums, axis=0)

    return PredictionBundle(
        location_score=location_score,
        herd_type_label=herd_type_label,
        herd_type_proba=herd_type_proba,
        herd_size=herd_size,
        metadata=predictions.metadata,
    )


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute average precision without sklearn."""

    y_true = y_true.astype(bool)
    positives = int(y_true.sum())
    if positives == 0:
        return math.nan
    order = np.argsort(-y_score, kind="mergesort")
    sorted_true = y_true[order]
    tp = np.cumsum(sorted_true)
    ranks = np.arange(1, len(sorted_true) + 1)
    precision_at_k = tp / ranks
    return float((precision_at_k * sorted_true).sum() / positives)


def recall_at_n(y_true: np.ndarray, y_score: np.ndarray, n: int) -> float:
    """Compute recall among the top-N scored rows."""

    y_true = y_true.astype(bool)
    positives = int(y_true.sum())
    if positives == 0:
        return math.nan
    n = max(1, min(int(n), len(y_true)))
    top_idx = np.argpartition(-y_score, n - 1)[:n]
    return float(y_true[top_idx].sum() / positives)


def nearest_prediction_distances(
    validation: pd.DataFrame,
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    top_n: int,
) -> dict[str, float]:
    """Distance from each true positive cell to nearest top-scored prediction."""

    positives = validation.loc[y_true.astype(bool), ["x_3035", "y_3035"]].to_numpy(dtype=float)
    if len(positives) == 0:
        return {
            "nearest_pred_dist_mean_m": math.nan,
            "nearest_pred_dist_median_m": math.nan,
            "nearest_pred_dist_p90_m": math.nan,
        }
    top_n = max(1, min(top_n, len(validation)))
    top_idx = np.argpartition(-y_score, top_n - 1)[:top_n]
    predicted = validation.iloc[top_idx][["x_3035", "y_3035"]].to_numpy(dtype=float)
    tree = cKDTree(predicted)
    distances, _ = tree.query(positives, k=1)
    return {
        "nearest_pred_dist_mean_m": float(np.mean(distances)),
        "nearest_pred_dist_median_m": float(np.median(distances)),
        "nearest_pred_dist_p90_m": float(np.quantile(distances, 0.90)),
    }


def macro_f1(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Compute macro F1 for labels."""

    labels = sorted(set(y_true.dropna().astype(str)) | set(y_pred.dropna().astype(str)))
    if not labels:
        return math.nan
    scores = []
    for label in labels:
        true_label = y_true.astype(str).eq(label).to_numpy()
        pred_label = y_pred.astype(str).eq(label).to_numpy()
        tp = np.logical_and(true_label, pred_label).sum()
        fp = np.logical_and(~true_label, pred_label).sum()
        fn = np.logical_and(true_label, ~pred_label).sum()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        if precision + recall == 0:
            scores.append(0.0)
        else:
            scores.append(float(2 * precision * recall / (precision + recall)))
    return float(np.mean(scores))


def balanced_accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Compute balanced accuracy for labels."""

    labels = sorted(set(y_true.dropna().astype(str)))
    if not labels:
        return math.nan
    recalls = []
    for label in labels:
        true_label = y_true.astype(str).eq(label).to_numpy()
        if true_label.sum() == 0:
            continue
        pred_label = y_pred.astype(str).eq(label).to_numpy()
        recalls.append(float(np.logical_and(true_label, pred_label).sum() / true_label.sum()))
    return float(np.mean(recalls)) if recalls else math.nan


def multiclass_log_loss(y_true: pd.Series, proba: pd.DataFrame) -> float:
    """Compute multiclass log loss for probability predictions."""

    if proba is None or proba.empty:
        return math.nan
    labels = y_true.astype(str).to_numpy()
    eps = 1e-15
    losses = []
    for row_idx, label in enumerate(labels):
        if label not in proba.columns:
            losses.append(-math.log(eps))
            continue
        p = float(np.clip(proba.iloc[row_idx][label], eps, 1.0 - eps))
        losses.append(-math.log(p))
    return float(np.mean(losses)) if losses else math.nan


def exp_score(value: float, tau: float) -> float:
    """Convert a nonnegative error/distance to a bounded score."""

    if value is None or math.isnan(value):
        return math.nan
    if tau <= 0:
        raise ValueError(f"Tau values must be positive, got {tau}")
    return float(math.exp(-max(float(value), 0.0) / tau))


def weighted_score(components: dict[str, float], weights: dict[str, float]) -> float:
    """Compute a strict weighted score; missing components count as zero."""

    total_weight = float(sum(weights.values()))
    if total_weight <= 0:
        raise ValueError(f"Score weights must sum to a positive value, got {weights}")
    score = 0.0
    for name, weight in weights.items():
        value = components.get(name, math.nan)
        if value is None or math.isnan(value):
            value = 0.0
        score += float(weight) * float(value)
    return float(score / total_weight)


def evaluate_predictions(
    validation: pd.DataFrame,
    predictions: PredictionBundle,
    config: BenchmarkConfig,
) -> dict[str, float]:
    """Evaluate all supported tasks for one validation fold."""

    y_location = validation["herd_type_label"].ne(NEGATIVE_LABEL).to_numpy()
    y_score = pd.Series(predictions.location_score, index=validation.index).to_numpy(dtype=float)
    metrics: dict[str, float] = {
        "location_average_precision": average_precision(y_location, y_score),
        "location_positive_rate": float(y_location.mean()),
        "location_observed_positives": float(y_location.sum()),
        "location_score_sum": float(np.nansum(y_score)),
        "location_count_calibration_ratio": float(np.nansum(y_score) / max(y_location.sum(), 1)),
    }
    for n in config.top_n:
        metrics[f"location_recall_at_{n}"] = recall_at_n(y_location, y_score, n)
    metrics["location_recall_at_num_positives"] = recall_at_n(y_location, y_score, int(max(y_location.sum(), 1)))
    nearest_top_n = int(max(y_location.sum(), 1))
    metrics.update(nearest_prediction_distances(validation, y_location, y_score, top_n=nearest_top_n))

    positive_validation = validation.loc[y_location].copy()
    if predictions.herd_type_label is not None and len(positive_validation):
        pred_type = pd.Series(predictions.herd_type_label, index=validation.index).loc[positive_validation.index]
        true_type = positive_validation["herd_type_label"]
        metrics["farm_type_macro_f1"] = macro_f1(true_type, pred_type)
        metrics["farm_type_balanced_accuracy"] = balanced_accuracy(true_type, pred_type)
    else:
        metrics["farm_type_macro_f1"] = math.nan
        metrics["farm_type_balanced_accuracy"] = math.nan

    if len(positive_validation):
        proba = predictions.herd_type_proba.loc[positive_validation.index]
        metrics["farm_type_log_loss"] = multiclass_log_loss(positive_validation["herd_type_label"], proba)
    else:
        metrics["farm_type_log_loss"] = math.nan

    if predictions.herd_size is not None and len(positive_validation):
        pred_size = pd.Series(predictions.herd_size, index=validation.index).loc[positive_validation.index].clip(lower=0)
        true_size = positive_validation["herd_size"].astype(float).clip(lower=0)
        err = np.log1p(pred_size.to_numpy(dtype=float)) - np.log1p(true_size.to_numpy(dtype=float))
        metrics["herd_size_log1p_mae"] = float(np.mean(np.abs(err)))
        metrics["herd_size_log1p_rmse"] = float(np.sqrt(np.mean(err**2)))
    else:
        metrics["herd_size_log1p_mae"] = math.nan
        metrics["herd_size_log1p_rmse"] = math.nan

    metrics["location_nearest_distance_score"] = exp_score(metrics["nearest_pred_dist_mean_m"], config.tau_loc_m)
    metrics["farm_type_log_loss_score"] = exp_score(metrics["farm_type_log_loss"], config.tau_type)
    metrics["herd_size_score_component"] = exp_score(metrics["herd_size_log1p_mae"], config.tau_size)
    metrics["location_score_component"] = weighted_score(
        {
            "ap": metrics["location_average_precision"],
            "recall_at_p": metrics["location_recall_at_num_positives"],
            "nearest_distance": metrics["location_nearest_distance_score"],
        },
        config.location_score_weights,
    )
    metrics["farm_type_score_component"] = weighted_score(
        {
            "macro_f1": metrics["farm_type_macro_f1"],
            "log_loss": metrics["farm_type_log_loss_score"],
        },
        config.type_score_weights,
    )
    metrics["composite_score"] = composite_score(metrics, config.composite_weights, missing_as_zero=True)
    metrics["composite_score_available_tasks"] = composite_score(
        metrics,
        config.composite_weights,
        missing_as_zero=False,
    )
    return metrics


def composite_score(metrics: dict[str, float], weights: dict[str, float], *, missing_as_zero: bool) -> float:
    """Compute weighted composite score.

    The strict benchmark score uses ``missing_as_zero=True`` so a single-task
    model is not accidentally presented as a full multitask model. The
    available-task score is also reported for debugging single-task components.
    """

    components = {
        "location": metrics.get("location_score_component", math.nan),
        "farm_type": metrics.get("farm_type_score_component", math.nan),
        "herd_size": metrics.get("herd_size_score_component", math.nan),
    }
    total_weight = 0.0
    score = 0.0
    for name, weight in weights.items():
        value = components.get(name, math.nan)
        if value is None or math.isnan(value):
            if missing_as_zero:
                total_weight += weight
            continue
        total_weight += weight
        score += weight * value
    return float(score / total_weight) if total_weight else math.nan


def available_task_composite_score(metrics: dict[str, float], weights: dict[str, float]) -> float:
    """Backward-compatible alias for available-task composite scoring."""

    return composite_score(metrics, weights, missing_as_zero=False)


def summarize_metric_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-fold metrics."""

    rows = []
    for column in metrics.columns:
        if column == "fold_id" or not pd.api.types.is_numeric_dtype(metrics[column]):
            continue
        values = pd.to_numeric(metrics[column], errors="coerce")
        rows.append(
            {
                "metric": column,
                "mean": float(values.mean(skipna=True)),
                "std": float(values.std(skipna=True)),
                "worst": float(values.min(skipna=True)),
                "best": float(values.max(skipna=True)),
                "non_null_folds": int(values.notna().sum()),
            }
        )
    return pd.DataFrame(rows)


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    """Run fold generation and, when requested, model benchmark evaluation."""

    if not config.no_save:
        config.output_dir.mkdir(parents=True, exist_ok=True)
    project_git = collect_git_metadata(
        PROJECT_ROOT,
        require_clean=config.require_clean_git,
        label="project",
    )
    df = load_training_table(config.training_table)
    features = feature_columns(df, config.group_column)
    folds = get_or_create_fold_assignments(df, config)
    fold_summary = summarize_folds(folds)
    fold_summary_path = config.output_dir / f"{config.experiment_name}_fold_summary.csv"
    if not config.no_save:
        fold_summary.to_csv(fold_summary_path, index=False)
    LOGGER.info("Fold summary:\n%s", fold_summary.to_string(index=False))

    if config.dry_run:
        return {
            "mode": "dry_run",
            "fold_summary": str(fold_summary_path),
            "fold_assignments": str(default_fold_assignment_path(config)),
            "feature_count": len(features),
            "excluded_from_features": sorted(set(FORBIDDEN_FEATURE_COLUMNS) | {config.group_column}),
            "topology_provided_to_models": bool(config.provide_topology),
            "git": {
                "label": config.git_label,
                "project": project_git,
                "model": None,
            },
        }

    factory = load_model_factory(config.model_factory)
    if factory is None:
        raise ValueError("No model factory supplied. Use --model-factory module[:function] or --dry-run.")
    model_source_path = resolve_model_source_path(config.model_factory)
    model_git = (
        collect_git_metadata(model_source_path, require_clean=config.require_clean_git, label="model")
        if model_source_path is not None
        else None
    )
    model_config = load_model_config(config.model_config_path)

    fold_metrics: list[dict[str, float]] = []
    experiment_dir = config.output_dir / config.experiment_name
    if not config.no_save:
        experiment_dir.mkdir(parents=True, exist_ok=True)

    for fold_id in range(config.n_folds):
        LOGGER.info("Starting fold %s/%s from scratch", fold_id + 1, config.n_folds)
        masks = make_fold_masks(df, folds, config, fold_id)
        train = df.loc[masks.train_mask]
        validation = df.loc[masks.validation_mask]
        if train.empty or validation.empty:
            raise RuntimeError(f"Fold {fold_id} has empty train or validation split")

        X_train = train[features].copy()
        X_validation = validation[features].copy()
        targets = TargetBundle(
            location=train["herd_type_label"].ne(NEGATIVE_LABEL).astype(int),
            herd_type=train["herd_type_label"].copy(),
            herd_size=train["herd_size"].copy(),
        )
        topology = build_spatial_topology(df, masks, config)
        context = FoldContext(
            fold_id=fold_id,
            feature_columns=tuple(features),
            target_columns=TARGET_COLUMNS,
            group_column=config.group_column,
            train_rows=len(train),
            validation_rows=len(validation),
            topology=topology,
            metadata={
                "boundary_buffer_m": config.boundary_buffer_m,
                "buffer_excluded_rows": int(masks.buffer_excluded_mask.sum()),
                "coordinates_excluded_from_features": True,
                "groups_excluded_from_features": True,
            },
        )

        start = time.time()
        model = factory(dict(model_config))
        fitted = model.fit(X_train, targets, context)
        raw_predictions = fitted.predict(X_validation, context)
        predictions = normalize_prediction_bundle(raw_predictions, validation.index)
        elapsed_s = time.time() - start

        metrics = evaluate_predictions(validation, predictions, config)
        metrics.update(
            {
                "fold_id": float(fold_id),
                "train_rows": float(len(train)),
                "validation_rows": float(len(validation)),
                "buffer_excluded_rows": float(masks.buffer_excluded_mask.sum()),
                "elapsed_s": float(elapsed_s),
            }
        )
        fold_metrics.append(metrics)
        LOGGER.info(
            "Fold %s complete: composite=%.6f location_ap=%.6f type_f1=%s size_mae=%s elapsed=%.1fs",
            fold_id,
            metrics["composite_score"],
            metrics["location_average_precision"],
            metrics.get("farm_type_macro_f1"),
            metrics.get("herd_size_log1p_mae"),
            elapsed_s,
        )

    metrics_df = pd.DataFrame(fold_metrics)
    metric_summary = summarize_metric_table(metrics_df)

    if config.no_save:
        print("\nAll-Fold Aggregate Scores:")
        print(metric_summary.to_string(index=False))
        return {"mode": "no_save", "metrics_summary": metric_summary.to_dict(orient="records")}

    metrics_path = experiment_dir / "fold_metrics.csv"
    summary_path = experiment_dir / "metric_summary.csv"
    metadata_path = experiment_dir / "benchmark_metadata.json"
    metrics_df.to_csv(metrics_path, index=False)
    metric_summary.to_csv(summary_path, index=False)

    metadata = {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(config).items()
        },
        "feature_count": len(features),
        "feature_columns": features,
        "excluded_from_features": sorted(set(FORBIDDEN_FEATURE_COLUMNS) | {config.group_column}),
        "topology_provided": bool(config.provide_topology),
        "git": {
            "label": config.git_label,
            "project": project_git,
            "model": model_git,
        },
        "model_config": model_config,
        "fold_assignments": str(default_fold_assignment_path(config)),
        "fold_summary": str(fold_summary_path),
        "metrics": str(metrics_path),
        "summary": str(summary_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_weights(value: str) -> dict[str, float]:
    """Parse ``location=0.6,farm_type=0.25,herd_size=0.15`` weights."""

    weights: dict[str, float] = {}
    for token in value.split(","):
        if not token.strip():
            continue
        name, raw = token.split("=", 1)
        weights[name.strip()] = float(raw)
    return weights


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Run FarmGuessr model-agnostic spatial CV benchmark.")
    parser.add_argument("--training-table", type=Path, default=DEFAULT_TRAINING_TABLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--experiment-name", default="experiment")
    parser.add_argument("--group-column", default="nuts3_id")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--patches-per-fold", type=int, default=4)
    parser.add_argument("--fold-seed", type=int, default=42)
    parser.add_argument("--boundary-buffer-m", type=float, default=0.0)
    parser.add_argument("--grid-resolution-m", type=float, default=500.0)
    parser.add_argument("--no-topology", action="store_true", help="Do not pass topology helper in FoldContext.")
    parser.add_argument("--top-n", type=int, nargs="+", default=[100, 500, 1000, 5000])
    parser.add_argument("--composite-weights", default="location=0.60,farm_type=0.25,herd_size=0.15")
    parser.add_argument("--location-score-weights", default="ap=0.55,recall_at_p=0.25,nearest_distance=0.20")
    parser.add_argument("--type-score-weights", default="macro_f1=0.75,log_loss=0.25")
    parser.add_argument("--tau-loc-m", type=float, default=5_000.0)
    parser.add_argument("--tau-type", type=float, default=1.0)
    parser.add_argument("--tau-size", type=float, default=1.0)
    parser.add_argument("--fold-assignment-path", type=Path, default=None)
    parser.add_argument("--model-factory", default=None, help="Model factory as module or module:function.")
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--git-label", default=None, help="Optional human-readable git tag/branch/experiment label.")
    parser.add_argument(
        "--require-clean-git",
        action="store_true",
        help="Fail if the project or model source git repository has uncommitted changes.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Create/reuse folds and print summaries without training.")
    parser.add_argument("--no-save", action="store_true", help="Do not save anything to files, just print aggregate scores.")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    """Create benchmark config from CLI arguments."""

    return BenchmarkConfig(
        training_table=args.training_table.expanduser(),
        output_dir=args.output_dir.expanduser(),
        experiment_name=args.experiment_name,
        group_column=args.group_column,
        n_folds=args.n_folds,
        patches_per_fold=args.patches_per_fold,
        fold_seed=args.fold_seed,
        boundary_buffer_m=args.boundary_buffer_m,
        grid_resolution_m=args.grid_resolution_m,
        provide_topology=not args.no_topology,
        top_n=tuple(args.top_n),
        composite_weights=parse_weights(args.composite_weights),
        location_score_weights=parse_weights(args.location_score_weights),
        type_score_weights=parse_weights(args.type_score_weights),
        tau_loc_m=args.tau_loc_m,
        tau_type=args.tau_type,
        tau_size=args.tau_size,
        fold_assignment_path=args.fold_assignment_path.expanduser() if args.fold_assignment_path else None,
        model_factory=args.model_factory,
        model_config_path=args.model_config.expanduser() if args.model_config else None,
        git_label=args.git_label,
        require_clean_git=args.require_clean_git,
        dry_run=args.dry_run,
        no_save=args.no_save,
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""

    configure_logging()
    args = parse_args(argv)
    config = config_from_args(args)
    result = run_benchmark(config)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        LOGGER.error("Interrupted")
        raise SystemExit(130)
