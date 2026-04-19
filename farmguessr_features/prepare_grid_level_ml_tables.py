"""Prepare grid-cell-only FarmGuessr feature tables for machine learning.

This preparation pipeline mirrors ``prepare_ml_tables.py`` but removes every
large neighborhood feature before encoding/alignment. Outputs keep point or
single-cell features such as coordinates, point-sampled land cover, population,
terrain, nearest-distance features, and protected-area membership.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from farmguessr_features.prepare_ml_tables import (
    CATEGORICAL_FEATURE_COLUMNS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SLOVAKIA_INPUT,
    DEFAULT_TRAINING_INPUT,
    GROUP_COLUMNS,
    TARGET_COLUMNS,
    coerce_bool_features,
    drop_unwanted_columns,
    impute_feature_nulls,
    impute_missing_by_nearest_neighbors,
    read_table_without_geometry,
    split_group_columns,
    split_targets,
    top_correlations,
)


GRID_AGGREGATE_COLUMN_RE = re.compile(r".*(?:_annulus_\d+_\d+m|_\d+m)$")
GRID_CATEGORICAL_FEATURE_RE = re.compile(r".*(?:_mode_cell|_changed_mode_cell)$")


@dataclass
class GridLevelPrepConfig:
    """Configuration for grid-cell-only ML table preparation."""

    training_input: Path = DEFAULT_TRAINING_INPUT
    slovakia_input: Path = DEFAULT_SLOVAKIA_INPUT
    output_dir: Path = DEFAULT_OUTPUT_DIR
    training_output_name: str = "training_grid_level_ml_prepared.parquet"
    slovakia_output_name: str = "slovakia_grid_level_ml_prepared.parquet"
    metadata_output_name: str = "grid_level_ml_prep_metadata.json"
    correlation_output_name: str = "training_grid_level_feature_correlations.csv"
    correlation_sample_size: int = 250_000
    correlation_threshold: float = 0.90
    nearest_impute_k: int = 5
    random_seed: int = 42
    keep_lau_id: bool = False
    correlation_prune_threshold: float = 0.98


def is_grid_aggregate_column(column: str) -> bool:
    """Return True for radius/annulus features derived from multiple cells."""

    return bool(GRID_AGGREGATE_COLUMN_RE.fullmatch(column))


def drop_grid_aggregate_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop all per-circle and per-annulus aggregate feature columns."""

    aggregate_columns = [col for col in df.columns if is_grid_aggregate_column(col)]
    if not aggregate_columns:
        return df, []
    return df.drop(columns=aggregate_columns), aggregate_columns


def coerce_grid_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Treat categorical grid-derived code columns as categories, not numbers."""

    result = df.copy()
    for col in result.columns:
        if GRID_CATEGORICAL_FEATURE_RE.fullmatch(col):
            result[col] = result[col].astype("string")
    return result


def combined_missing_counts(train_features: pd.DataFrame, slovakia_features: pd.DataFrame) -> dict[str, int]:
    """Return raw missing counts across training and Slovakia feature tables."""

    counts: dict[str, int] = {}
    for col in set(train_features.columns) | set(slovakia_features.columns):
        total = 0
        if col in train_features.columns:
            total += int(train_features[col].isna().sum())
        if col in slovakia_features.columns:
            total += int(slovakia_features[col].isna().sum())
        counts[col] = total
    return counts


def categorical_feature_columns(train_features: pd.DataFrame, slovakia_features: pd.DataFrame) -> list[str]:
    """Return all feature columns that should be one-hot encoded."""

    for col in CATEGORICAL_FEATURE_COLUMNS:
        if col in train_features.columns and col in slovakia_features.columns:
            train_features[col] = train_features[col].astype("string")
            slovakia_features[col] = slovakia_features[col].astype("string")

    return [
        col
        for col in train_features.columns
        if col in slovakia_features.columns
        and col not in GROUP_COLUMNS
        and (
            pd.api.types.is_object_dtype(train_features[col])
            or pd.api.types.is_string_dtype(train_features[col])
            or isinstance(train_features[col].dtype, pd.CategoricalDtype)
        )
    ]


def encode_categoricals_drop_last(
    train_features: pd.DataFrame,
    slovakia_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], dict[str, list[str]]]:
    """One-hot encode categoricals with k-1 aligned dummy columns per source column."""

    categorical_cols = categorical_feature_columns(train_features, slovakia_features)
    if not categorical_cols:
        return train_features, slovakia_features, [], [], {}

    train_n = len(train_features)
    combined = pd.concat([train_features, slovakia_features], axis=0, ignore_index=True)
    combined = pd.get_dummies(combined, columns=categorical_cols, dummy_na=False, dtype=np.uint8)

    dropped_dummy_columns: list[str] = []
    retained_dummy_columns: dict[str, list[str]] = {}
    for col in categorical_cols:
        dummy_cols = sorted(dummy_col for dummy_col in combined.columns if dummy_col.startswith(f"{col}_"))
        if not dummy_cols:
            continue
        drop_col = dummy_cols[-1]
        combined = combined.drop(columns=[drop_col])
        dropped_dummy_columns.append(drop_col)
        retained_dummy_columns[col] = [dummy_col for dummy_col in dummy_cols if dummy_col != drop_col]

    return (
        combined.iloc[:train_n].copy(),
        combined.iloc[train_n:].copy(),
        categorical_cols,
        dropped_dummy_columns,
        retained_dummy_columns,
    )


def source_feature_name(feature: str, categorical_cols: list[str]) -> str:
    """Map an encoded dummy feature back to its source feature column."""

    matches = [col for col in categorical_cols if feature.startswith(f"{col}_")]
    if not matches:
        return feature
    return max(matches, key=len)


def drop_constant_features(
    train_features: pd.DataFrame,
    slovakia_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Drop features that are constant in training."""

    constant_cols = [col for col in train_features.columns if train_features[col].nunique(dropna=False) <= 1]
    if not constant_cols:
        return train_features, slovakia_features, []
    return train_features.drop(columns=constant_cols), slovakia_features.drop(columns=constant_cols), constant_cols


def feature_drop_priority(feature: str) -> int:
    """Return a semantic priority for dropping redundant features; higher drops first."""

    if feature == "pop_sum_cell":
        return 100
    if feature.endswith("_coverage_cell"):
        return 95
    if feature.endswith("_nonzero_share_cell") or feature.endswith("_valid_share_cell"):
        return 80
    if feature.startswith("soil_") and not feature.endswith("_cell"):
        return 70
    if feature in {"elev_mean", "slope_mean", "terrain_ruggedness"}:
        return 65
    return 0


def prune_highly_correlated_features(
    train_features: pd.DataFrame,
    slovakia_features: pd.DataFrame,
    *,
    threshold: float,
    sample_size: int,
    random_seed: int,
    missing_counts: dict[str, int],
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Drop one feature from each highly correlated pair using stable heuristics."""

    numeric = train_features.select_dtypes(include=["number", "bool"]).copy()
    if len(numeric) > sample_size:
        numeric = numeric.sample(sample_size, random_state=random_seed)
    corr = numeric.corr(method="pearson").abs()
    if corr.empty:
        return train_features, slovakia_features, []

    mean_abs_corr = corr.where(~np.eye(len(corr), dtype=bool)).mean(skipna=True).fillna(0.0).to_dict()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = upper.stack().sort_values(ascending=False).rename("abs_pearson").reset_index()
    pairs.columns = ["feature_a", "feature_b", "abs_pearson"]
    pairs = pairs[pairs["abs_pearson"] > threshold]

    drop_cols: set[str] = set()
    decisions: list[dict[str, Any]] = []

    def drop_score(feature: str) -> tuple[int, int, float, str]:
        source = source_feature_name(feature, categorical_cols)
        return (
            feature_drop_priority(feature),
            int(missing_counts.get(source, 0)),
            float(mean_abs_corr.get(feature, 0.0)),
            feature,
        )

    for row in pairs.itertuples(index=False):
        feature_a = str(row.feature_a)
        feature_b = str(row.feature_b)
        if feature_a in drop_cols or feature_b in drop_cols:
            continue
        score_a = drop_score(feature_a)
        score_b = drop_score(feature_b)
        if score_a >= score_b:
            drop_col = feature_a
            keep_col = feature_b
            drop_reason_score = score_a
            keep_score = score_b
        else:
            drop_col = feature_b
            keep_col = feature_a
            drop_reason_score = score_b
            keep_score = score_a
        drop_cols.add(drop_col)
        decisions.append(
            {
                "dropped": drop_col,
                "kept": keep_col,
                "abs_pearson": float(row.abs_pearson),
                "dropped_score": list(drop_reason_score),
                "kept_score": list(keep_score),
            }
        )

    if not drop_cols:
        return train_features, slovakia_features, []
    drop_list = sorted(drop_cols)
    return train_features.drop(columns=drop_list), slovakia_features.drop(columns=drop_list), decisions


def prepare_grid_level_tables(config: GridLevelPrepConfig) -> dict[str, Any]:
    """Prepare and write grid-cell-only ML training and Slovakia tables."""

    config.output_dir.mkdir(parents=True, exist_ok=True)
    training = read_table_without_geometry(config.training_input)
    slovakia = read_table_without_geometry(config.slovakia_input)

    original_columns = {
        "training": list(training.columns),
        "slovakia": list(slovakia.columns),
    }
    training = drop_unwanted_columns(training, config, is_training=True)
    slovakia = drop_unwanted_columns(slovakia, config, is_training=False)

    training, dropped_training_aggregates = drop_grid_aggregate_features(training)
    slovakia, dropped_slovakia_aggregates = drop_grid_aggregate_features(slovakia)
    training = coerce_grid_categorical_features(training)
    slovakia = coerce_grid_categorical_features(slovakia)

    targets, train_features = split_targets(training)
    slovakia_features = slovakia.copy()
    train_features = coerce_bool_features(train_features)
    slovakia_features = coerce_bool_features(slovakia_features)
    pre_imputation_missing_counts = combined_missing_counts(train_features, slovakia_features)
    train_features, train_neighbor_imputations = impute_missing_by_nearest_neighbors(
        train_features,
        k=config.nearest_impute_k,
        random_seed=config.random_seed,
    )
    slovakia_features, slovakia_neighbor_imputations = impute_missing_by_nearest_neighbors(
        slovakia_features,
        k=config.nearest_impute_k,
        random_seed=config.random_seed,
    )
    train_groups, slovakia_groups, train_features, slovakia_features = split_group_columns(
        train_features,
        slovakia_features,
    )
    train_features, slovakia_features, encoded_categoricals, dropped_ohe_columns, retained_ohe_columns = (
        encode_categoricals_drop_last(train_features, slovakia_features)
    )
    fallback_missing_counts = combined_missing_counts(train_features, slovakia_features)
    train_features, slovakia_features, fallback_medians = impute_feature_nulls(train_features, slovakia_features)
    fallback_medians = {
        col: median
        for col, median in fallback_medians.items()
        if fallback_missing_counts.get(col, 0) > 0
    }

    slovakia_features = slovakia_features.reindex(columns=train_features.columns, fill_value=0)
    train_features, slovakia_features, constant_feature_columns = drop_constant_features(
        train_features,
        slovakia_features,
    )
    train_features, slovakia_features, correlation_pruned_features = prune_highly_correlated_features(
        train_features,
        slovakia_features,
        threshold=config.correlation_prune_threshold,
        sample_size=config.correlation_sample_size,
        random_seed=config.random_seed,
        missing_counts=pre_imputation_missing_counts,
        categorical_cols=encoded_categoricals,
    )
    training_prepared = pd.concat(
        [
            targets.reset_index(drop=True),
            train_groups.reset_index(drop=True),
            train_features.reset_index(drop=True),
        ],
        axis=1,
    )
    slovakia_prepared = pd.concat(
        [slovakia_groups.reset_index(drop=True), slovakia_features.reset_index(drop=True)],
        axis=1,
    )

    training_output = config.output_dir / config.training_output_name
    slovakia_output = config.output_dir / config.slovakia_output_name
    correlation_output = config.output_dir / config.correlation_output_name
    metadata_output = config.output_dir / config.metadata_output_name

    training_prepared.to_parquet(training_output, index=False)
    slovakia_prepared.to_parquet(slovakia_output, index=False)
    correlations = top_correlations(
        train_features,
        sample_size=config.correlation_sample_size,
        threshold=config.correlation_threshold,
        random_seed=config.random_seed,
    )
    correlations.to_csv(correlation_output, index=False)

    metadata: dict[str, Any] = {
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()},
        "inputs": {
            "training": str(config.training_input),
            "slovakia": str(config.slovakia_input),
        },
        "outputs": {
            "training": str(training_output),
            "slovakia": str(slovakia_output),
            "correlations": str(correlation_output),
        },
        "rows": {
            "training": int(len(training_prepared)),
            "slovakia": int(len(slovakia_prepared)),
        },
        "columns": {
            "training": int(training_prepared.shape[1]),
            "slovakia": int(slovakia_prepared.shape[1]),
            "training_features": int(train_features.shape[1]),
        },
        "target_columns": list(targets.columns),
        "spatial_group_columns": list(train_groups.columns),
        "dropped_columns": sorted(
            set(original_columns["training"] + original_columns["slovakia"])
            - set(training_prepared.columns)
            - set(slovakia_prepared.columns)
            - set(targets.columns)
        ),
        "dropped_grid_aggregate_columns": {
            "training": dropped_training_aggregates,
            "slovakia": dropped_slovakia_aggregates,
        },
        "encoded_categoricals": encoded_categoricals,
        "dropped_ohe_reference_columns": dropped_ohe_columns,
        "retained_ohe_columns": retained_ohe_columns,
        "dropped_constant_feature_columns": constant_feature_columns,
        "correlation_prune_threshold": config.correlation_prune_threshold,
        "correlation_pruned_features": correlation_pruned_features,
        "nearest_neighbor_imputations": {
            "training": train_neighbor_imputations,
            "slovakia": slovakia_neighbor_imputations,
        },
        "fallback_numeric_imputation_columns": sorted(fallback_medians),
        "high_correlation_pairs": int(len(correlations)),
        "notes": [
            "This table is intended for grid-cell-only models.",
            "Training labels are inherited from the raw grid feature table, whose cells use the herd-type dominance/allowed-mixture rule.",
            "Geometry was dropped because all output geometries are equal-area grid-cell polygons.",
            "All per-circle and per-annulus aggregate columns ending in a radius suffix such as _250m or _5000m were dropped.",
            "clc_raster_value was dropped because it is an implementation-specific raster category value.",
            "clc_code is kept as the most detailed interpretable CORINE point land-cover class and one-hot encoded.",
            "nuts3_id is retained as a spatial cross-validation grouping column and not one-hot encoded as a model feature.",
            "herd_long and herd_lat are dropped from the prepared training table.",
            "Missing feature/group values are filled from nearest cells in EPSG:3035 using numeric means or categorical modes.",
            "Categorical feature columns are one-hot encoded with one reference category dropped per source column.",
            f"After OHE, constant training features and one side of feature pairs with abs(Pearson) > {config.correlation_prune_threshold} are dropped.",
        ],
    }
    metadata_output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Prepare grid-cell-only FarmGuessr feature tables for machine learning.")
    parser.add_argument("--training-input", type=Path, default=DEFAULT_TRAINING_INPUT)
    parser.add_argument("--slovakia-input", type=Path, default=DEFAULT_SLOVAKIA_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--training-output-name", default="training_grid_level_ml_prepared.parquet")
    parser.add_argument("--slovakia-output-name", default="slovakia_grid_level_ml_prepared.parquet")
    parser.add_argument("--metadata-output-name", default="grid_level_ml_prep_metadata.json")
    parser.add_argument("--correlation-output-name", default="training_grid_level_feature_correlations.csv")
    parser.add_argument("--correlation-sample-size", type=int, default=250_000)
    parser.add_argument("--correlation-threshold", type=float, default=0.90)
    parser.add_argument("--correlation-prune-threshold", type=float, default=0.98)
    parser.add_argument("--nearest-impute-k", type=int, default=5)
    parser.add_argument("--keep-lau-id", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run grid-cell-only ML table preparation."""

    args = parse_args()
    config = GridLevelPrepConfig(
        training_input=args.training_input.expanduser(),
        slovakia_input=args.slovakia_input.expanduser(),
        output_dir=args.output_dir.expanduser(),
        training_output_name=args.training_output_name,
        slovakia_output_name=args.slovakia_output_name,
        metadata_output_name=args.metadata_output_name,
        correlation_output_name=args.correlation_output_name,
        correlation_sample_size=args.correlation_sample_size,
        correlation_threshold=args.correlation_threshold,
        correlation_prune_threshold=args.correlation_prune_threshold,
        nearest_impute_k=args.nearest_impute_k,
        keep_lau_id=args.keep_lau_id,
    )
    metadata = prepare_grid_level_tables(config)
    print(json.dumps(metadata["outputs"], indent=2))
    print(json.dumps(metadata["rows"], indent=2))
    print(json.dumps(metadata["columns"], indent=2))
    print(f"High-correlation pairs >= {config.correlation_threshold}: {metadata['high_correlation_pairs']}")


if __name__ == "__main__":
    main()
