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
    parquet_columns,
    read_table_without_geometry,
    split_group_columns,
    split_targets,
    top_correlations,
)


GRID_AGGREGATE_COLUMN_RE = re.compile(r".*(?:_annulus_\d+_\d+m|_\d+m)$")
GRID_CATEGORICAL_FEATURE_RE = re.compile(r".*(?:_mode_cell|_changed_mode_cell)$")
ANIMAL_COUNT_PREFIX = "animal_count_"
DEFAULT_TERRAIN_REFERENCE_TABLE = DEFAULT_OUTPUT_DIR / "training_grid_level_ml_prepared.parquet"
DEFAULT_REFERENCE_FEATURE_TABLE = DEFAULT_TERRAIN_REFERENCE_TABLE
TERRAIN_FEATURE_RE = re.compile(r".*(?:elev|slope|rugged|relief|tpi|terrain).*", re.IGNORECASE)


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
    align_to_reference_features: bool = True
    reference_feature_table: Path = DEFAULT_REFERENCE_FEATURE_TABLE
    keep_reference_terrain_features: bool = True
    terrain_reference_table: Path = DEFAULT_TERRAIN_REFERENCE_TABLE


@dataclass
class GridLevelAnimalCountPrepConfig(GridLevelPrepConfig):
    """Configuration for grid-level ML preparation with per-cell animal-count targets."""

    training_output_name: str = "training_animal_counts_ml_prepared_grid_level_200m.parquet"
    slovakia_output_name: str = "slovakia_animal_counts_ml_prepared_grid_level_200m.parquet"
    metadata_output_name: str = "animal_counts_ml_prep_metadata_grid_level_200m.json"
    correlation_output_name: str = "training_animal_counts_feature_correlations_grid_level_200m.csv"
    grid_resolution_m: int = 200
    animal_count_prefix: str = ANIMAL_COUNT_PREFIX


def is_grid_aggregate_column(column: str) -> bool:
    """Return True for radius/annulus features derived from multiple cells."""

    return bool(GRID_AGGREGATE_COLUMN_RE.fullmatch(column))


def drop_grid_aggregate_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop all per-circle and per-annulus aggregate feature columns."""

    aggregate_columns = [col for col in df.columns if is_grid_aggregate_column(col)]
    if not aggregate_columns:
        return df, []
    return df.drop(columns=aggregate_columns), aggregate_columns


def reference_terrain_feature_columns(config: GridLevelPrepConfig) -> list[str]:
    """Return terrain feature columns from the configured prepared reference table."""

    if not config.keep_reference_terrain_features:
        return []
    if not config.terrain_reference_table.exists():
        raise FileNotFoundError(
            f"Terrain reference table does not exist: {config.terrain_reference_table}"
        )
    return [
        col
        for col in parquet_columns(config.terrain_reference_table)
        if TERRAIN_FEATURE_RE.fullmatch(col)
    ]


def reference_feature_columns(config: GridLevelPrepConfig) -> list[str]:
    """Return model feature columns from the configured prepared reference table."""

    if not config.align_to_reference_features:
        return []
    if not config.reference_feature_table.exists():
        raise FileNotFoundError(
            f"Reference feature table does not exist: {config.reference_feature_table}"
        )
    excluded = set(TARGET_COLUMNS) | set(GROUP_COLUMNS)
    return [
        col
        for col in parquet_columns(config.reference_feature_table)
        if col not in excluded
    ]


def apply_reference_feature_set(
    train_features: pd.DataFrame,
    slovakia_features: pd.DataFrame,
    reference_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Align training and Slovakia feature matrices exactly to a reference feature list."""

    if not reference_columns:
        common_columns = list(train_features.columns)
        return (
            train_features,
            slovakia_features.reindex(columns=common_columns, fill_value=0),
            {
                "reference_feature_columns": [],
                "missing_training_reference_features": [],
                "missing_slovakia_reference_features": [],
                "dropped_training_non_reference_features": [],
                "dropped_slovakia_non_reference_features": [],
            },
        )

    reference_set = set(reference_columns)
    report = {
        "reference_feature_columns": list(reference_columns),
        "missing_training_reference_features": [
            col for col in reference_columns if col not in train_features.columns
        ],
        "missing_slovakia_reference_features": [
            col for col in reference_columns if col not in slovakia_features.columns
        ],
        "dropped_training_non_reference_features": [
            col for col in train_features.columns if col not in reference_set
        ],
        "dropped_slovakia_non_reference_features": [
            col for col in slovakia_features.columns if col not in reference_set
        ],
    }
    return (
        train_features.reindex(columns=reference_columns, fill_value=0),
        slovakia_features.reindex(columns=reference_columns, fill_value=0),
        report,
    )


def validate_reference_terrain_features(
    reference_columns: list[str],
    train_features: pd.DataFrame,
    slovakia_features: pd.DataFrame,
) -> None:
    """Ensure protected reference terrain features are available in both feature tables."""

    if not reference_columns:
        return
    missing_train = [col for col in reference_columns if col not in train_features.columns]
    missing_slovakia = [col for col in reference_columns if col not in slovakia_features.columns]
    if missing_train or missing_slovakia:
        raise ValueError(
            "Reference terrain features are missing from prepared feature inputs: "
            f"training={missing_train}, slovakia={missing_slovakia}"
        )


def apply_reference_terrain_feature_set(
    train_features: pd.DataFrame,
    slovakia_features: pd.DataFrame,
    reference_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Keep exactly the terrain features present in the reference table."""

    if not reference_columns:
        return train_features, slovakia_features, []
    validate_reference_terrain_features(reference_columns, train_features, slovakia_features)
    protected = set(reference_columns)
    drop_columns = sorted(
        col
        for col in set(train_features.columns).union(slovakia_features.columns)
        if TERRAIN_FEATURE_RE.fullmatch(col) and col not in protected
    )
    existing_train = [col for col in drop_columns if col in train_features.columns]
    existing_slovakia = [col for col in drop_columns if col in slovakia_features.columns]
    return (
        train_features.drop(columns=existing_train),
        slovakia_features.drop(columns=existing_slovakia),
        drop_columns,
    )


def slugify_feature_value(value: Any) -> str:
    """Return a stable ASCII slug suitable for a generated feature name."""

    slug = re.sub(r"[^0-9a-zA-Z]+", "_", str(value).strip().lower()).strip("_")
    return slug or "unknown"


def add_grid_origin_columns(df: pd.DataFrame, *, grid_resolution_m: int) -> pd.DataFrame:
    """Add lower-left grid origin columns derived from grid-cell centroids."""

    missing = {"x_3035", "y_3035"} - set(df.columns)
    if missing:
        raise ValueError(f"Grid table is missing coordinate columns needed for cell joins: {sorted(missing)}")
    result = df.copy()
    res = int(grid_resolution_m)
    result["_cell_x0"] = (
        np.floor((pd.to_numeric(result["x_3035"], errors="coerce") - res / 2) / res).astype("int64") * res
    )
    result["_cell_y0"] = (
        np.floor((pd.to_numeric(result["y_3035"], errors="coerce") - res / 2) / res).astype("int64") * res
    )
    return result


def build_animal_count_targets(
    config: GridLevelAnimalCountPrepConfig,
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """Build per-cell herd-size sums by non-backyard herd type."""

    from farmguessr_features.pipeline import EXCLUDED_HERD_TYPE_LABELS, PipelineConfig, load_local_herd_records

    pipeline_config = PipelineConfig(grid_resolution_m=int(config.grid_resolution_m))
    herds = load_local_herd_records(pipeline_config)
    required = {"country_code", "herd_type_name", "herd_size", "x_3035", "y_3035"}
    missing = required - set(herds.columns)
    if missing:
        raise ValueError(f"Herd records are missing columns needed for animal-count targets: {sorted(missing)}")

    labeled = herds[
        herds["herd_type_name"].notna()
        & ~herds["herd_type_name"].isin(EXCLUDED_HERD_TYPE_LABELS)
        & pd.to_numeric(herds["herd_size"], errors="coerce").notna()
    ].copy()
    categories = sorted(str(value) for value in labeled["herd_type_name"].dropna().unique())
    category_columns = {
        category: f"{config.animal_count_prefix}{slugify_feature_value(category)}"
        for category in categories
    }

    columns = ["country_code", "_cell_x0", "_cell_y0", *category_columns.values()]
    if labeled.empty:
        return pd.DataFrame(columns=columns), list(category_columns.values()), category_columns

    res = int(config.grid_resolution_m)
    labeled["herd_size"] = pd.to_numeric(labeled["herd_size"], errors="coerce").fillna(0.0)
    labeled["_cell_x0"] = (
        np.floor(pd.to_numeric(labeled["x_3035"], errors="coerce") / res).astype("int64") * res
    )
    labeled["_cell_y0"] = (
        np.floor(pd.to_numeric(labeled["y_3035"], errors="coerce") / res).astype("int64") * res
    )
    grouped = (
        labeled.groupby(["country_code", "_cell_x0", "_cell_y0", "herd_type_name"], dropna=False)["herd_size"]
        .sum()
        .reset_index()
    )
    pivot = grouped.pivot_table(
        index=["country_code", "_cell_x0", "_cell_y0"],
        columns="herd_type_name",
        values="herd_size",
        aggfunc="sum",
    ).fillna(0.0).reset_index()
    pivot = pivot.rename(columns=category_columns)
    for column in category_columns.values():
        if column not in pivot.columns:
            pivot[column] = 0.0
    return pivot[columns], list(category_columns.values()), category_columns


def attach_animal_count_targets(
    training: pd.DataFrame,
    config: GridLevelAnimalCountPrepConfig,
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """Attach per-category animal-count targets to the raw training grid."""

    missing = {"country_code", "x_3035", "y_3035"} - set(training.columns)
    if missing:
        raise ValueError(
            f"Training table is missing columns needed for animal-count target joins: {sorted(missing)}"
        )

    targets, target_columns, category_columns = build_animal_count_targets(config)
    with_origins = add_grid_origin_columns(training, grid_resolution_m=config.grid_resolution_m)
    merged = with_origins.merge(targets, on=["country_code", "_cell_x0", "_cell_y0"], how="left")
    if target_columns:
        merged[target_columns] = merged[target_columns].fillna(0.0)
    return merged.drop(columns=["_cell_x0", "_cell_y0"]), target_columns, category_columns


def split_named_targets(df: pd.DataFrame, target_columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split explicitly named target columns from the feature table."""

    existing = [col for col in target_columns if col in df.columns]
    targets = df[existing].copy()
    features = df.drop(columns=existing)
    return targets, features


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
    *,
    protected_features: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Drop features that are constant in training."""

    protected_features = protected_features or set()
    constant_cols = [
        col
        for col in train_features.columns
        if col not in protected_features and train_features[col].nunique(dropna=False) <= 1
    ]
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
    protected_features: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Drop one feature from each highly correlated pair using stable heuristics."""

    protected_features = protected_features or set()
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
        if feature_a in protected_features and feature_b in protected_features:
            continue
        if feature_a in protected_features:
            drop_col = feature_b
            keep_col = feature_a
            drop_reason_score = drop_score(drop_col)
            keep_score = drop_score(keep_col)
            drop_cols.add(drop_col)
            decisions.append(
                {
                    "dropped": drop_col,
                    "kept": keep_col,
                    "abs_pearson": float(row.abs_pearson),
                    "dropped_score": list(drop_reason_score),
                    "kept_score": list(keep_score),
                    "protected_keep": True,
                }
            )
            continue
        if feature_b in protected_features:
            drop_col = feature_a
            keep_col = feature_b
            drop_reason_score = drop_score(drop_col)
            keep_score = drop_score(keep_col)
            drop_cols.add(drop_col)
            decisions.append(
                {
                    "dropped": drop_col,
                    "kept": keep_col,
                    "abs_pearson": float(row.abs_pearson),
                    "dropped_score": list(drop_reason_score),
                    "kept_score": list(keep_score),
                    "protected_keep": True,
                }
            )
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
    reference_columns = reference_feature_columns(config)
    reference_terrain_columns = reference_terrain_feature_columns(config)
    protected_features = set(reference_columns) | set(reference_terrain_columns)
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
    train_features, slovakia_features, dropped_non_reference_terrain_features = apply_reference_terrain_feature_set(
        train_features,
        slovakia_features,
        reference_terrain_columns,
    )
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

    if reference_columns:
        train_features, slovakia_features, reference_feature_alignment = apply_reference_feature_set(
            train_features,
            slovakia_features,
            reference_columns,
        )
        constant_feature_columns: list[str] = []
        correlation_pruned_features: list[dict[str, Any]] = []
    else:
        slovakia_features = slovakia_features.reindex(columns=train_features.columns, fill_value=0)
        reference_feature_alignment = {}
        validate_reference_terrain_features(reference_terrain_columns, train_features, slovakia_features)
        train_features, slovakia_features, constant_feature_columns = drop_constant_features(
            train_features,
            slovakia_features,
            protected_features=protected_features,
        )
        train_features, slovakia_features, correlation_pruned_features = prune_highly_correlated_features(
            train_features,
            slovakia_features,
            threshold=config.correlation_prune_threshold,
            sample_size=config.correlation_sample_size,
            random_seed=config.random_seed,
            missing_counts=pre_imputation_missing_counts,
            categorical_cols=encoded_categoricals,
            protected_features=protected_features,
        )
        slovakia_features = slovakia_features.reindex(columns=train_features.columns, fill_value=0)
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
        "reference_feature_alignment": reference_feature_alignment,
        "protected_reference_terrain_features": reference_terrain_columns,
        "dropped_non_reference_terrain_features": dropped_non_reference_terrain_features,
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


def prepare_grid_level_animal_count_tables(config: GridLevelAnimalCountPrepConfig) -> dict[str, Any]:
    """Prepare grid-cell ML tables with per-cell animal-count target columns."""

    config.output_dir.mkdir(parents=True, exist_ok=True)
    reference_columns = reference_feature_columns(config)
    reference_terrain_columns = reference_terrain_feature_columns(config)
    protected_features = set(reference_columns) | set(reference_terrain_columns)
    training = read_table_without_geometry(config.training_input)
    slovakia = read_table_without_geometry(config.slovakia_input)
    training, animal_count_columns, animal_count_category_map = attach_animal_count_targets(training, config)

    original_columns = {
        "training": list(training.columns),
        "slovakia": list(slovakia.columns),
    }
    training = drop_unwanted_columns(training, config, is_training=False)
    slovakia = drop_unwanted_columns(slovakia, config, is_training=False)
    training = training.drop(columns=[col for col in TARGET_COLUMNS if col in training.columns])

    training, dropped_training_aggregates = drop_grid_aggregate_features(training)
    slovakia, dropped_slovakia_aggregates = drop_grid_aggregate_features(slovakia)
    training = coerce_grid_categorical_features(training)
    slovakia = coerce_grid_categorical_features(slovakia)

    targets, train_features = split_named_targets(training, animal_count_columns)
    slovakia_features = slovakia.copy()
    train_features, slovakia_features, dropped_non_reference_terrain_features = apply_reference_terrain_feature_set(
        train_features,
        slovakia_features,
        reference_terrain_columns,
    )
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

    if reference_columns:
        train_features, slovakia_features, reference_feature_alignment = apply_reference_feature_set(
            train_features,
            slovakia_features,
            reference_columns,
        )
        constant_feature_columns: list[str] = []
        correlation_pruned_features: list[dict[str, Any]] = []
    else:
        slovakia_features = slovakia_features.reindex(columns=train_features.columns, fill_value=0)
        reference_feature_alignment = {}
        validate_reference_terrain_features(reference_terrain_columns, train_features, slovakia_features)
        train_features, slovakia_features, constant_feature_columns = drop_constant_features(
            train_features,
            slovakia_features,
            protected_features=protected_features,
        )
        train_features, slovakia_features, correlation_pruned_features = prune_highly_correlated_features(
            train_features,
            slovakia_features,
            threshold=config.correlation_prune_threshold,
            sample_size=config.correlation_sample_size,
            random_seed=config.random_seed,
            missing_counts=pre_imputation_missing_counts,
            categorical_cols=encoded_categoricals,
            protected_features=protected_features,
        )
        slovakia_features = slovakia_features.reindex(columns=train_features.columns, fill_value=0)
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
            "animal_count_targets": int(len(animal_count_columns)),
        },
        "target_columns": animal_count_columns,
        "animal_count_category_map": animal_count_category_map,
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
        "reference_feature_alignment": reference_feature_alignment,
        "protected_reference_terrain_features": reference_terrain_columns,
        "dropped_non_reference_terrain_features": dropped_non_reference_terrain_features,
        "correlation_prune_threshold": config.correlation_prune_threshold,
        "correlation_pruned_features": correlation_pruned_features,
        "nearest_neighbor_imputations": {
            "training": train_neighbor_imputations,
            "slovakia": slovakia_neighbor_imputations,
        },
        "fallback_numeric_imputation_columns": sorted(fallback_medians),
        "high_correlation_pairs": int(len(correlations)),
        "notes": [
            "This table is intended for grid-cell-only models with per-category animal-count targets.",
            "Backyard herd records are excluded from all animal-count target columns.",
            "No dominant herd-type label, mixed label, total herd-size target, herd coordinate, or farm-count target is retained.",
            "Animal-count target columns are present only in the training table, so autoencoder feature selection "
            "based on common numeric columns will not use them as inputs.",
            "Geometry was dropped because all output geometries are equal-area grid-cell polygons.",
            "All per-circle and per-annulus aggregate columns ending in a radius suffix such as _250m or _5000m were dropped.",
            "clc_raster_value was dropped because it is an implementation-specific raster category value.",
            "clc_code is kept as the most detailed interpretable CORINE point land-cover class and one-hot encoded.",
            "nuts3_id is retained as a spatial cross-validation grouping column and not one-hot encoded as a model feature.",
            "Missing feature/group values are filled from nearest cells in EPSG:3035 using numeric means or categorical modes.",
            "Categorical feature columns are one-hot encoded with one reference category dropped per source column.",
            f"After OHE, constant training features and one side of feature pairs with abs(Pearson) > {config.correlation_prune_threshold} are dropped.",
        ],
    }
    metadata_output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(
        description="Prepare grid-cell-only FarmGuessr feature tables for machine learning."
    )
    parser.add_argument(
        "--animal-count-targets",
        action="store_true",
        help="Create training-only per-herd-type animal-count target columns instead of herd_type_label/herd_size targets.",
        default=True
    )
    parser.add_argument("--training-input", type=Path, default=DEFAULT_TRAINING_INPUT)
    parser.add_argument("--slovakia-input", type=Path, default=DEFAULT_SLOVAKIA_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--training-output-name", default="training_grid_level_ml_prepared_mass.parquet")
    parser.add_argument("--slovakia-output-name", default="slovakia_grid_level_ml_prepared_mass.parquet")
    parser.add_argument("--metadata-output-name", default="grid_level_ml_prep_metadata_mass.json")
    parser.add_argument("--correlation-output-name", default="training_grid_level_feature_correlations_mass.csv")
    parser.add_argument("--correlation-sample-size", type=int, default=250_000)
    parser.add_argument("--correlation-threshold", type=float, default=0.90)
    parser.add_argument("--correlation-prune-threshold", type=float, default=0.98)
    parser.add_argument("--nearest-impute-k", type=int, default=5)
    parser.add_argument("--keep-lau-id", action="store_true")
    parser.add_argument("--grid-resolution-m", type=int, default=200)
    parser.add_argument(
        "--no-reference-feature-alignment",
        action="store_false",
        dest="align_to_reference_features",
        help="Disable exact feature alignment to the prepared reference table.",
    )
    parser.add_argument(
        "--reference-feature-table",
        type=Path,
        default=DEFAULT_REFERENCE_FEATURE_TABLE,
        help="Prepared table whose non-target, non-group columns define the final feature set and order.",
    )
    parser.add_argument(
        "--keep-reference-terrain-features",
        action="store_true",
        help="Keep exactly the terrain feature columns found in the terrain reference table.",
        default=True
    )
    parser.add_argument(
        "--terrain-reference-table",
        type=Path,
        default=DEFAULT_TERRAIN_REFERENCE_TABLE,
        help="Prepared table whose terrain columns define the terrain feature set to keep.",
    )
    return parser.parse_args()


def main() -> None:
    """Run grid-cell-only ML table preparation."""

    args = parse_args()
    animal_count_defaults = GridLevelAnimalCountPrepConfig()
    config_kwargs = {
        "training_input": args.training_input.expanduser(),
        "slovakia_input": args.slovakia_input.expanduser(),
        "output_dir": args.output_dir.expanduser(),
        "training_output_name": args.training_output_name,
        "slovakia_output_name": args.slovakia_output_name,
        "metadata_output_name": args.metadata_output_name,
        "correlation_output_name": args.correlation_output_name,
        "correlation_sample_size": args.correlation_sample_size,
        "correlation_threshold": args.correlation_threshold,
        "correlation_prune_threshold": args.correlation_prune_threshold,
        "nearest_impute_k": args.nearest_impute_k,
        "keep_lau_id": args.keep_lau_id,
        "align_to_reference_features": args.align_to_reference_features,
        "reference_feature_table": args.reference_feature_table.expanduser(),
        "keep_reference_terrain_features": args.keep_reference_terrain_features,
        "terrain_reference_table": args.terrain_reference_table.expanduser(),
    }
    if args.animal_count_targets:
        if args.training_output_name == GridLevelPrepConfig.training_output_name:
            config_kwargs["training_output_name"] = animal_count_defaults.training_output_name
        if args.slovakia_output_name == GridLevelPrepConfig.slovakia_output_name:
            config_kwargs["slovakia_output_name"] = animal_count_defaults.slovakia_output_name
        if args.metadata_output_name == GridLevelPrepConfig.metadata_output_name:
            config_kwargs["metadata_output_name"] = animal_count_defaults.metadata_output_name
        if args.correlation_output_name == GridLevelPrepConfig.correlation_output_name:
            config_kwargs["correlation_output_name"] = animal_count_defaults.correlation_output_name
        config = GridLevelAnimalCountPrepConfig(
            **config_kwargs,
            grid_resolution_m=args.grid_resolution_m,
        )
        metadata = prepare_grid_level_animal_count_tables(config)
    else:
        config = GridLevelPrepConfig(**config_kwargs)
        metadata = prepare_grid_level_tables(config)
    print(json.dumps(metadata["outputs"], indent=2))
    print(json.dumps(metadata["rows"], indent=2))
    print(json.dumps(metadata["columns"], indent=2))
    print(f"High-correlation pairs >= {config.correlation_threshold}: {metadata['high_correlation_pairs']}")


if __name__ == "__main__":
    main()
