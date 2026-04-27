"""Prepare FarmGuessr feature tables for downstream machine learning.

This script reads the generated geospatial feature Parquets and writes new
ML-oriented Parquets. It never modifies the source feature files.

Default behavior:
* drops row/admin/spatial identifiers that are unsuitable for generalization
* drops geometry polygons because the grid geometry is a constant 500 m square
* keeps training targets separate from feature columns
* keeps NUTS3 as a spatial cross-validation grouping column, not as a feature
* converts cumulative neighborhood summaries into annular summaries where the
  transformation is mathematically meaningful
* one-hot encodes low-cardinality categorical feature columns using the union of
  training and Slovakia categories
* fills missing feature/group values from nearest-neighbor cells where possible
* writes a correlation report for the prepared training feature matrix
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAINING_INPUT = PROJECT_ROOT / "outputs" / "training_grid_features.parquet"
DEFAULT_SLOVAKIA_INPUT = PROJECT_ROOT / "outputs" / "slovakia_candidate_features.parquet"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ml_prepared"

TARGET_COLUMNS = ("herd_type_label", "herd_size")
GROUP_COLUMNS = ("nuts3_id",)
CATEGORICAL_FEATURE_COLUMNS = ("clc_code", "nearest_road_class")

# These are not useful as model features for Slovakia generalization. NUTS3 is
# kept separately as a spatial cross-validation grouping column.
DEFAULT_DROP_COLUMNS = {
    "cell_id",
    "country_code",
    "nuts2_id",
    "lau_id",
    "geometry",
    "clc_raster_value",
    "clc_group",
    "herd_long",
    "herd_lat",
}

RADII_M = (250, 500, 1000, 3000, 5000)
LANDCOVER_SHARE_PREFIXES = (
    "pct_urban",
    "pct_arable",
    "pct_pasture",
    "pct_forest",
    "pct_semi_natural",
    "pct_wetland",
    "pct_water",
)
PROPORTION_PREFIXES = LANDCOVER_SHARE_PREFIXES + ("builtup_pct",)
DENSITY_PREFIXES = (
    "road_density",
    "major_road_density",
    "local_road_density",
    "drainage_density",
)
MEAN_PREFIXES = (
    "elev_mean",
    "slope_mean",
    "ruggedness_mean",
)
ENTROPY_PREFIX = "landcover_entropy"


@dataclass
class PrepConfig:
    """Configuration for ML table preparation."""

    training_input: Path = DEFAULT_TRAINING_INPUT
    slovakia_input: Path = DEFAULT_SLOVAKIA_INPUT
    output_dir: Path = DEFAULT_OUTPUT_DIR
    training_output_name: str = "training_ml_prepared.parquet"
    slovakia_output_name: str = "slovakia_ml_prepared.parquet"
    metadata_output_name: str = "ml_prep_metadata.json"
    correlation_output_name: str = "training_feature_correlations.csv"
    correlation_sample_size: int = 250_000
    correlation_threshold: float = 0.90
    nearest_impute_k: int = 5
    random_seed: int = 42
    keep_lau_id: bool = False


def parquet_columns(path: Path) -> list[str]:
    """Return column names from a Parquet file without reading row data."""

    return list(pq.ParquetFile(path).schema_arrow.names)


def read_table_without_geometry(path: Path) -> pd.DataFrame:
    """Read a Parquet table while skipping geometry if present."""

    columns = [col for col in parquet_columns(path) if col != "geometry"]
    return pd.read_parquet(path, columns=columns)


def drop_unwanted_columns(df: pd.DataFrame, config: PrepConfig, *, is_training: bool) -> pd.DataFrame:
    """Drop columns that should not enter the ML feature tables."""

    drop_columns = set(DEFAULT_DROP_COLUMNS)
    if config.keep_lau_id:
        drop_columns -= {"lau_id"}
    if is_training:
        drop_columns -= set(TARGET_COLUMNS)
    existing = [col for col in drop_columns if col in df.columns]
    return df.drop(columns=existing)


def area_km2(radius_m: int) -> float:
    """Area of a circle with the given radius in square kilometres."""

    return math.pi * radius_m * radius_m / 1_000_000


def cumulative_to_annuli(
    df: pd.DataFrame,
    prefix: str,
    radii: tuple[int, ...] = RADII_M,
) -> list[str]:
    """Convert cumulative circle features into annular features.

    The smallest radius is kept as-is. For each larger radius, the script creates
    ``prefix_annulus_inner_outerm`` and drops the original cumulative outer
    column. This is valid for proportions, means, and density-like quantities
    because they can be converted through area-weighted totals.
    """

    created: list[str] = []
    for inner, outer in zip(radii[:-1], radii[1:]):
        inner_col = f"{prefix}_{inner}m"
        outer_col = f"{prefix}_{outer}m"
        if inner_col not in df.columns or outer_col not in df.columns:
            continue
        inner_area = area_km2(inner)
        outer_area = area_km2(outer)
        annulus_area = outer_area - inner_area
        out_col = f"{prefix}_annulus_{inner}_{outer}m"
        df[out_col] = (df[outer_col] * outer_area - df[inner_col] * inner_area) / annulus_area
        created.append(out_col)
    drop_cols = [f"{prefix}_{radius}m" for radius in radii[1:] if f"{prefix}_{radius}m" in df.columns]
    if drop_cols:
        df.drop(columns=drop_cols, inplace=True)
    return created


def cumulative_sum_to_annular_density(
    df: pd.DataFrame,
    sum_prefix: str = "pop_sum",
    density_prefix: str = "pop_density",
    radii: tuple[int, ...] = RADII_M,
) -> list[str]:
    """Create annular population densities from cumulative population sums."""

    created: list[str] = []
    first_sum = f"{sum_prefix}_{radii[0]}m"
    first_density = f"{density_prefix}_{radii[0]}m"
    if first_sum in df.columns:
        df[first_density] = df[first_sum] / area_km2(radii[0])

    for inner, outer in zip(radii[:-1], radii[1:]):
        inner_col = f"{sum_prefix}_{inner}m"
        outer_col = f"{sum_prefix}_{outer}m"
        if inner_col not in df.columns or outer_col not in df.columns:
            continue
        out_col = f"{density_prefix}_annulus_{inner}_{outer}m"
        df[out_col] = (df[outer_col] - df[inner_col]) / (area_km2(outer) - area_km2(inner))
        created.append(out_col)

    drop_cols = [col for col in df.columns if re.fullmatch(rf"{sum_prefix}_\d+m", col)]
    drop_cols += [
        col
        for col in df.columns
        if re.fullmatch(rf"{density_prefix}_\d+m", col) and col != first_density
    ]
    if drop_cols:
        df.drop(columns=drop_cols, inplace=True)
    return created


def add_annular_landcover_entropy(df: pd.DataFrame, radii: tuple[int, ...] = RADII_M) -> list[str]:
    """Compute entropy for annular land-cover group proportions."""

    created: list[str] = []
    for inner, outer in zip(radii[:-1], radii[1:]):
        cols = [f"{prefix}_annulus_{inner}_{outer}m" for prefix in LANDCOVER_SHARE_PREFIXES]
        if not all(col in df.columns for col in cols):
            continue
        values = df[cols].clip(lower=0, upper=1).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(values > 0, values * np.log(values), 0.0)
        out_col = f"{ENTROPY_PREFIX}_annulus_{inner}_{outer}m"
        df[out_col] = -terms.sum(axis=1)
        created.append(out_col)

    drop_cols = [
        f"{ENTROPY_PREFIX}_{radius}m"
        for radius in radii[1:]
        if f"{ENTROPY_PREFIX}_{radius}m" in df.columns
    ]
    if drop_cols:
        df.drop(columns=drop_cols, inplace=True)
    return created


def transform_radius_features(df: pd.DataFrame) -> dict[str, list[str]]:
    """Replace cumulative radius features with less collinear annular features."""

    created: dict[str, list[str]] = {}
    for prefix in PROPORTION_PREFIXES:
        created[prefix] = cumulative_to_annuli(df, prefix)
    for prefix in DENSITY_PREFIXES:
        created[prefix] = cumulative_to_annuli(df, prefix)
    for prefix in MEAN_PREFIXES:
        created[prefix] = cumulative_to_annuli(df, prefix)
    created["population"] = cumulative_sum_to_annular_density(df)
    created["landcover_entropy"] = add_annular_landcover_entropy(df)
    return created


def split_targets(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split training targets from features."""

    target_cols = [col for col in TARGET_COLUMNS if col in df.columns]
    targets = df[target_cols].copy()
    features = df.drop(columns=target_cols)
    return targets, features


def impute_missing_by_nearest_neighbors(
    df: pd.DataFrame,
    *,
    k: int,
    random_seed: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Fill missing values from nearest cells using EPSG:3035 coordinates.

    Numeric columns use the average of the nearest non-missing neighbors.
    Categorical/group columns use the most common value among the nearest
    non-missing neighbors. If nearest-neighbor imputation is impossible for a
    column, the fallback is the global mean/median-like mode for that table.
    """

    if "x_3035" not in df.columns or "y_3035" not in df.columns:
        return df, {}

    result = df.copy()
    coords = result[["x_3035", "y_3035"]].to_numpy(dtype=float)
    report: dict[str, dict[str, Any]] = {}
    rng = np.random.default_rng(random_seed)

    for col in result.columns:
        if col in TARGET_COLUMNS or col in {"x_3035", "y_3035"}:
            continue
        missing_mask = result[col].isna().to_numpy()
        missing_count = int(missing_mask.sum())
        if missing_count == 0:
            continue
        valid_mask = ~missing_mask
        valid_count = int(valid_mask.sum())
        if valid_count == 0:
            fallback = 0.0 if pd.api.types.is_numeric_dtype(result[col]) else "missing"
            result[col] = result[col].fillna(fallback)
            report[col] = {"missing": missing_count, "method": "constant_fallback", "value": fallback}
            continue

        neighbor_count = min(max(1, k), valid_count)
        tree = cKDTree(coords[valid_mask])
        _, neighbor_idx = tree.query(coords[missing_mask], k=neighbor_count)
        neighbor_idx = np.asarray(neighbor_idx)
        if neighbor_count == 1:
            neighbor_idx = neighbor_idx[:, None]

        valid_values = result.loc[valid_mask, col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(result[col]):
            numeric_values = pd.to_numeric(valid_values, errors="coerce").to_numpy(dtype=float)
            imputed_values = np.nanmean(numeric_values[neighbor_idx], axis=1)
            if np.isnan(imputed_values).any():
                fallback = float(np.nanmean(numeric_values))
                imputed_values = np.where(np.isnan(imputed_values), fallback, imputed_values)
            result.loc[missing_mask, col] = imputed_values
            method = f"nearest_{neighbor_count}_mean"
        else:
            values = valid_values.astype("string").to_numpy()
            imputed = []
            for neighbors in neighbor_idx:
                neighbor_values = pd.Series(values[neighbors]).dropna()
                modes = neighbor_values.mode()
                if modes.empty:
                    modes = valid_values.astype("string").mode()
                if len(modes) > 1:
                    imputed.append(str(modes.iloc[int(rng.integers(0, len(modes)))]))
                else:
                    imputed.append(str(modes.iloc[0]))
            result.loc[missing_mask, col] = imputed
            method = f"nearest_{neighbor_count}_mode"
        report[col] = {"missing": missing_count, "method": method}
    return result, report


def split_group_columns(
    train_features: pd.DataFrame,
    slovakia_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Separate spatial grouping columns from model feature columns."""

    group_cols = [col for col in GROUP_COLUMNS if col in train_features.columns and col in slovakia_features.columns]
    train_groups = train_features[group_cols].copy()
    slovakia_groups = slovakia_features[group_cols].copy()
    return (
        train_groups,
        slovakia_groups,
        train_features.drop(columns=group_cols),
        slovakia_features.drop(columns=group_cols),
    )


def encode_categoricals(
    train_features: pd.DataFrame,
    slovakia_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """One-hot encode string/categorical feature columns with aligned columns."""

    for col in CATEGORICAL_FEATURE_COLUMNS:
        if col in train_features.columns and col in slovakia_features.columns:
            train_features[col] = train_features[col].astype("string")
            slovakia_features[col] = slovakia_features[col].astype("string")

    categorical_cols = [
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
    if not categorical_cols:
        return train_features, slovakia_features, []

    train_n = len(train_features)
    combined = pd.concat([train_features, slovakia_features], axis=0, ignore_index=True)
    combined = pd.get_dummies(combined, columns=categorical_cols, dummy_na=False, dtype=np.uint8)
    return combined.iloc[:train_n].copy(), combined.iloc[train_n:].copy(), categorical_cols


def coerce_bool_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert boolean feature columns to numeric 0/1 columns."""

    result = df.copy()
    for col in result.columns:
        if pd.api.types.is_bool_dtype(result[col]) or str(result[col].dtype) == "boolean":
            result[col] = result[col].astype("float64")
    return result


def impute_feature_nulls(
    train_features: pd.DataFrame,
    slovakia_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Fallback fill for numeric feature nulls using training medians."""

    medians: dict[str, float] = {}
    train = train_features.copy()
    slovakia = slovakia_features.copy()
    for col in train.columns:
        if not pd.api.types.is_numeric_dtype(train[col]):
            continue
        median = train[col].median(skipna=True)
        if pd.isna(median):
            median = 0.0
        medians[col] = float(median)
        train[col] = train[col].fillna(median)
        if col in slovakia.columns:
            slovakia[col] = slovakia[col].fillna(median)
    return train, slovakia, medians


def top_correlations(
    df: pd.DataFrame,
    *,
    sample_size: int,
    threshold: float,
    random_seed: int,
) -> pd.DataFrame:
    """Return high absolute Pearson correlations from a numeric feature matrix."""

    numeric = df.select_dtypes(include=["number", "bool"]).copy()
    constant_cols = [col for col in numeric.columns if numeric[col].nunique(dropna=False) <= 1]
    if constant_cols:
        numeric = numeric.drop(columns=constant_cols)
    if len(numeric) > sample_size:
        numeric = numeric.sample(sample_size, random_state=random_seed)
    corr = numeric.corr(method="pearson").abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = upper.stack().sort_values(ascending=False).rename("abs_pearson").reset_index()
    pairs.columns = ["feature_a", "feature_b", "abs_pearson"]
    return pairs[pairs["abs_pearson"] >= threshold].copy()


def prepare_tables(config: PrepConfig) -> dict[str, Any]:
    """Prepare and write ML training and Slovakia tables."""

    config.output_dir.mkdir(parents=True, exist_ok=True)
    training = read_table_without_geometry(config.training_input)
    slovakia = read_table_without_geometry(config.slovakia_input)

    original_columns = {
        "training": list(training.columns),
        "slovakia": list(slovakia.columns),
    }
    training = drop_unwanted_columns(training, config, is_training=True)
    slovakia = drop_unwanted_columns(slovakia, config, is_training=False)

    annulus_features = {
        "training": transform_radius_features(training),
        "slovakia": transform_radius_features(slovakia),
    }

    targets, train_features = split_targets(training)
    slovakia_features = slovakia.copy()
    train_features = coerce_bool_features(train_features)
    slovakia_features = coerce_bool_features(slovakia_features)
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
    train_features, slovakia_features, encoded_categoricals = encode_categoricals(train_features, slovakia_features)
    train_features, slovakia_features, fallback_medians = impute_feature_nulls(train_features, slovakia_features)

    # Ensure identical feature columns and order for later prediction.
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
        "encoded_categoricals": encoded_categoricals,
        "annulus_features": annulus_features["training"],
        "nearest_neighbor_imputations": {
            "training": train_neighbor_imputations,
            "slovakia": slovakia_neighbor_imputations,
        },
        "fallback_numeric_imputation_columns": sorted(fallback_medians),
        "high_correlation_pairs": int(len(correlations)),
        "notes": [
            "Geometry was dropped because all output geometries are equal-area 500 m grid-cell polygons.",
            "clc_raster_value was dropped because it is an implementation-specific raster category value.",
            "clc_code is kept as the most detailed interpretable CORINE point land-cover class and one-hot encoded.",
            "clc_group is dropped because it is a coarser grouping of clc_code.",
            "nuts3_id is retained as a spatial cross-validation grouping column and not one-hot encoded as a model feature.",
            "herd_long and herd_lat are dropped from the prepared training table.",
            "Missing feature/group values are filled from nearest cells in EPSG:3035 using numeric means or categorical modes.",
            "Population sums were replaced by population densities for 0-250 m and annuli.",
            "Cumulative share/mean/density radius features were replaced by 0-250 m circles plus annuli where valid.",
            "Relief and TPI cumulative radius features are retained because they are not additive annular quantities.",
        ],
    }
    metadata_output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Prepare FarmGuessr feature tables for machine learning.")
    parser.add_argument("--training-input", type=Path, default=DEFAULT_TRAINING_INPUT)
    parser.add_argument("--slovakia-input", type=Path, default=DEFAULT_SLOVAKIA_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--correlation-sample-size", type=int, default=250_000)
    parser.add_argument("--correlation-threshold", type=float, default=0.90)
    parser.add_argument("--nearest-impute-k", type=int, default=7)
    parser.add_argument("--keep-lau-id", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run ML table preparation."""

    args = parse_args()
    config = PrepConfig(
        training_input=args.training_input.expanduser(),
        slovakia_input=args.slovakia_input.expanduser(),
        output_dir=args.output_dir.expanduser(),
        correlation_sample_size=args.correlation_sample_size,
        correlation_threshold=args.correlation_threshold,
        nearest_impute_k=args.nearest_impute_k,
        keep_lau_id=args.keep_lau_id,
    )
    metadata = prepare_tables(config)
    print(json.dumps(metadata["outputs"], indent=2))
    print(json.dumps(metadata["rows"], indent=2))
    print(json.dumps(metadata["columns"], indent=2))
    print(f"High-correlation pairs >= {config.correlation_threshold}: {metadata['high_correlation_pairs']}")


if __name__ == "__main__":
    main()
