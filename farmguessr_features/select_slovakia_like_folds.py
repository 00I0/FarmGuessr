"""Rank connected training-country NUTS3 blocks by similarity to Slovakia.

The selector compares pooled training-country NUTS3 groups against the Slovakia
prepared grid-level table using only model input features. Target columns are
kept only for diagnostics.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from shapely.ops import unary_union


matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOGGER = logging.getLogger("farmguessr_features.select_slovakia_like_folds")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAINING_TABLE = PROJECT_ROOT / "outputs" / "ml_prepared" / "training_ml_prepared_grid_level_200m_mass.parquet"
DEFAULT_SLOVAKIA_TABLE = PROJECT_ROOT / "outputs" / "ml_prepared" / "slovakia_ml_prepared_grid_level_200m_mass.parquet"
DEFAULT_NUTS3_BOUNDARIES = PROJECT_ROOT / "cache" / "raw" / "admin" / "NUTS_RG_01M_2021_3035_LEVL_3.geojson"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "slovakia_like_folds" / 'larger'
CELL_AREA_KM2_200M = 0.04
TARGET_PREFIX = "animal_count_"
METADATA_COLUMNS = {"nuts3_id", "x_3035", "y_3035"}
EPSILON = 1e-9
SLOVAKIA_COUNTRY_CODE = "SK"

CATEGORICAL_GROUP_PREFIXES: tuple[tuple[str, str], ...] = (
    ("clc_code_", "landcover_clc_code"),
    ("nearest_road_class_", "road_class"),
    ("forest_type_2015_mode_cell_", "forest_type_mode"),
    ("water_wetness_2018_mode_cell_", "water_wetness_mode"),
    ("clc_change_2012_mode_cell_", "clc_change_2012_mode"),
    ("clc_change_2018_mode_cell_", "clc_change_2018_mode"),
    ("clc_changed_mode_cell_", "clc_changed_mode"),
)


@dataclass(frozen=True)
class FeatureBlock:
    """A logical block of input features scored together."""

    name: str
    kind: str
    columns: tuple[str, ...]


@dataclass(frozen=True)
class SelectorConfig:
    """Runtime configuration for Slovakia-like fold selection."""

    training_table: Path = DEFAULT_TRAINING_TABLE
    slovakia_table: Path = DEFAULT_SLOVAKIA_TABLE
    nuts3_boundaries: Path = DEFAULT_NUTS3_BOUNDARIES
    output_dir: Path = DEFAULT_OUTPUT_DIR
    min_regions: int = 4
    max_regions: int = 8
    lambda_area: float = 0.20
    lambda_compact: float = 0.20
    min_valid_cells: int = 5_000
    min_positive_cells_per_channel: int = 25
    min_total_mass_per_channel: float = 1_000.0
    top_n: int = 200


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def target_columns_from_schema(columns: list[str]) -> list[str]:
    """Return per-channel target columns present in a schema."""

    return [column for column in columns if column.startswith(TARGET_PREFIX)]


def feature_columns_from_schema(training_columns: list[str], slovakia_columns: list[str]) -> list[str]:
    """Return common input-feature columns excluding metadata and targets."""

    excluded = METADATA_COLUMNS | set(target_columns_from_schema(training_columns))
    return [column for column in training_columns if column in slovakia_columns and column not in excluded]


def infer_feature_blocks(df: pd.DataFrame, columns: list[str]) -> list[FeatureBlock]:
    """Infer block structure from prepared feature names and dtypes."""

    remaining = set(columns)
    blocks: list[FeatureBlock] = []

    for prefix, name in CATEGORICAL_GROUP_PREFIXES:
        matched = tuple(sorted(column for column in columns if column.startswith(prefix)))
        if matched:
            blocks.append(FeatureBlock(name=name, kind="categorical", columns=matched))
            remaining -= set(matched)

    binary_columns = tuple(
        sorted(column for column in remaining if should_treat_as_binary(column, df[column]))
    )
    if binary_columns:
        for column in binary_columns:
            blocks.append(FeatureBlock(name=f"binary:{column}", kind="binary", columns=(column,)))
        remaining -= set(binary_columns)

    continuous_groups = {
        "terrain": [],
        "landcover": [],
        "soil": [],
        "roads_access": [],
        "hydrology": [],
        "population_settlement": [],
        "protected_area": [],
        "other_continuous": [],
    }

    for column in sorted(remaining):
        if is_terrain_column(column):
            continuous_groups["terrain"].append(column)
        elif is_landcover_continuous_column(column):
            continuous_groups["landcover"].append(column)
        elif column.startswith("soil_"):
            continuous_groups["soil"].append(column)
        elif is_roads_access_column(column):
            continuous_groups["roads_access"].append(column)
        elif is_hydrology_column(column):
            continuous_groups["hydrology"].append(column)
        elif is_population_settlement_column(column):
            continuous_groups["population_settlement"].append(column)
        elif "protected_area" in column:
            continuous_groups["protected_area"].append(column)
        else:
            continuous_groups["other_continuous"].append(column)

    for name, grouped_columns in continuous_groups.items():
        if grouped_columns:
            blocks.append(FeatureBlock(name=name, kind="continuous", columns=tuple(grouped_columns)))

    return blocks


def is_binary_series(series: pd.Series) -> bool:
    """Return True when a numeric column only contains 0/1 values."""

    non_null = pd.Series(series).dropna()
    if non_null.empty:
        return False
    uniques = set(pd.unique(non_null))
    return uniques.issubset({0, 1, 0.0, 1.0, False, True})


def should_treat_as_binary(column: str, series: pd.Series) -> bool:
    """Return True only for genuine indicator-style binary features."""

    if not is_binary_series(series):
        return False
    indicator_like = (
        column.startswith("inside_")
        or column.endswith("_indicator")
        or column.startswith("has_")
        or column.startswith("is_")
    )
    return bool(indicator_like)


def is_terrain_column(column: str) -> bool:
    return any(token in column for token in ("elev", "slope", "rugged", "relief", "tpi", "terrain"))


def is_landcover_continuous_column(column: str) -> bool:
    return (
        column.startswith("pct_")
        or "landcover_entropy" in column
        or column.startswith("grassland_")
        or column.startswith("tree_cover_")
        or column.startswith("small_woody_")
        or column.startswith("forest_type_")
        or column.startswith("water_wetness_")
    )


def is_roads_access_column(column: str) -> bool:
    return (
        "road" in column
        or column.startswith("dist_village")
    )


def is_hydrology_column(column: str) -> bool:
    return (
        "stream" in column
        or "lake" in column
        or "river" in column
        or "drainage" in column
    )


def is_population_settlement_column(column: str) -> bool:
    return (
        column.startswith("population")
        or column.startswith("pop_")
        or "builtup" in column
        or "impervious" in column
    )


def load_nuts3_boundaries(path: Path) -> gpd.GeoDataFrame:
    """Load cached NUTS3 boundaries from the local GISCO cache."""

    if not path.exists():
        raise FileNotFoundError(f"NUTS3 boundaries not found: {path}")
    gdf = gpd.read_file(path)
    required = {"NUTS_ID", "NAME_LATN", "geometry"}
    missing = required - set(gdf.columns)
    if missing:
        raise ValueError(f"NUTS3 boundaries are missing required columns: {sorted(missing)}")
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    return gdf


def parquet_columns(path: Path) -> list[str]:
    """Return Parquet columns without loading row data."""

    return list(pq.ParquetFile(path).schema_arrow.names)


def read_filtered_parquet(path: Path, *, columns: list[str], nuts3_ids: list[str]) -> pd.DataFrame:
    """Read only selected columns and NUTS3 IDs from a parquet file."""

    return pd.read_parquet(path, columns=columns, filters=[("nuts3_id", "in", nuts3_ids)])


def downcast_numeric_columns(df: pd.DataFrame, *, exclude: set[str] | None = None) -> pd.DataFrame:
    """Downcast numeric columns to reduce memory pressure."""

    exclude = exclude or set()
    result = df.copy()
    for column in result.columns:
        if column in exclude or column == "nuts3_id":
            continue
        if pd.api.types.is_float_dtype(result[column]):
            result[column] = pd.to_numeric(result[column], downcast="float")
        elif pd.api.types.is_integer_dtype(result[column]):
            result[column] = pd.to_numeric(result[column], downcast="integer")
    return result


def to_jsonable(value: Any) -> Any:
    """Convert common project objects into JSON-serializable values."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def build_adjacency(gdf: gpd.GeoDataFrame) -> dict[str, set[str]]:
    """Build a NUTS3 adjacency graph from polygon boundary contacts."""

    gdf = gdf.reset_index(drop=True)
    adjacency = {nuts_id: set() for nuts_id in gdf["NUTS_ID"]}
    spatial_index = gdf.sindex
    for left_index, left_row in gdf.iterrows():
        candidate_indexes = spatial_index.query(left_row.geometry, predicate="intersects")
        for right_index in candidate_indexes:
            if right_index <= left_index:
                continue
            right_row = gdf.iloc[int(right_index)]
            shared_boundary = left_row.geometry.boundary.intersection(right_row.geometry.boundary)
            if shared_boundary.is_empty or shared_boundary.length <= 0:
                continue
            left_id = str(left_row["NUTS_ID"])
            right_id = str(right_row["NUTS_ID"])
            adjacency[left_id].add(right_id)
            adjacency[right_id].add(left_id)
    return adjacency


def is_connected_subset(nodes: tuple[str, ...], adjacency: dict[str, set[str]]) -> bool:
    """Return True when a candidate node set forms a connected subgraph."""

    node_set = set(nodes)
    visited = {nodes[0]}
    frontier = [nodes[0]]
    while frontier:
        current = frontier.pop()
        for neighbor in adjacency.get(current, ()):
            if neighbor in node_set and neighbor not in visited:
                visited.add(neighbor)
                frontier.append(neighbor)
    return visited == node_set


def enumerate_connected_subsets(
    adjacency: dict[str, set[str]],
    *,
    min_size: int,
    max_size: int,
) -> list[tuple[str, ...]]:
    """Enumerate all connected node subsets in the requested size range."""

    results: set[tuple[str, ...]] = set()
    for component in connected_components(adjacency):
        component_nodes = sorted(component)
        for size in range(min_size, min(max_size, len(component_nodes)) + 1):
            for subset in combinations(component_nodes, size):
                if is_connected_subset(subset, adjacency):
                    results.add(tuple(sorted(subset)))
    return sorted(results)


def connected_components(adjacency: dict[str, set[str]]) -> list[set[str]]:
    """Return connected components of the adjacency graph."""

    remaining = set(adjacency)
    components: list[set[str]] = []
    while remaining:
        start = remaining.pop()
        component = {start}
        frontier = [start]
        while frontier:
            current = frontier.pop()
            for neighbor in adjacency.get(current, ()):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.add(neighbor)
                    frontier.append(neighbor)
        components.append(component)
    return components


def graph_diameter(nodes: tuple[str, ...], adjacency: dict[str, set[str]]) -> int:
    """Return the diameter of the induced subgraph."""

    node_set = set(nodes)
    diameter = 0
    for source in nodes:
        visited = {source}
        frontier = {source}
        depth = 0
        while frontier:
            if len(visited) == len(node_set):
                diameter = max(diameter, depth)
                break
            next_frontier: set[str] = set()
            for current in frontier:
                for neighbor in adjacency.get(current, ()):
                    if neighbor in node_set and neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.add(neighbor)
            frontier = next_frontier
            depth += 1
    return diameter


def binary_feature_scales(training: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    """Return robust binary-prevalence scales from training-country NUTS3 variation."""

    regional_prevalence = training.groupby("nuts3_id", observed=True)[list(columns)].mean(numeric_only=True)
    if regional_prevalence.empty:
        return pd.Series(1.0, index=list(columns), dtype=float)
    quantiles = regional_prevalence.quantile([0.25, 0.75])
    scale = quantiles.loc[0.75] - quantiles.loc[0.25]
    return scale.replace(0, np.nan).fillna(1.0)


def continuous_signature(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Summarize continuous features with compact distribution statistics."""

    subset = df.loc[:, list(columns)]
    quantiles = subset.quantile([0.10, 0.50, 0.90])
    signature = pd.DataFrame(
        {
            "mean": subset.mean(numeric_only=True),
            "std": subset.std(numeric_only=True, ddof=0),
            "q10": quantiles.loc[0.10],
            "q50": quantiles.loc[0.50],
            "q90": quantiles.loc[0.90],
        }
    )
    return signature.reindex(list(columns))


def continuous_group_scales(training: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Return robust scales for continuous summary stats across training-country NUTS3 regions."""

    regional_signatures = []
    for _, region_df in training.groupby("nuts3_id", observed=True):
        regional_signatures.append(continuous_signature(region_df, columns))
    if not regional_signatures:
        return pd.DataFrame(1.0, index=list(columns), columns=["mean", "std", "q10", "q50", "q90"])
    stacked = pd.concat(regional_signatures, keys=range(len(regional_signatures)), names=["region_ix", "feature"])
    quantiles = stacked.groupby(level="feature").quantile([0.25, 0.75]).unstack(level=-1)
    scale = pd.DataFrame(index=list(columns), columns=["mean", "std", "q10", "q50", "q90"], dtype=float)
    for stat in scale.columns:
        stat_q = quantiles[stat]
        scale[stat] = stat_q[0.75] - stat_q[0.25]
    return scale.replace(0, np.nan).fillna(1.0)


def binary_signature(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    """Summarize binary features by prevalence."""

    return df.loc[:, list(columns)].mean(numeric_only=True).reindex(list(columns))


def categorical_signature(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    """Summarize one-hot categorical groups by category proportion."""

    prevalence = df.loc[:, list(columns)].mean(numeric_only=True).reindex(list(columns)).astype(float)
    total = float(prevalence.sum())
    if total <= 0:
        return prevalence * 0.0
    return prevalence / total


def hellinger_distance(left: pd.Series, right: pd.Series) -> float:
    """Return the Hellinger distance between two probability vectors."""

    left_aligned, right_aligned = left.align(right, fill_value=0.0)
    diff = np.sqrt(left_aligned.to_numpy(dtype=float)) - np.sqrt(right_aligned.to_numpy(dtype=float))
    return float(np.linalg.norm(diff) / math.sqrt(2.0))


def continuous_block_distance(
    group_signature: pd.DataFrame,
    slovakia_signature: pd.DataFrame,
    scale: pd.DataFrame,
) -> float:
    """Return a scale-normalized RMS distance for one continuous block."""

    shared = group_signature.index.intersection(slovakia_signature.index).intersection(scale.index)
    if shared.empty:
        return math.nan
    distances: list[float] = []
    for column in ("mean", "std", "q10", "q50", "q90"):
        denom = scale.loc[shared, column].astype(float).to_numpy() + EPSILON
        delta = (
            group_signature.loc[shared, column].astype(float).to_numpy()
            - slovakia_signature.loc[shared, column].astype(float).to_numpy()
        ) / denom
        distances.append(delta)
    stacked = np.vstack(distances)
    per_feature = np.sqrt(np.mean(np.square(stacked), axis=0))
    return float(np.mean(per_feature))


def binary_block_distance(
    group_signature: pd.Series,
    slovakia_signature: pd.Series,
    scale: pd.Series,
) -> float:
    """Return mean normalized prevalence difference for binary features."""

    shared = group_signature.index.intersection(slovakia_signature.index).intersection(scale.index)
    if shared.empty:
        return math.nan
    delta = np.abs(
        group_signature.reindex(shared).astype(float).to_numpy()
        - slovakia_signature.reindex(shared).astype(float).to_numpy()
    )
    denom = scale.reindex(shared).astype(float).to_numpy() + EPSILON
    return float(np.mean(delta / denom))


def build_reference_signatures(
    training_hu: pd.DataFrame,
    slovakia: pd.DataFrame,
    blocks: list[FeatureBlock],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Slovakia reference signatures and feature scaling metadata."""

    references: dict[str, Any] = {}
    scales: dict[str, Any] = {}
    for block in blocks:
        if block.kind == "continuous":
            references[block.name] = continuous_signature(slovakia, block.columns)
            scales[block.name] = continuous_group_scales(training_hu, block.columns)
        elif block.kind == "binary":
            references[block.name] = binary_signature(slovakia, block.columns)
            scales[block.name] = binary_feature_scales(training_hu, block.columns)
        elif block.kind == "categorical":
            references[block.name] = categorical_signature(slovakia, block.columns)
            scales[block.name] = None
        else:
            raise ValueError(f"Unsupported feature block kind: {block.kind}")
    return references, scales


def score_group_against_slovakia(
    group_df: pd.DataFrame,
    *,
    blocks: list[FeatureBlock],
    references: dict[str, Any],
    scales: dict[str, Any],
) -> tuple[float, dict[str, float]]:
    """Return overall geographic distance and per-block components."""

    block_distances: dict[str, float] = {}
    for block in blocks:
        if block.kind == "continuous":
            block_signature = continuous_signature(group_df, block.columns)
            distance = continuous_block_distance(block_signature, references[block.name], scales[block.name])
        elif block.kind == "binary":
            block_signature = binary_signature(group_df, block.columns)
            distance = binary_block_distance(block_signature, references[block.name], scales[block.name])
        elif block.kind == "categorical":
            block_signature = categorical_signature(group_df, block.columns)
            distance = hellinger_distance(block_signature, references[block.name])
        else:
            raise ValueError(f"Unsupported feature block kind: {block.kind}")
        block_distances[block.name] = float(distance)

    valid_distances = [value for value in block_distances.values() if not math.isnan(value)]
    if not valid_distances:
        return math.nan, block_distances
    return float(np.mean(valid_distances)), block_distances


def summarize_targets(df: pd.DataFrame, columns: list[str]) -> tuple[dict[str, float], dict[str, int]]:
    """Return per-channel target totals and positive-cell counts."""

    if not columns:
        return {}, {}
    total_mass = {column: float(df[column].sum()) for column in columns}
    positive_cells = {column: int((df[column] > 0).sum()) for column in columns}
    return total_mass, positive_cells


def count_channels_meeting_thresholds(
    row: pd.Series,
    channels: list[str],
    *,
    min_positive_cells: int,
    min_total_mass: float,
) -> int:
    """Count target channels meeting both minimum positive-cell and total-mass thresholds."""

    return sum(
        int(
            row[f"positive_cells__{column}"] >= min_positive_cells
            and row[f"total_mass__{column}"] >= min_total_mass
        )
        for column in channels
    )


def add_top_block_contributors(row: dict[str, Any], block_distances: dict[str, float]) -> None:
    """Attach the largest block-distance contributors to one candidate row."""

    ranked_blocks = sorted(
        ((name, value) for name, value in block_distances.items() if not math.isnan(value)),
        key=lambda item: item[1],
        reverse=True,
    )
    for index in range(3):
        key = index + 1
        if index < len(ranked_blocks):
            row[f"largest_block_distance_{key}"] = ranked_blocks[index][1]
            row[f"largest_block_name_{key}"] = ranked_blocks[index][0]
        else:
            row[f"largest_block_distance_{key}"] = math.nan
            row[f"largest_block_name_{key}"] = None


def geometry_compactness_metrics(group_gdf: gpd.GeoDataFrame) -> tuple[float, float]:
    """Return geometry-based compactness diagnostics for a candidate region group."""

    geometry = unary_union(group_gdf.geometry.tolist())
    if geometry.is_empty or geometry.area <= 0:
        return math.nan, math.nan
    perimeter_shape_index = float(geometry.length / max(2.0 * math.sqrt(math.pi * geometry.area), EPSILON))
    convex_hull_ratio = float(geometry.convex_hull.area / max(geometry.area, EPSILON))
    return perimeter_shape_index, convex_hull_ratio


def pick_named_candidates(
    ranked: pd.DataFrame,
    target_columns_present: list[str],
    *,
    min_positive_cells: int,
    min_total_mass: float,
) -> pd.DataFrame:
    """Select a small set of named candidate folds for inspection."""

    if ranked.empty:
        return ranked

    records: list[dict[str, Any]] = []
    best_similarity = ranked.nsmallest(1, "geo_distance")
    records.append({"label": "best_similarity", "rank": int(best_similarity.iloc[0]["rank"])})

    best_score = ranked.nsmallest(1, "score")
    records.append({"label": "best_similarity_with_area_match", "rank": int(best_score.iloc[0]["rank"])})

    top_twenty = ranked.nsmallest(min(20, len(ranked)), "geo_distance")
    best_compact = top_twenty.nsmallest(1, "compactness")
    records.append({"label": "best_compact_among_top_20", "rank": int(best_compact.iloc[0]["rank"])})

    pig_columns = [column for column in target_columns_present if "pig" in column]
    if pig_columns:
        pig_ok = ranked[
            ranked.apply(
                lambda row: all(
                    row[f"positive_cells__{column}"] >= min_positive_cells and row[f"total_mass__{column}"] >= min_total_mass
                    for column in pig_columns
                ),
                axis=1,
            )
        ]
        if not pig_ok.empty:
            best_pig = pig_ok.nsmallest(1, "geo_distance")
            records.append({"label": "best_with_enough_pig_mass", "rank": int(best_pig.iloc[0]["rank"])})

    if target_columns_present:
        all_channels_ok = ranked[
            ranked.apply(
                lambda row: all(
                    row[f"positive_cells__{column}"] >= min_positive_cells and row[f"total_mass__{column}"] >= min_total_mass
                    for column in target_columns_present
                ),
                axis=1,
            )
        ]
        if not all_channels_ok.empty:
            best_all = all_channels_ok.nsmallest(1, "geo_distance")
            records.append({"label": "best_with_enough_all_channels", "rank": int(best_all.iloc[0]["rank"])})

        enough_total_mass = ranked[ranked["total_mass_all_channels"] >= min_total_mass * max(len(target_columns_present), 1)]
        if not enough_total_mass.empty:
            best_total_mass = enough_total_mass.nsmallest(1, "geo_distance")
            records.append({"label": "best_with_enough_total_mass", "rank": int(best_total_mass.iloc[0]["rank"])})

        enough_five_channels = ranked[ranked["channels_meeting_threshold"] >= min(5, len(target_columns_present))]
        if not enough_five_channels.empty:
            best_five = enough_five_channels.nsmallest(1, "geo_distance")
            records.append({"label": "best_with_enough_5_of_7_channels", "rank": int(best_five.iloc[0]["rank"])})

    large_pig_columns = [column for column in target_columns_present if "large_scale_commercial" in column and "pig" in column]
    if large_pig_columns:
        enough_large_pig = ranked[
            ranked.apply(
                lambda row: any(
                    row[f"positive_cells__{column}"] >= min_positive_cells and row[f"total_mass__{column}"] >= min_total_mass
                    for column in large_pig_columns
                ),
                axis=1,
            )
        ]
        if not enough_large_pig.empty:
            best_large_pig = enough_large_pig.nsmallest(1, "geo_distance")
            records.append({"label": "best_with_enough_any_large_pig", "rank": int(best_large_pig.iloc[0]["rank"])})

    picks = pd.DataFrame.from_records(records).drop_duplicates(subset=["label", "rank"])
    return picks.merge(ranked, on="rank", how="left")


def make_pareto_plot(ranked: pd.DataFrame, output_path: Path) -> None:
    """Write a Pareto-style candidate plot."""

    if ranked.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 7))
    sizes = np.sqrt(ranked["valid_cells"].clip(lower=1)) * 1.5
    scatter = ax.scatter(
        ranked["geo_distance"],
        ranked["area_mismatch"],
        s=sizes,
        c=ranked["compactness"],
        cmap="viridis",
        alpha=0.8,
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_xlabel("Slovakia feature distance")
    ax.set_ylabel("Area mismatch |log(area_SK / area_group)|")
    ax.set_title("Connected training-country NUTS3 groups ranked against Slovakia")
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Compactness (normalized graph diameter)")
    for _, row in ranked.head(min(10, len(ranked))).iterrows():
        ax.annotate(
            row["nuts3_ids"],
            (row["geo_distance"], row["area_mismatch"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def best_group_score_per_nuts3(ranked: pd.DataFrame) -> pd.DataFrame:
    """Return a per-NUTS3 score table derived from candidate-group rankings.

    Each NUTS3 region is assigned the *best (lowest)* candidate-group score among
    all groups that include that region.

    This makes it possible to visualize which individual regions consistently
    participate in high-scoring folds.
    """

    if ranked.empty:
        return pd.DataFrame(columns=["nuts3_id", "best_score", "best_group_rank"], dtype=float)

    required = {"nuts3_ids", "score", "rank"}
    missing = required - set(ranked.columns)
    if missing:
        raise ValueError(f"ranked table is missing required columns for map plot: {sorted(missing)}")

    exploded = ranked.loc[:, ["nuts3_ids", "score", "rank"]].copy()
    exploded["nuts3_id"] = exploded["nuts3_ids"].astype(str).str.split(",")
    exploded = exploded.explode("nuts3_id", ignore_index=True)
    exploded["nuts3_id"] = exploded["nuts3_id"].astype(str)

    # Sort so drop_duplicates keeps the best row per region.
    exploded = exploded.sort_values(["score", "rank"], ascending=[True, True])
    best = exploded.drop_duplicates(subset=["nuts3_id"], keep="first")
    return best.rename(columns={"score": "best_score", "rank": "best_group_rank"}).loc[
        :, ["nuts3_id", "best_score", "best_group_rank"]
    ]


def nuts3_ids_from_row_value(value: Any) -> set[str]:
    """Parse a comma-separated nuts3_ids value into a clean set."""

    if value is None or (isinstance(value, float) and math.isnan(value)):
        return set()
    text = str(value).strip()
    if not text:
        return set()
    return {item.strip() for item in text.split(",") if item.strip()}


def make_nuts3_score_map_plot(
    *,
    candidate_boundaries: gpd.GeoDataFrame,
    slovakia_boundaries: gpd.GeoDataFrame,
    nuts3_scores: pd.DataFrame,
    highlight_nuts3_ids: set[str],
    output_path: Path,
    title: str,
    clip_quantiles: tuple[float, float] = (0.02, 0.98),
) -> None:
    """Write a choropleth map of NUTS3 regions colored by best candidate score."""

    if candidate_boundaries.empty:
        return

    gdf = candidate_boundaries.copy()
    gdf["nuts3_id"] = gdf["NUTS_ID"].astype(str)
    gdf = gdf.merge(nuts3_scores, on="nuts3_id", how="left")

    values = gdf["best_score"].astype(float)
    vmin = float(values.quantile(clip_quantiles[0])) if values.notna().any() else None
    vmax = float(values.quantile(clip_quantiles[1])) if values.notna().any() else None

    fig, ax = plt.subplots(figsize=(12, 9))

    gdf.plot(
        column="best_score",
        ax=ax,
        cmap="viridis_r",
        vmin=vmin,
        vmax=vmax,
        legend=True,
        missing_kwds={"color": "lightgrey", "edgecolor": "white", "label": "No candidate group"},
        linewidth=0.25,
        edgecolor="white",
    )

    if not slovakia_boundaries.empty:
        slovakia_boundaries.boundary.plot(ax=ax, color="black", linewidth=1.0)

    if highlight_nuts3_ids:
        highlight = gdf[gdf["nuts3_id"].isin(highlight_nuts3_ids)]
        if not highlight.empty:
            highlight.boundary.plot(ax=ax, color="red", linewidth=2.2)

    ax.set_axis_off()
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_selector(config: SelectorConfig) -> dict[str, Path]:
    """Execute the Slovakia-like fold search."""

    config.output_dir.mkdir(parents=True, exist_ok=True)
    nuts3_boundaries = load_nuts3_boundaries(config.nuts3_boundaries)
    training_nuts3 = pd.read_parquet(config.training_table, columns=["nuts3_id"])
    training_nuts3 = training_nuts3["nuts3_id"].dropna().astype(str)
    training_country_codes = sorted(code for code in training_nuts3.str[:2].unique().tolist() if code != SLOVAKIA_COUNTRY_CODE)
    candidate_ids = sorted(training_nuts3[~training_nuts3.str.startswith(SLOVAKIA_COUNTRY_CODE)].unique().tolist())
    candidate_boundaries = nuts3_boundaries[nuts3_boundaries["NUTS_ID"].isin(candidate_ids)].copy()
    slovakia_boundaries = nuts3_boundaries[nuts3_boundaries["NUTS_ID"].str.startswith(SLOVAKIA_COUNTRY_CODE)].copy()
    sk_ids = sorted(slovakia_boundaries["NUTS_ID"].unique().tolist())
    if not sk_ids:
        raise RuntimeError("No Slovakia NUTS3 IDs found in boundaries.")
    if not candidate_ids:
        raise RuntimeError("No non-Slovakia NUTS3 IDs found in the training table.")

    training_columns = parquet_columns(config.training_table)
    slovakia_columns = parquet_columns(config.slovakia_table)
    diagnostic_target_columns = target_columns_from_schema(training_columns)
    features = feature_columns_from_schema(training_columns, slovakia_columns)
    if not features:
        raise RuntimeError("No common feature columns found between training countries and Slovakia tables.")
    selected_training_columns = ["nuts3_id", *diagnostic_target_columns, *features]
    selected_slovakia_columns = ["nuts3_id", *features]

    LOGGER.info("Loading candidate-country rows from training table: %s", config.training_table)
    training = read_filtered_parquet(
        config.training_table,
        columns=selected_training_columns,
        nuts3_ids=candidate_ids,
    )
    LOGGER.info("Loading Slovakia rows from comparison table: %s", config.slovakia_table)
    slovakia = read_filtered_parquet(
        config.slovakia_table,
        columns=selected_slovakia_columns,
        nuts3_ids=sk_ids,
    )

    training = downcast_numeric_columns(training)
    slovakia = downcast_numeric_columns(slovakia)
    if training.empty:
        raise RuntimeError("No candidate-country rows loaded from training table.")
    if slovakia.empty:
        raise RuntimeError("No Slovakia rows loaded from comparison table.")

    blocks = infer_feature_blocks(training, features)
    LOGGER.info("Using %s feature columns in %s blocks", len(features), len(blocks))

    training_feature_df = training.loc[:, ["nuts3_id", *features]].copy()
    sk_feature_df = slovakia.loc[:, ["nuts3_id", *features]].copy()
    if diagnostic_target_columns:
        target_df = training.loc[:, ["nuts3_id", *diagnostic_target_columns]].copy()
    else:
        target_df = pd.DataFrame({"nuts3_id": training["nuts3_id"]})

    references, scales = build_reference_signatures(training_feature_df, sk_feature_df, blocks)

    adjacency = build_adjacency(candidate_boundaries)
    candidates = enumerate_connected_subsets(adjacency, min_size=config.min_regions, max_size=config.max_regions)
    LOGGER.info(
        "Enumerated %s connected candidate NUTS3 groups across %s",
        len(candidates),
        ",".join(training_country_codes),
    )

    nuts3_names = candidate_boundaries.set_index("NUTS_ID")["NAME_LATN"].to_dict()
    geometry_by_nuts3 = candidate_boundaries.set_index("NUTS_ID")
    slovakia_area_km2 = len(sk_feature_df) * CELL_AREA_KM2_200M
    feature_by_nuts3 = {
        nuts_id: frame.drop(columns=["nuts3_id"]).reset_index(drop=True)
        for nuts_id, frame in training_feature_df.groupby("nuts3_id", observed=True)
    }
    target_by_nuts3 = {
        nuts_id: frame.drop(columns=["nuts3_id"]).reset_index(drop=True)
        for nuts_id, frame in target_df.groupby("nuts3_id", observed=True)
    }

    rows: list[dict[str, Any]] = []
    for nuts_group in candidates:
        group_features = pd.concat([feature_by_nuts3[nuts_id] for nuts_id in nuts_group], ignore_index=True)
        valid_cells = int(len(group_features))
        if valid_cells < config.min_valid_cells:
            continue
        geo_distance, block_distances = score_group_against_slovakia(
            group_features,
            blocks=blocks,
            references=references,
            scales=scales,
        )
        area_km2 = valid_cells * CELL_AREA_KM2_200M
        area_ratio = area_km2 / max(slovakia_area_km2, EPSILON)
        area_mismatch = abs(math.log(max(area_ratio, EPSILON)))
        diameter = graph_diameter(nuts_group, adjacency)
        compactness = diameter / max(len(nuts_group) - 1, 1)
        group_boundary_gdf = geometry_by_nuts3.loc[list(nuts_group)].reset_index()
        perimeter_shape_index, convex_hull_ratio = geometry_compactness_metrics(group_boundary_gdf)
        score = geo_distance + config.lambda_area * area_mismatch + config.lambda_compact * compactness

        target_slice = (
            pd.concat([target_by_nuts3[nuts_id] for nuts_id in nuts_group], ignore_index=True)
            if diagnostic_target_columns
            else pd.DataFrame()
        )
        total_mass, positive_cells = summarize_targets(target_slice, diagnostic_target_columns)

        row: dict[str, Any] = {
            "nuts3_ids": ",".join(nuts_group),
            "nuts3_names": " | ".join(nuts3_names.get(nuts_id, nuts_id) for nuts_id in nuts_group),
            "country_codes": ",".join(sorted({nuts_id[:2] for nuts_id in nuts_group})),
            "num_regions": len(nuts_group),
            "area_km2": area_km2,
            "valid_cells": valid_cells,
            "geo_distance": geo_distance,
            "area_ratio_vs_slovakia": area_ratio,
            "area_mismatch": area_mismatch,
            "graph_diameter": diameter,
            "compactness": compactness,
            "geometry_compactness": perimeter_shape_index,
            "convex_hull_ratio": convex_hull_ratio,
            "score": score,
            "total_mass_by_channel": json.dumps(total_mass, sort_keys=True),
            "positive_cells_by_channel": json.dumps(positive_cells, sort_keys=True),
        }
        add_top_block_contributors(row, block_distances)
        for block_name, value in block_distances.items():
            row[f"block_distance__{block_name}"] = value
        row["total_mass_all_channels"] = float(sum(total_mass.values()))
        for column in diagnostic_target_columns:
            row[f"total_mass__{column}"] = total_mass.get(column, 0.0)
            row[f"positive_cells__{column}"] = positive_cells.get(column, 0)
        row["channels_meeting_threshold"] = count_channels_meeting_thresholds(
            pd.Series(row),
            diagnostic_target_columns,
            min_positive_cells=config.min_positive_cells_per_channel,
            min_total_mass=config.min_total_mass_per_channel,
        )
        rows.append(row)

    ranked = pd.DataFrame.from_records(rows)
    if ranked.empty:
        raise RuntimeError("No candidate groups satisfied the selection constraints.")

    ranked_by_score = ranked.sort_values(
        ["score", "geo_distance", "compactness", "area_mismatch"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)
    ranked_by_score.insert(0, "rank", np.arange(1, len(ranked_by_score) + 1))
    ranked_by_geo = ranked.sort_values(
        ["geo_distance", "score", "compactness", "area_mismatch"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)
    ranked_by_geo.insert(0, "rank_geo", np.arange(1, len(ranked_by_geo) + 1))
    ranked_full = ranked_by_score.merge(
        ranked_by_geo.loc[:, ["rank_geo", "nuts3_ids"]],
        on="nuts3_ids",
        how="left",
    )
    ranked_score_top = ranked_by_score.head(config.top_n).copy()
    ranked_geo_top = ranked_by_geo.head(config.top_n).copy()

    picks = pick_named_candidates(
        ranked_full,
        diagnostic_target_columns,
        min_positive_cells=config.min_positive_cells_per_channel,
        min_total_mass=config.min_total_mass_per_channel,
    )

    ranked_score_path = config.output_dir / "slovakia_like_candidates_by_score.csv"
    ranked_geo_path = config.output_dir / "slovakia_like_candidates_by_geo_distance.csv"
    full_ranked_path = config.output_dir / "slovakia_like_training_nuts3_candidates_full.csv"
    picks_path = config.output_dir / "slovakia_like_training_nuts3_named_candidates.csv"
    plot_path = config.output_dir / "slovakia_like_training_nuts3_pareto.png"
    map_plot_path = config.output_dir / "slovakia_like_training_nuts3_score_map.png"
    map_plot_best_geo_path = config.output_dir / "slovakia_like_training_nuts3_score_map_best_by_geo_distance.png"
    map_plot_all_channels_path = (
        config.output_dir / "slovakia_like_training_nuts3_score_map_best_with_enough_all_channels.png"
    )
    metadata_path = config.output_dir / "slovakia_like_training_nuts3_metadata.json"

    ranked_score_top.to_csv(ranked_score_path, index=False)
    ranked_geo_top.to_csv(ranked_geo_path, index=False)
    ranked_full.to_csv(full_ranked_path, index=False)
    picks.to_csv(picks_path, index=False)
    make_pareto_plot(ranked_score_top, plot_path)

    nuts3_scores = best_group_score_per_nuts3(ranked_full)

    best_by_score_row = ranked_by_score.iloc[0]
    highlight_nuts3_ids = nuts3_ids_from_row_value(best_by_score_row["nuts3_ids"])
    make_nuts3_score_map_plot(
        candidate_boundaries=candidate_boundaries,
        slovakia_boundaries=slovakia_boundaries,
        nuts3_scores=nuts3_scores,
        highlight_nuts3_ids=highlight_nuts3_ids,
        output_path=map_plot_path,
        title="Training-country NUTS3 regions colored by best candidate-group score (outline = best-by-score fold)",
    )

    best_by_geo_row = ranked_by_geo.iloc[0]
    highlight_geo_ids = nuts3_ids_from_row_value(best_by_geo_row["nuts3_ids"])
    make_nuts3_score_map_plot(
        candidate_boundaries=candidate_boundaries,
        slovakia_boundaries=slovakia_boundaries,
        nuts3_scores=nuts3_scores,
        highlight_nuts3_ids=highlight_geo_ids,
        output_path=map_plot_best_geo_path,
        title="Training-country NUTS3 regions colored by best candidate-group score (outline = best-by-geo-distance fold)",
    )

    highlight_all_channels_ids: set[str] = set()
    all_channels_title_suffix = ""
    if not picks.empty and "label" in picks.columns and "nuts3_ids" in picks.columns:
        match = picks[picks["label"] == "best_with_enough_all_channels"]
        if not match.empty:
            highlight_all_channels_ids = nuts3_ids_from_row_value(match.iloc[0]["nuts3_ids"])
        else:
            LOGGER.info(
                "No named candidate found for label best_with_enough_all_channels; writing map without highlighted outline"
            )
    if not highlight_all_channels_ids:
        all_channels_title_suffix = " (no fold met all-channel thresholds)"
    make_nuts3_score_map_plot(
        candidate_boundaries=candidate_boundaries,
        slovakia_boundaries=slovakia_boundaries,
        nuts3_scores=nuts3_scores,
        highlight_nuts3_ids=highlight_all_channels_ids,
        output_path=map_plot_all_channels_path,
        title=(
            "Training-country NUTS3 regions colored by best candidate-group score "
            "(outline = best fold with enough all channels)"
            f"{all_channels_title_suffix}"
        ),
    )

    block_summary = {
        "categorical_blocks": {
            block.name: list(block.columns)
            for block in blocks
            if block.kind == "categorical"
        },
        "continuous_blocks": {
            block.name: list(block.columns)
            for block in blocks
            if block.kind == "continuous"
        },
        "binary_singleton_columns": [
            block.columns[0]
            for block in blocks
            if block.kind == "binary"
        ],
    }

    LOGGER.info(
        "Top score-ranked candidate block contributors: %s",
        ranked_score_top.loc[
            : min(2, len(ranked_score_top) - 1),
            [
                "rank",
                "nuts3_ids",
                "score",
                "geo_distance",
                "largest_block_name_1",
                "largest_block_distance_1",
                "largest_block_name_2",
                "largest_block_distance_2",
                "largest_block_name_3",
                "largest_block_distance_3",
            ],
        ].to_dict(orient="records"),
    )

    metadata = {
        "config": to_jsonable(asdict(config)),
        "training_country_codes": training_country_codes,
        "training_rows_candidates": int(len(training)),
        "slovakia_rows": int(len(slovakia)),
        "feature_columns": features,
        "blocks": [asdict(block) for block in blocks],
        "block_summary": block_summary,
        "candidate_count": int(len(ranked_full)),
        "top_ranked_by_score_output": str(ranked_score_path),
        "top_ranked_by_geo_distance_output": str(ranked_geo_path),
        "full_ranked_output": str(full_ranked_path),
        "named_candidates_output": str(picks_path),
        "pareto_plot": str(plot_path),
        "nuts3_score_map_plot": str(map_plot_path),
        "nuts3_score_map_best_by_geo_distance_plot": str(map_plot_best_geo_path),
        "nuts3_score_map_best_with_enough_all_channels_plot": str(map_plot_all_channels_path),
    }
    metadata_path.write_text(json.dumps(to_jsonable(metadata), indent=2, sort_keys=True))
    return {
        "ranked_by_score": ranked_score_path,
        "ranked_by_geo_distance": ranked_geo_path,
        "ranked_full": full_ranked_path,
        "named_candidates": picks_path,
        "pareto_plot": plot_path,
        "nuts3_score_map_plot": map_plot_path,
        "nuts3_score_map_best_by_geo_distance_plot": map_plot_best_geo_path,
        "nuts3_score_map_best_with_enough_all_channels_plot": map_plot_all_channels_path,
        "metadata": metadata_path,
    }


def parse_args() -> SelectorConfig:
    """Parse CLI arguments into a validated config."""

    defaults = SelectorConfig()
    parser = argparse.ArgumentParser(
        description="Select connected training-country NUTS3 groups whose feature distribution is closest to Slovakia.",
    )
    parser.add_argument("--training-table", type=Path, default=defaults.training_table)
    parser.add_argument("--slovakia-table", type=Path, default=defaults.slovakia_table)
    parser.add_argument("--nuts3-boundaries", type=Path, default=defaults.nuts3_boundaries)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--min-regions", type=int, default=defaults.min_regions)
    parser.add_argument("--max-regions", type=int, default=defaults.max_regions)
    parser.add_argument("--lambda-area", type=float, default=defaults.lambda_area)
    parser.add_argument("--lambda-compact", type=float, default=defaults.lambda_compact)
    parser.add_argument("--min-valid-cells", type=int, default=defaults.min_valid_cells)
    parser.add_argument("--min-positive-cells-per-channel", type=int, default=defaults.min_positive_cells_per_channel)
    parser.add_argument("--min-total-mass-per-channel", type=float, default=defaults.min_total_mass_per_channel)
    parser.add_argument("--top-n", type=int, default=defaults.top_n)
    args = parser.parse_args()
    if args.min_regions <= 0 or args.max_regions <= 0:
        raise ValueError("min-regions and max-regions must be positive")
    if args.min_regions > args.max_regions:
        raise ValueError("min-regions cannot exceed max-regions")
    return SelectorConfig(
        training_table=args.training_table,
        slovakia_table=args.slovakia_table,
        nuts3_boundaries=args.nuts3_boundaries,
        output_dir=args.output_dir,
        min_regions=args.min_regions,
        max_regions=args.max_regions,
        lambda_area=args.lambda_area,
        lambda_compact=args.lambda_compact,
        min_valid_cells=args.min_valid_cells,
        min_positive_cells_per_channel=args.min_positive_cells_per_channel,
        min_total_mass_per_channel=args.min_total_mass_per_channel,
        top_n=args.top_n,
    )


def main() -> None:
    configure_logging()
    outputs = run_selector(parse_args())
    LOGGER.info("Wrote Slovakia-like fold outputs to %s", outputs["metadata"].parent)


if __name__ == "__main__":
    main()
