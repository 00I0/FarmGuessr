"""End-to-end FarmGuessr grid-level feature pipeline.

This entrypoint builds raw training and Slovakia grid features for a selected
grid size, then prepares aligned ML tables from those raw outputs. It disables
all radius-based feature extraction so the final tables contain cell-level
features only.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
from rasterio.enums import Resampling
from shapely.errors import GEOSException

from farmguessr_features.pipeline import (
    CLC_GROUPS,
    COUNTRY_CODES,
    NEGATIVE_HERD_LABEL,
    OSM_LOCAL_ROAD_VALUES,
    OSM_MAJOR_ROAD_VALUES,
    TRAINING_COUNTRY_FILES,
    PipelineConfig,
    build_slovakia_grid,
    configure_logging,
    derive_terrain_rasters,
    download_admin_boundaries,
    download_dem,
    download_landcover,
    download_osm_extracts,
    download_population,
    download_protected_areas,
    download_soils,
    ensure_dirs,
    extract_point_features,
    landcover_categorical_counts,
    load_local_herd_records,
    load_clc_value_map,
    map_clc_raster_value,
    normalize_feature_dtypes,
    normalize_tag_value,
    prepare_osm_layers,
    prepare_training_grid,
    raster_zonal_stats,
    read_population_layer,
    reproject_raster,
    safe_intersection_measure,
    same_crs,
    write_metadata,
)
from farmguessr_features.prepare_grid_level_ml_tables import (
    GridLevelPrepConfig,
    prepare_grid_level_tables,
)


LOGGER = logging.getLogger("farmguessr_features.grid_level_pipeline")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "grid_level"
DEFAULT_PREPARED_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ml_prepared"
DEFAULT_CLMS_HRL_DIR = PROJECT_ROOT / "cache" / "processed" / "hrl_clms"

CLMS_CONTINUOUS_RASTERS = {
    "impervious_density_2018": "IMD_2018_100m_eu_03035_V2_0.tif",
    "impervious_built_up_2018": "SBU_2018_100m_eu_03035_v011.tif",
    "grassland_2015": "GRA_2015_100m_eu_03035_V1_2.tif",
    "tree_cover_density_2015": "TCD_2015_100m_eu_03035_d04_full.tif",
    "small_woody_features_2021": "SWF_S2021_100m_eu_03035_V01_R02.tif",
}
CLMS_CATEGORICAL_RASTERS = {
    "forest_type_2015": "FTY_2015_100m_eu_03035_d02_full.tif",
    "water_wetness_2018": "WAW_2018_100m_eu_03035_V1_0.tif",
    "clc_change_2012": "U2018_CHA1218_12_V2020_20u1.tif",
    "clc_change_2018": "U2018_CHA1218_18_V2020_20u1.tif",
}
CLMS_CONTINUOUS_NODATA_VALUES = {255, -128}
CLMS_CATEGORICAL_NODATA_VALUES = {0, 255, -128}


def grid_level_file_stem(prefix: str, grid_resolution_m: int) -> str:
    """Return a stable filename stem for a grid-level output."""

    return f"{prefix}_grid_level_{grid_resolution_m}m"


def output_file_stem(prefix: str, grid_resolution_m: int, *, first_chunk_only: bool) -> str:
    """Return an output stem, marking bounded test runs explicitly."""

    stem = grid_level_file_stem(prefix, grid_resolution_m)
    if first_chunk_only:
        stem += "_first_chunk"
    return stem


def build_pipeline_config(args: argparse.Namespace) -> PipelineConfig:
    """Create the extraction config for grid-level raw features."""

    grid_resolution_m = int(args.grid_resolution_m)
    config = PipelineConfig(
        output_dir=args.raw_output_dir.expanduser(),
        grid_resolution_m=grid_resolution_m,
        radii_m=(),
        terrain_resolution_m=args.terrain_resolution_m,
        chunk_size=args.chunk_size,
        number_of_threads=max(1, args.number_of_threads),
        require_landcover=True,
        include_osm=True,
        include_protected_areas=True,
        include_soils=True,
        output_training_table=f"{output_file_stem('training_features', grid_resolution_m, first_chunk_only=args.first_chunk_only)}.parquet",
        output_slovakia_table=f"{output_file_stem('slovakia_features', grid_resolution_m, first_chunk_only=args.first_chunk_only)}.parquet",
        output_metadata=f"{output_file_stem('feature_pipeline_metadata', grid_resolution_m, first_chunk_only=args.first_chunk_only)}.json",
    )
    if args.local_clc2018_path is not None:
        config.local_clc2018_path = args.local_clc2018_path.expanduser()
    return config


def find_unique_raster(root: Path, file_name: str) -> Path | None:
    """Find one raster by file name below a root directory."""

    matches = sorted(path for path in root.rglob(file_name) if path.is_file())
    if not matches:
        return None
    if len(matches) > 1:
        LOGGER.warning("Multiple CLMS rasters named %s found; using %s", file_name, matches[0])
    return matches[0]


def resolve_clms_hrl_rasters(root: Path = DEFAULT_CLMS_HRL_DIR) -> dict[str, Path]:
    """Resolve downloaded CLMS HRL / CLC Change rasters from the local cache."""

    rasters: dict[str, Path] = {}
    if not root.exists():
        LOGGER.warning("CLMS HRL cache is missing: %s", root)
        return rasters

    for feature_name, file_name in {**CLMS_CONTINUOUS_RASTERS, **CLMS_CATEGORICAL_RASTERS}.items():
        path = find_unique_raster(root, file_name)
        if path is None:
            LOGGER.warning("CLMS raster %s was not found under %s", file_name, root)
            continue
        rasters[feature_name] = path
    LOGGER.info("Resolved %s CLMS HRL rasters from %s", len(rasters), root)
    return rasters


def serializable_config(config: PipelineConfig) -> dict[str, Any]:
    """Return a JSON-safe PipelineConfig representation."""

    payload = asdict(config)
    for key, value in payload.items():
        if isinstance(value, Path):
            payload[key] = str(value)
    if payload.get("clms_bearer_token"):
        payload["clms_bearer_token"] = "<redacted>"
    return payload


def cell_area_km2(config: PipelineConfig) -> float:
    """Return one grid cell's area in square kilometres."""

    return config.grid_resolution_m * config.grid_resolution_m / 1_000_000


def add_cell_landcover_features(
    features: gpd.GeoDataFrame,
    cell_geometries: gpd.GeoSeries,
    config: PipelineConfig,
    landcover_path: Path | None,
) -> gpd.GeoDataFrame:
    """Add land-cover proportions and entropy computed over each grid cell."""

    if landcover_path is None:
        return features

    lc_3035 = config.processed_cache_dir / "clc2018_3035.tif"
    with rasterio.open(landcover_path) as src:
        if same_crs(src.crs, config.working_crs):
            lc_3035 = landcover_path
        else:
            lc_3035 = reproject_raster(landcover_path, lc_3035, config.working_crs, resampling=Resampling.nearest)
    with rasterio.open(lc_3035) as src:
        lc_nodata = src.nodata

    value_to_code = load_clc_value_map(landcover_path)
    categorical_stats = landcover_categorical_counts(cell_geometries, lc_3035, lc_nodata)
    rows = []
    for stats in categorical_stats:
        mapped_counts: dict[int, int] = {}
        for raw_value, count in stats.items():
            code = map_clc_raster_value(raw_value, value_to_code)
            if pd.isna(code):
                continue
            mapped_counts[int(code)] = mapped_counts.get(int(code), 0) + count
        total = sum(mapped_counts.values())
        row: dict[str, float] = {}
        probs = []
        for group_name, class_codes in CLC_GROUPS.items():
            group_count = sum(count for code, count in mapped_counts.items() if code in class_codes)
            pct = group_count / total if total else np.nan
            row[f"pct_{group_name}_cell"] = pct
            if total and group_count:
                probs.append(pct)
        row["landcover_entropy_cell"] = float(-sum(p * math.log(p) for p in probs)) if probs else np.nan
        rows.append(row)

    result = pd.concat([features, pd.DataFrame(rows, index=features.index)], axis=1)
    return gpd.GeoDataFrame(result, geometry="geometry", crs=features.crs)


def add_cell_population_features(
    features: gpd.GeoDataFrame,
    cell_geometries: gpd.GeoSeries,
    config: PipelineConfig,
    population_source: tuple[str, Path | gpd.GeoDataFrame, str | None],
) -> gpd.GeoDataFrame:
    """Add population totals and density computed over each grid cell."""

    result = features.copy()
    source_type, source, pop_col = population_source
    area_km2 = cell_area_km2(config)
    if source_type == "raster":
        zs = raster_zonal_stats(
            cell_geometries,
            Path(source),
            stats=("sum",),
            all_touched=True,
            desc="Population raster sums by cell",
        )
        sums = pd.DataFrame(zs, index=result.index)["sum"].fillna(0)
        result["pop_sum_cell"] = sums
        result["pop_density_cell"] = sums / area_km2
        return gpd.GeoDataFrame(result, geometry="geometry", crs=features.crs)

    pop_gdf = source
    assert isinstance(pop_gdf, gpd.GeoDataFrame)
    assert pop_col is not None
    sindex = pop_gdf.sindex
    sums = []
    for geom in cell_geometries:
        idx = list(sindex.query(geom, predicate="intersects"))
        if not idx:
            sums.append(0.0)
            continue
        candidates = pop_gdf.iloc[idx]
        sums.append(float(candidates.loc[candidates.intersects(geom), pop_col].sum()))
    result["pop_sum_cell"] = sums
    result["pop_density_cell"] = np.array(sums) / area_km2
    return gpd.GeoDataFrame(result, geometry="geometry", crs=features.crs)


def add_cell_terrain_features(
    features: gpd.GeoDataFrame,
    cell_geometries: gpd.GeoSeries,
    terrain_rasters: dict[str, Path],
) -> gpd.GeoDataFrame:
    """Add terrain summaries computed over each grid cell."""

    result = features.copy()
    raster_specs = (
        ("dem", "elev_mean_cell"),
        ("slope", "slope_mean_cell"),
        ("tri", "ruggedness_mean_cell"),
    )
    for raster_key, output_col in raster_specs:
        zs = raster_zonal_stats(
            cell_geometries,
            terrain_rasters[raster_key],
            stats=("mean",),
            all_touched=True,
            desc=f"{output_col} raster stats by cell",
        )
        result[output_col] = pd.DataFrame(zs, index=result.index)["mean"]

    dem_stats = raster_zonal_stats(
        cell_geometries,
        terrain_rasters["dem"],
        stats=("min", "max", "mean"),
        all_touched=True,
        desc="DEM relief stats by cell",
    )
    dem_df = pd.DataFrame(dem_stats, index=result.index)
    result["relief_cell"] = dem_df["max"] - dem_df["min"]
    result["tpi_cell"] = result["elev_mean"] - dem_df["mean"]
    return gpd.GeoDataFrame(result, geometry="geometry", crs=features.crs)


def add_cell_soil_features(
    features: gpd.GeoDataFrame,
    cell_geometries: gpd.GeoSeries,
    soil_rasters: dict[str, Path],
) -> gpd.GeoDataFrame:
    """Add SoilGrids summaries computed over each grid cell."""

    if not soil_rasters:
        return features
    result = features.copy()
    for feature_name, raster_path in soil_rasters.items():
        zs = raster_zonal_stats(
            cell_geometries,
            raster_path,
            stats=("mean",),
            all_touched=True,
            desc=f"{feature_name} raster stats by cell",
        )
        result[f"{feature_name}_cell"] = pd.DataFrame(zs, index=result.index)["mean"]
    return gpd.GeoDataFrame(result, geometry="geometry", crs=features.crs)


def raster_values_by_cell(
    cell_geometries: gpd.GeoSeries,
    raster_path: Path,
    *,
    desc: str,
) -> list[np.ndarray]:
    """Return valid raster values inside each cell polygon."""

    from rasterio.features import geometry_mask
    from rasterio.windows import Window, from_bounds
    from shapely.geometry import mapping

    values_by_cell: list[np.ndarray] = []
    with rasterio.open(raster_path) as src:
        raster_window = Window(0, 0, src.width, src.height)
        nodata = src.nodata
        for geom in cell_geometries:
            if geom is None or geom.is_empty:
                values_by_cell.append(np.array([], dtype="float64"))
                continue
            try:
                window = from_bounds(*geom.bounds, transform=src.transform)
                window = window.round_offsets().round_lengths()
                col_start = max(int(window.col_off), int(raster_window.col_off))
                row_start = max(int(window.row_off), int(raster_window.row_off))
                col_stop = min(int(window.col_off + window.width), int(raster_window.col_off + raster_window.width))
                row_stop = min(int(window.row_off + window.height), int(raster_window.row_off + raster_window.height))
                window = Window(col_start, row_start, max(0, col_stop - col_start), max(0, row_stop - row_start))
            except Exception:
                values_by_cell.append(np.array([], dtype="float64"))
                continue
            if window.width <= 0 or window.height <= 0:
                values_by_cell.append(np.array([], dtype="float64"))
                continue
            data = src.read(1, window=window, masked=False).astype("float64")
            transform = src.window_transform(window)
            inside = geometry_mask(
                [mapping(geom)],
                out_shape=data.shape,
                transform=transform,
                invert=True,
                all_touched=True,
            )
            valid = inside & np.isfinite(data)
            if nodata is not None:
                valid = valid & (data != nodata)
            values_by_cell.append(data[valid])
    return values_by_cell


def add_cell_clms_hrl_features(
    features: gpd.GeoDataFrame,
    cell_geometries: gpd.GeoSeries,
    clms_rasters: dict[str, Path],
) -> gpd.GeoDataFrame:
    """Add CLMS high-resolution-layer and CLC-change features by grid cell."""

    if not clms_rasters:
        return features
    result = features.copy()

    for feature_name in CLMS_CONTINUOUS_RASTERS:
        raster_path = clms_rasters.get(feature_name)
        if raster_path is None:
            continue
        values_by_cell = raster_values_by_cell(
            cell_geometries,
            raster_path,
            desc=f"{feature_name} values by cell",
        )
        means = []
        coverage = []
        for values in values_by_cell:
            valid = values[~np.isin(values, list(CLMS_CONTINUOUS_NODATA_VALUES))]
            means.append(float(np.mean(valid)) if valid.size else np.nan)
            coverage.append(float(valid.size / values.size) if values.size else np.nan)
        result[f"{feature_name}_mean_cell"] = means
        result[f"{feature_name}_coverage_cell"] = coverage

    for feature_name in CLMS_CATEGORICAL_RASTERS:
        raster_path = clms_rasters.get(feature_name)
        if raster_path is None:
            continue
        values_by_cell = raster_values_by_cell(
            cell_geometries,
            raster_path,
            desc=f"{feature_name} values by cell",
        )
        modes = []
        nonzero_share = []
        valid_share = []
        for values in values_by_cell:
            rounded = values[np.isfinite(values)].astype("int64")
            valid = rounded[~np.isin(rounded, list(CLMS_CATEGORICAL_NODATA_VALUES))]
            if valid.size:
                unique, counts = np.unique(valid, return_counts=True)
                modes.append(str(int(unique[np.argmax(counts)])))
                nonzero_share.append(float(np.count_nonzero(valid) / valid.size))
            else:
                modes.append("none")
                nonzero_share.append(0.0)
            valid_share.append(float(valid.size / rounded.size) if rounded.size else 0.0)
        result[f"{feature_name}_mode_cell"] = pd.Series(modes, index=result.index, dtype="string")
        result[f"{feature_name}_nonzero_share_cell"] = nonzero_share
        result[f"{feature_name}_valid_share_cell"] = valid_share

    if "clc_change_2012_mode_cell" in result.columns and "clc_change_2018_mode_cell" in result.columns:
        changed = result["clc_change_2012_mode_cell"].ne(result["clc_change_2018_mode_cell"])
        both_none = result["clc_change_2012_mode_cell"].eq("none") & result["clc_change_2018_mode_cell"].eq("none")
        result["clc_changed_mode_cell"] = changed.mask(both_none, False).astype("string")
    return gpd.GeoDataFrame(result, geometry="geometry", crs=features.crs)


def cell_line_density(cells: gpd.GeoSeries, lines: gpd.GeoDataFrame, config: PipelineConfig) -> pd.Series:
    """Compute line length per square kilometre inside each grid cell."""

    if lines is None or lines.empty:
        return pd.Series(np.nan, index=cells.index)
    line_sindex = lines.sindex
    area_km2 = cell_area_km2(config)
    values = []
    for geom in cells:
        idx = list(line_sindex.query(geom, predicate="intersects"))
        if not idx:
            values.append(0.0)
            continue
        candidates = lines.geometry.iloc[idx]
        try:
            length_m = float(candidates.intersection(geom).length.sum())
        except GEOSException:
            length_m = sum(safe_intersection_measure(candidate, geom, measure="length") for candidate in candidates)
        values.append(length_m / area_km2)
    return pd.Series(values, index=cells.index)


def cell_polygon_share(cells: gpd.GeoSeries, polygons: gpd.GeoDataFrame) -> pd.Series:
    """Compute polygon coverage share inside each grid cell."""

    if polygons is None or polygons.empty:
        return pd.Series(np.nan, index=cells.index)
    polygon_sindex = polygons.sindex
    values = []
    for geom in cells:
        idx = list(polygon_sindex.query(geom, predicate="intersects"))
        if not idx:
            values.append(0.0)
            continue
        candidates = polygons.geometry.iloc[idx]
        try:
            area = float(candidates.intersection(geom).area.sum())
        except GEOSException:
            area = sum(safe_intersection_measure(candidate, geom, measure="area") for candidate in candidates)
        values.append(min(area / geom.area, 1.0) if geom.area else np.nan)
    return pd.Series(values, index=cells.index)


def add_cell_osm_features(
    features: gpd.GeoDataFrame,
    cell_geometries: gpd.GeoSeries,
    config: PipelineConfig,
    osm_layers: dict[str, gpd.GeoDataFrame] | None,
) -> gpd.GeoDataFrame:
    """Add road, drainage, and built-up summaries computed over each grid cell."""

    if not osm_layers:
        return features
    result = features.copy()
    roads = osm_layers.get("roads", gpd.GeoDataFrame(geometry=[], crs=config.working_crs)).copy()
    roads["highway_norm"] = roads["highway"].map(normalize_tag_value) if "highway" in roads.columns else None
    major_roads = roads[roads["highway_norm"].isin(OSM_MAJOR_ROAD_VALUES)].copy()
    local_roads = roads[roads["highway_norm"].isin(OSM_LOCAL_ROAD_VALUES)].copy()
    waterways = osm_layers.get("waterways", gpd.GeoDataFrame(geometry=[], crs=config.working_crs))
    builtup = osm_layers.get("builtup", gpd.GeoDataFrame(geometry=[], crs=config.working_crs))

    result["road_density_cell"] = cell_line_density(cell_geometries, roads, config)
    result["major_road_density_cell"] = cell_line_density(cell_geometries, major_roads, config)
    result["local_road_density_cell"] = cell_line_density(cell_geometries, local_roads, config)
    result["drainage_density_cell"] = cell_line_density(cell_geometries, waterways, config)
    result["builtup_pct_cell"] = cell_polygon_share(cell_geometries, builtup)
    return gpd.GeoDataFrame(result, geometry="geometry", crs=features.crs)


def extract_grid_level_features(
    grid: gpd.GeoDataFrame,
    config: PipelineConfig,
    *,
    admin_layers: dict[str, gpd.GeoDataFrame],
    landcover_path: Path | None,
    population_source: tuple[str, Path | gpd.GeoDataFrame, str | None],
    terrain_rasters: dict[str, Path],
    osm_layers: dict[str, gpd.GeoDataFrame] | None,
    protected_areas: gpd.GeoDataFrame | None,
    soil_rasters: dict[str, Path],
    clms_rasters: dict[str, Path],
) -> gpd.GeoDataFrame:
    """Extract point and single-cell polygon features for grid cells."""

    cell_geometries = grid.geometry.copy()
    feature_points = grid.copy()
    feature_points["geometry"] = feature_points.geometry.centroid
    features = extract_point_features(
        feature_points,
        config,
        admin_layers=admin_layers,
        landcover_path=landcover_path,
        population_source=population_source,
        terrain_rasters=terrain_rasters,
        osm_layers=osm_layers,
        protected_areas=protected_areas,
        soil_rasters=soil_rasters,
    )
    features["geometry"] = cell_geometries
    features = gpd.GeoDataFrame(features, geometry="geometry", crs=config.working_crs)
    cells = gpd.GeoSeries(cell_geometries, index=features.index, crs=config.working_crs)
    features = add_cell_landcover_features(features, cells, config, landcover_path)
    features = add_cell_population_features(features, cells, config, population_source)
    features = add_cell_terrain_features(features, cells, terrain_rasters)
    features = add_cell_soil_features(features, cells, soil_rasters)
    features = add_cell_clms_hrl_features(features, cells, clms_rasters)
    features = add_cell_osm_features(features, cells, config, osm_layers)
    return features


def extract_grid_level_features_chunked_to_parquet(
    table: gpd.GeoDataFrame,
    config: PipelineConfig,
    output_path: Path,
    *,
    max_chunks: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Extract grid-level features in chunks and stream them to Parquet."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = config.processed_cache_dir / "feature_chunks" / output_path.stem
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    writer: pq.ParquetWriter | None = None
    rows = 0
    columns: list[str] = []
    try:
        for chunk_index, start in enumerate(range(0, len(table), config.chunk_size)):
            if max_chunks is not None and chunk_index >= max_chunks:
                LOGGER.info("Stopping after %s chunk(s) for %s", max_chunks, output_path)
                break
            stop = min(start + config.chunk_size, len(table))
            LOGGER.info("Extracting grid-level feature chunk rows %s-%s of %s", start, stop, len(table))
            chunk = table.iloc[start:stop].copy()
            features = extract_grid_level_features(chunk, config, **kwargs)
            features = normalize_feature_dtypes(features)
            columns = list(features.columns)
            rows += len(features)

            chunk_path = temp_dir / f"chunk_{chunk_index:05d}.parquet"
            features.to_parquet(chunk_path, index=False)
            arrow_table = pq.read_table(chunk_path)
            if writer is None:
                writer = pq.ParquetWriter(output_path, arrow_table.schema, compression="snappy")
            writer.write_table(arrow_table)
            del arrow_table, features, chunk
    finally:
        if writer is not None:
            writer.close()
        shutil.rmtree(temp_dir, ignore_errors=True)

    LOGGER.info("Wrote chunked grid-level feature table %s with %s rows", output_path, rows)
    return {"rows": rows, "columns": columns, "path": str(output_path)}


def run_raw_grid_level_extraction(config: PipelineConfig, *, first_chunk_only: bool = False) -> dict[str, Any]:
    """Build raw grid-level feature Parquets for training countries and Slovakia."""

    ensure_dirs(config)
    metadata: dict[str, Any] = {
        "pipeline": "farmguessr_features.grid_level_pipeline",
        "working_crs": config.working_crs,
        "countries": list(COUNTRY_CODES),
        "training_countries": list(TRAINING_COUNTRY_FILES),
        "target_country": "SK",
        "grid_resolution_m": config.grid_resolution_m,
        "radii_m": list(config.radii_m),
        "first_chunk_only": first_chunk_only,
        "notes": [
            "This is an end-to-end grid-level feature extraction run.",
            "Radius-based feature extraction is disabled, so no per-circle aggregate features are computed.",
            "Training output is a full grid for HU/AT/HR/SI, not farm-centered points.",
            "Backyard herd types are excluded from positive labels.",
            "Grid labels use herd_type with an 80% dominant-mass rule or the configured allowed mixture labels.",
            f"Unsupported mixtures are labeled as {NEGATIVE_HERD_LABEL}.",
            "Slovakia output is an unlabeled candidate grid feature table.",
            "First-chunk test mode was enabled; outputs are incomplete." if first_chunk_only else "All chunks were processed.",
        ],
    }

    LOGGER.info("Loading local herd records")
    herds = load_local_herd_records(config)
    LOGGER.info("Prepared %s herd records for HU/AT/HR/SI", len(herds))

    LOGGER.info("Downloading administrative boundaries")
    admin_layers = download_admin_boundaries(config)
    study_boundary = admin_layers["nuts0"][admin_layers["nuts0"]["NUTS_ID"].isin(COUNTRY_CODES)].copy()

    LOGGER.info("Downloading land cover")
    landcover_path = download_landcover(config, study_boundary)

    LOGGER.info("Downloading population grid")
    population_path = download_population(config)
    population_source = read_population_layer(population_path, config, study_boundary)

    LOGGER.info("Downloading DEM")
    dem_path = download_dem(config, study_boundary)
    terrain_rasters = derive_terrain_rasters(config, dem_path)

    osm_layers = None
    if config.include_osm:
        LOGGER.info("Downloading and preparing OSM layers")
        osm_paths = download_osm_extracts(config)
        osm_layers = prepare_osm_layers(config, osm_paths)

    protected_areas = download_protected_areas(config, study_boundary)
    soil_rasters = download_soils(config, study_boundary)
    clms_rasters = resolve_clms_hrl_rasters()

    LOGGER.info("Building labeled training grid at %sm", config.grid_resolution_m)
    training_grid = prepare_training_grid(config, admin_layers, herds)

    LOGGER.info("Building Slovakia candidate grid at %sm", config.grid_resolution_m)
    slovakia_grid = build_slovakia_grid(config, admin_layers)

    common_kwargs = {
        "admin_layers": admin_layers,
        "landcover_path": landcover_path,
        "population_source": population_source,
        "terrain_rasters": terrain_rasters,
        "osm_layers": osm_layers,
        "protected_areas": protected_areas,
        "soil_rasters": soil_rasters,
        "clms_rasters": clms_rasters,
    }
    max_chunks = 1 if first_chunk_only else None

    LOGGER.info("Extracting raw training grid-level features")
    training_export = extract_grid_level_features_chunked_to_parquet(
        training_grid,
        config,
        config.output_dir / config.output_training_table,
        max_chunks=max_chunks,
        **common_kwargs,
    )

    LOGGER.info("Extracting raw Slovakia grid-level features")
    slovakia_export = extract_grid_level_features_chunked_to_parquet(
        slovakia_grid,
        config,
        config.output_dir / config.output_slovakia_table,
        max_chunks=max_chunks,
        **common_kwargs,
    )

    metadata["config"] = serializable_config(config)
    write_metadata(training_export, slovakia_export, metadata, config)
    return {
        "training": Path(training_export["path"]),
        "slovakia": Path(slovakia_export["path"]),
        "metadata": config.output_dir / config.output_metadata,
    }


def build_prep_config(args: argparse.Namespace, raw_outputs: dict[str, Path]) -> GridLevelPrepConfig:
    """Create the ML-preparation config for extracted grid-level features."""

    grid_resolution_m = int(args.grid_resolution_m)
    return GridLevelPrepConfig(
        training_input=raw_outputs["training"],
        slovakia_input=raw_outputs["slovakia"],
        output_dir=args.prepared_output_dir.expanduser(),
        training_output_name=f"{output_file_stem('training_ml_prepared', grid_resolution_m, first_chunk_only=args.first_chunk_only)}.parquet",
        slovakia_output_name=f"{output_file_stem('slovakia_ml_prepared', grid_resolution_m, first_chunk_only=args.first_chunk_only)}.parquet",
        metadata_output_name=f"{output_file_stem('ml_prep_metadata', grid_resolution_m, first_chunk_only=args.first_chunk_only)}.json",
        correlation_output_name=f"{output_file_stem('training_feature_correlations', grid_resolution_m, first_chunk_only=args.first_chunk_only)}.csv",
        correlation_sample_size=args.correlation_sample_size,
        correlation_threshold=args.correlation_threshold,
        nearest_impute_k=args.nearest_impute_k,
        keep_lau_id=args.keep_lau_id,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Build and prepare grid-cell-only FarmGuessr ML feature tables.")
    parser.add_argument("--grid-resolution-m", type=int, default=200)
    parser.add_argument("--raw-output-dir", type=Path, default=DEFAULT_RAW_OUTPUT_DIR)
    parser.add_argument("--prepared-output-dir", type=Path, default=DEFAULT_PREPARED_OUTPUT_DIR)
    parser.add_argument("--terrain-resolution-m", type=int, default=100)
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--number-of-threads", type=int, default=14)
    parser.add_argument(
        "--local-clc2018-path",
        type=Path,
        default=None,
        help="Path to the local CLC2018 100 m raster.",
    )
    parser.add_argument("--correlation-sample-size", type=int, default=250_000)
    parser.add_argument("--correlation-threshold", type=float, default=0.90)
    parser.add_argument("--nearest-impute-k", type=int, default=5)
    parser.add_argument("--keep-lau-id", action="store_true")
    parser.add_argument(
        "--skip-raw-extraction",
        action="store_true",
        help="Reuse existing raw grid-level Parquets for the selected grid size and only rerun ML preparation.",
    )
    parser.add_argument(
        "--first-chunk-only",
        action="store_true",
        help="Testing mode: extract only the first training chunk and first Slovakia chunk, then run preparation on those partial raw tables.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run raw grid-level extraction and ML preparation."""

    configure_logging()
    args = parse_args(argv)
    extraction_config = build_pipeline_config(args)
    raw_outputs = {
        "training": extraction_config.output_dir / extraction_config.output_training_table,
        "slovakia": extraction_config.output_dir / extraction_config.output_slovakia_table,
        "metadata": extraction_config.output_dir / extraction_config.output_metadata,
    }

    if args.skip_raw_extraction:
        missing = [str(path) for key, path in raw_outputs.items() if key != "metadata" and not path.exists()]
        if missing:
            raise FileNotFoundError(f"Cannot skip raw extraction; missing raw output(s): {missing}")
    else:
        raw_outputs = run_raw_grid_level_extraction(extraction_config, first_chunk_only=args.first_chunk_only)

    prep_config = build_prep_config(args, raw_outputs)
    prep_metadata = prepare_grid_level_tables(prep_config)

    summary = {
        "raw_outputs": {key: str(value) for key, value in raw_outputs.items()},
        "prepared_outputs": prep_metadata["outputs"],
        "rows": prep_metadata["rows"],
        "columns": prep_metadata["columns"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        LOGGER.error("Interrupted")
        raise SystemExit(130)
