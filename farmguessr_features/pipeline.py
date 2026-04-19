"""Build harmonized geospatial feature tables for FarmGuessr.

This module ingests local herd CSV files, downloads open geospatial reference
layers, extracts interpretable spatial features in EPSG:3035, and writes:

* full-grid training features for HU, AT, HR, and SI with herd-type labels
* Slovakia candidate grid features for later unlabeled prediction

No modeling, scoring, feature selection, or validation splits are performed
here.
"""

from __future__ import annotations

import argparse
import shutil
import html
import json
import logging
import math
import os
import sys
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("ARROW_USER_SIMD_LEVEL", "NONE")

import geopandas as gpd
import jwt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyogrio
import pyproj
import rasterio
import requests
from shapely import make_valid
from shapely.errors import GEOSException
from pyproj import CRS
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, rasterize
from rasterio.merge import merge as raster_merge
from rasterio.transform import from_origin
from rasterio.windows import Window, from_bounds
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from scipy import ndimage
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union
from tqdm import tqdm


LOGGER = logging.getLogger("farmguessr_features")

NUMBER_OF_THREADS = 13

COUNTRY_CODES = ("HU", "AT", "HR", "SI", "SK")
TRAINING_COUNTRY_FILES = {
    "HU": "herd_hungary.csv",
    "AT": "herd_austria.csv",
    "HR": "herd_croatia.csv",
    "SI": "herd_slovenia.csv",
}
GEOFABRIK_COUNTRY_SLUGS = {
    "HU": "hungary",
    "AT": "austria",
    "HR": "croatia",
    "SI": "slovenia",
    "SK": "slovakia",
}

CLC_GROUPS = {
    "urban": {111, 112, 121, 122, 123, 124, 131, 132, 133, 141, 142},
    "arable": {211, 212, 213, 221, 222, 223, 241, 242, 243, 244},
    "pasture": {231},
    "forest": {311, 312, 313, 324},
    "semi_natural": {321, 322, 323, 331, 332, 333, 334, 335},
    "wetland": {411, 412, 421, 422, 423},
    "water": {511, 512, 521, 522, 523},
}
CLC_ALL_CODES = {code for codes in CLC_GROUPS.values() for code in codes}
STRING_FEATURE_COLUMNS = {
    "cell_id",
    "country_code",
    "farm_type_name",
    "herd_type_label",
    "nuts2_id",
    "nuts3_id",
    "lau_id",
    "clc_group",
    "nearest_road_class",
}
INTEGER_FEATURE_COLUMNS = {
    "farm_id",
    "farm_type_id",
    "herd_size",
    "clc_raster_value",
    "clc_code",
}
NEGATIVE_HERD_LABEL = "no_herd"
EXCLUDED_HERD_TYPE_LABELS = {"backyard"}
HERD_TYPE_DOMINANCE_THRESHOLD = 0.80
ALLOWED_HERD_TYPE_MIXTURES = frozenset(
    {
        tuple(sorted(pair))
        for pair in (
            ("commercial small ruminants", "small commercial beef"),
            ("small commercial beef", "small-scale commercial pig"),
            ("large commercial dairy", "small commercial beef"),
            ("commercial small ruminants", "small-scale commercial pig"),
            ("large commercial beef", "small commercial beef"),
        )
    }
)


def env_path(name: str) -> Path | None:
    """Return an environment variable as a Path when it is non-empty."""

    value = os.getenv(name)
    return Path(value).expanduser() if value else None


def default_clms_service_key_path() -> Path | None:
    """Resolve the default CLMS service-key path, including the local project key."""

    env_configured = (
        env_path("CLMS_SERVICE_KEY_JSON")
        or env_path("COPERNICUS_KEY_JSON")
        or env_path("COPERNICUS_KEY_PATH")
    )
    if env_configured:
        return env_configured

    data_dir = Path(__file__).resolve().parents[1] / "data"
    for file_name in ("coppernicus_key.json", "copernicus_key.json"):
        candidate = data_dir / file_name
        if candidate.exists():
            return candidate
    return None


def default_local_clc2018_path() -> Path | None:
    """Resolve the local manually downloaded CLC2018 100 m raster."""

    configured = env_path("LOCAL_CLC2018_PATH")
    if configured:
        return configured
    data_dir = Path(__file__).resolve().parents[1] / "data"
    candidates = [
        data_dir
        / "u2018_clc2018_v2020_20u1_raster100m"
        / "DATA"
        / "U2018_CLC2018_V2020_20u1.tif",
        data_dir
        / "U2018_CLC2018_V2020_20u1.tif",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None

OSM_MAJOR_ROAD_VALUES = {
    "motorway",
    "trunk",
    "primary",
    "motorway_link",
    "trunk_link",
    "primary_link",
}
OSM_LOCAL_ROAD_VALUES = {
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "service",
    "track",
    "secondary_link",
    "tertiary_link",
}


@dataclass
class PipelineConfig:
    """Runtime configuration for the extraction pipeline."""

    project_root: Path = Path(__file__).resolve().parents[1]
    data_dir: Path = Path(__file__).resolve().parents[1] / "data"
    cache_dir: Path = Path(__file__).resolve().parents[1] / "cache"
    output_dir: Path = Path(__file__).resolve().parents[1] / "outputs"
    raw_cache_dir: Path = Path(__file__).resolve().parents[1] / "cache" / "raw"
    processed_cache_dir: Path = Path(__file__).resolve().parents[1] / "cache" / "processed"
    working_crs: str = "EPSG:3035"
    wgs84_crs: str = "EPSG:4326"
    grid_resolution_m: int = 500
    radii_m: tuple[int, ...] = (250, 500, 1000, 3000, 5000)
    landcover_resolution_m: int = 100
    terrain_resolution_m: int = 250
    population_year: int = 2021
    chunk_size: int = 25_000
    number_of_threads: int = NUMBER_OF_THREADS
    request_timeout_s: int = 120
    download_retries: int = 3
    require_landcover: bool = True
    include_osm: bool = True
    include_protected_areas: bool = True
    include_soils: bool = False
    nuts_year: int = 2021
    lau_year: int = 2021
    output_training_table: str = "training_grid_features.parquet"
    output_slovakia_table: str = "slovakia_candidate_features.parquet"
    output_metadata: str = "feature_pipeline_metadata.json"
    local_clc2018_path: Path | None = field(default_factory=lambda: default_local_clc2018_path())
    clc2018_url: str | None = field(default_factory=lambda: os.getenv("CLC2018_URL"))
    clms_bearer_token: str | None = field(default_factory=lambda: os.getenv("CLMS_BEARER_TOKEN"))
    clms_service_key_path: Path | None = field(default_factory=default_clms_service_key_path)
    clms_token_lifetime_s: int = 3600
    clms_download_wait_s: int = 0
    clms_download_poll_s: int = 30

    @property
    def gisco_base(self) -> str:
        return "https://gisco-services.ec.europa.eu/distribution/v2"


def configure_logging() -> None:
    """Configure concise process logging."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def ensure_dirs(config: PipelineConfig) -> None:
    """Create cache and output directories."""

    for directory in (config.cache_dir, config.raw_cache_dir, config.processed_cache_dir, config.output_dir):
        directory.mkdir(parents=True, exist_ok=True)


def same_crs(left: Any, right: Any) -> bool:
    """Return True when two CRS definitions are equivalent for this pipeline."""

    left_crs = CRS.from_user_input(left)
    right_crs = CRS.from_user_input(right)
    if left_crs == right_crs or left_crs.equals(right_crs):
        return True
    left_epsg = left_crs.to_epsg()
    right_epsg = right_crs.to_epsg()
    if left_epsg is not None and left_epsg == right_epsg:
        return True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return left_crs.to_proj4() == right_crs.to_proj4()


def parallel_map_ordered(
    items: Iterable[Any],
    worker: Any,
    *,
    total: int,
    desc: str,
    config: PipelineConfig,
) -> list[Any]:
    """Map work over items with bounded threads while preserving input order."""

    if config.number_of_threads <= 1 or total <= 1:
        return [worker(item) for item in tqdm(items, total=total, desc=desc)]
    with ThreadPoolExecutor(max_workers=config.number_of_threads) as executor:
        return list(tqdm(executor.map(worker, items), total=total, desc=desc))


def resolve_data_path(config: PipelineConfig, relative_or_absolute: str | Path) -> Path:
    """Resolve an input data path relative to the configured data directory."""

    path = Path(relative_or_absolute)
    if path.is_absolute():
        return path
    return config.data_dir / path


def download_file(
    url: str,
    destination: Path,
    config: PipelineConfig,
    *,
    headers: dict[str, str] | None = None,
    overwrite: bool = False,
) -> Path:
    """Download a URL into the cache with retry and atomic rename."""

    if destination.exists() and not overwrite:
        LOGGER.info("Using cached download: %s", destination)
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, config.download_retries + 1):
        try:
            LOGGER.info("Downloading %s", url)
            with requests.get(url, headers=headers, stream=True, timeout=config.request_timeout_s) as response:
                response.raise_for_status()
                with tmp_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            tmp_path.replace(destination)
            return destination
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            if attempt == config.download_retries:
                raise RuntimeError(f"Failed to download {url}") from exc
            LOGGER.warning("Download failed on attempt %s/%s: %s", attempt, config.download_retries, exc)
            time.sleep(2 * attempt)
    return destination


def validate_downloaded_archive(path: Path) -> None:
    """Reject common failed-download cases before extraction."""

    if not path.exists():
        raise FileNotFoundError(path)
    if path.stat().st_size == 0:
        raise RuntimeError(f"Downloaded archive is empty: {path}")
    with path.open("rb") as handle:
        prefix = handle.read(512).lstrip().lower()
    if prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html"):
        raise RuntimeError(f"Downloaded archive is an HTML page, not data: {path}")
    if path.suffix.lower() == ".zip" and not zipfile.is_zipfile(path):
        raise RuntimeError(f"Downloaded archive is not a valid ZIP file: {path}")


def extract_zip(zip_path: Path, destination_dir: Path) -> Path:
    """Extract a ZIP archive once and return the extraction directory."""

    destination_dir.mkdir(parents=True, exist_ok=True)
    marker = destination_dir / ".extracted"
    if marker.exists():
        return destination_dir
    LOGGER.info("Extracting %s", zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(destination_dir)
    marker.write_text("ok\n", encoding="utf-8")
    return destination_dir


def find_first(root: Path, suffixes: Iterable[str], *, contains: Iterable[str] = ()) -> Path | None:
    """Find the first file under root matching suffixes and optional name tokens."""

    suffixes_lower = tuple(s.lower() for s in suffixes)
    contains_lower = tuple(token.lower() for token in contains)
    candidates = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        name = path.name.lower()
        if not name.endswith(suffixes_lower):
            continue
        if contains_lower and not all(token in name for token in contains_lower):
            continue
        candidates.append(path)
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: len(str(p)))[0]


def load_local_herd_points(config: PipelineConfig) -> gpd.GeoDataFrame:
    """Load local herd CSVs and normalize farm-level fields in EPSG:3035."""

    farm_type_path = resolve_data_path(config, "farm_type.csv")
    herd_type_path = resolve_data_path(config, "herd_type.csv")
    farm_type_df = pd.read_csv(farm_type_path).rename(columns={"id": "farm_type_id"})
    required_farm_type_cols = {"farm_type_id", "holding type name"}
    missing = required_farm_type_cols - set(farm_type_df.columns)
    if missing:
        raise ValueError(f"{farm_type_path} is missing columns: {sorted(missing)}")
    farm_type_df = farm_type_df[["farm_type_id", "holding type name"]].rename(
        columns={"holding type name": "farm_type_name"}
    )

    if herd_type_path.exists():
        herd_type_df = pd.read_csv(herd_type_path)
        if {"herd type id", "herd type name"}.issubset(herd_type_df.columns):
            LOGGER.info("Loaded herd type lookup with %s rows for validation context", len(herd_type_df))

    frames = []
    required_cols = {"farm ID", "farm type", "herd size", "herd long", "herd lat"}
    for country_code, file_name in TRAINING_COUNTRY_FILES.items():
        csv_path = resolve_data_path(config, file_name)
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing required herd CSV: {csv_path}")
        herd_df = pd.read_csv(csv_path)
        missing = required_cols - set(herd_df.columns)
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

        if {"herd type", "farm type"}.issubset(herd_df.columns):
            mismatch_count = int((herd_df["herd type"] != herd_df["farm type"]).sum())
            if mismatch_count:
                LOGGER.warning("%s has %s rows where herd type differs from farm type", file_name, mismatch_count)

        farm_df = herd_df[["farm ID", "farm type", "herd size", "herd long", "herd lat"]].rename(
            columns={
                "farm ID": "farm_id",
                "farm type": "farm_type_id",
                "herd size": "herd_size",
            }
        )
        farm_df["country_code"] = country_code
        farm_df["herd_long"] = pd.to_numeric(farm_df["herd long"], errors="coerce")
        farm_df["herd_lat"] = pd.to_numeric(farm_df["herd lat"], errors="coerce")
        farm_df["herd_size"] = pd.to_numeric(farm_df["herd_size"], errors="coerce")
        farm_df = farm_df.drop(columns=["herd long", "herd lat"])

        before = len(farm_df)
        farm_df = farm_df[
            farm_df["herd_long"].between(-180, 180)
            & farm_df["herd_lat"].between(-90, 90)
            & farm_df["herd_long"].notna()
            & farm_df["herd_lat"].notna()
        ].copy()
        dropped = before - len(farm_df)
        if dropped:
            LOGGER.warning("Dropped %s invalid coordinate rows from %s", dropped, file_name)

        frames.append(farm_df)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.merge(farm_type_df, on="farm_type_id", how="left")
    missing_names = int(combined["farm_type_name"].isna().sum())
    if missing_names:
        LOGGER.warning("%s rows have farm_type_id values missing from farm_type.csv", missing_names)

    before = len(combined)
    combined = combined.drop_duplicates(
        subset=[
            "country_code",
            "herd_id",
            "farm_id",
            "herd_type_id",
            "farm_type_id",
            "herd_size",
            "herd_long",
            "herd_lat",
        ]
    ).copy()
    if before != len(combined):
        LOGGER.info("Deduplicated %s identical farm rows", before - len(combined))

    gdf = gpd.GeoDataFrame(
        combined,
        geometry=gpd.points_from_xy(combined["herd_long"], combined["herd_lat"]),
        crs=config.wgs84_crs,
    ).to_crs(config.working_crs)
    gdf["x_3035"] = gdf.geometry.x
    gdf["y_3035"] = gdf.geometry.y
    ordered = [
        "country_code",
        "farm_id",
        "farm_type_id",
        "farm_type_name",
        "herd_size",
        "herd_long",
        "herd_lat",
        "x_3035",
        "y_3035",
        "geometry",
    ]
    return gdf[ordered]


def prepare_farm_points(config: PipelineConfig) -> gpd.GeoDataFrame:
    """Prepare local farm points for feature extraction."""

    farms = load_local_herd_points(config)
    LOGGER.info("Prepared %s farm points for HU/AT/HR/SI", len(farms))
    return farms


def load_local_herd_records(config: PipelineConfig) -> gpd.GeoDataFrame:
    """Load local herd rows with herd-type labels for grid-cell target creation."""

    farm_type_path = resolve_data_path(config, "farm_type.csv")
    herd_type_path = resolve_data_path(config, "herd_type.csv")
    farm_type_df = pd.read_csv(farm_type_path).rename(columns={"id": "farm_type_id"})
    herd_type_df = pd.read_csv(herd_type_path).rename(columns={"herd type id": "herd_type_id"})

    required_farm_type_cols = {"farm_type_id", "holding type name"}
    required_herd_type_cols = {"herd_type_id", "herd type name"}
    missing_farm_type = required_farm_type_cols - set(farm_type_df.columns)
    missing_herd_type = required_herd_type_cols - set(herd_type_df.columns)
    if missing_farm_type:
        raise ValueError(f"{farm_type_path} is missing columns: {sorted(missing_farm_type)}")
    if missing_herd_type:
        raise ValueError(f"{herd_type_path} is missing columns: {sorted(missing_herd_type)}")

    farm_type_df = farm_type_df[["farm_type_id", "holding type name"]].rename(
        columns={"holding type name": "farm_type_name"}
    )
    herd_type_df = herd_type_df[["herd_type_id", "herd type name"]].rename(
        columns={"herd type name": "herd_type_name"}
    )

    frames = []
    required_cols = {"herd ID", "farm ID", "herd type", "farm type", "herd size", "herd long", "herd lat"}
    for country_code, file_name in TRAINING_COUNTRY_FILES.items():
        csv_path = resolve_data_path(config, file_name)
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing required herd CSV: {csv_path}")
        herd_df = pd.read_csv(csv_path)
        missing = required_cols - set(herd_df.columns)
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

        if {"herd type", "farm type"}.issubset(herd_df.columns):
            mismatch_count = int((herd_df["herd type"] != herd_df["farm type"]).sum())
            if mismatch_count:
                LOGGER.warning("%s has %s rows where herd type differs from farm type", file_name, mismatch_count)

        normalized = herd_df[
            ["herd ID", "farm ID", "herd type", "farm type", "herd size", "herd long", "herd lat"]
        ].rename(
            columns={
                "herd ID": "herd_id",
                "farm ID": "farm_id",
                "herd type": "herd_type_id",
                "farm type": "farm_type_id",
                "herd size": "herd_size",
                "herd long": "herd_long",
                "herd lat": "herd_lat",
            }
        )
        normalized["country_code"] = country_code
        for column in ("herd_id", "farm_id", "herd_type_id", "farm_type_id", "herd_size", "herd_long", "herd_lat"):
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

        before = len(normalized)
        normalized = normalized[
            normalized["herd_long"].between(-180, 180)
            & normalized["herd_lat"].between(-90, 90)
            & normalized["herd_long"].notna()
            & normalized["herd_lat"].notna()
        ].copy()
        dropped = before - len(normalized)
        if dropped:
            LOGGER.warning("Dropped %s invalid coordinate rows from %s", dropped, file_name)
        frames.append(normalized)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.merge(farm_type_df, on="farm_type_id", how="left")
    combined = combined.merge(herd_type_df, on="herd_type_id", how="left")
    missing_farm_names = int(combined["farm_type_name"].isna().sum())
    missing_herd_names = int(combined["herd_type_name"].isna().sum())
    if missing_farm_names:
        LOGGER.warning("%s rows have farm_type_id values missing from farm_type.csv", missing_farm_names)
    if missing_herd_names:
        LOGGER.warning("%s rows have herd_type_id values missing from herd_type.csv", missing_herd_names)

    before = len(combined)
    combined = combined.drop_duplicates(
        subset=["country_code", "farm_id", "herd_long", "herd_lat", "farm_type_id", "herd_size"]
    ).copy()
    if before != len(combined):
        LOGGER.info("Deduplicated %s identical herd rows", before - len(combined))

    gdf = gpd.GeoDataFrame(
        combined,
        geometry=gpd.points_from_xy(combined["herd_long"], combined["herd_lat"]),
        crs=config.wgs84_crs,
    ).to_crs(config.working_crs)
    gdf["x_3035"] = gdf.geometry.x
    gdf["y_3035"] = gdf.geometry.y
    ordered = [
        "country_code",
        "herd_id",
        "farm_id",
        "herd_type_id",
        "herd_type_name",
        "farm_type_id",
        "farm_type_name",
        "herd_size",
        "herd_long",
        "herd_lat",
        "x_3035",
        "y_3035",
        "geometry",
    ]
    return gdf[ordered]


def gisco_url(config: PipelineConfig, collection: str, file_name: str) -> str:
    """Build a GISCO distribution URL."""

    return f"{config.gisco_base}/{collection}/geojson/{file_name}"


def download_admin_boundaries(config: PipelineConfig) -> dict[str, gpd.GeoDataFrame]:
    """Download and cache NUTS and LAU administrative boundaries."""

    admin_dir = config.raw_cache_dir / "admin"
    admin_dir.mkdir(parents=True, exist_ok=True)

    urls = {
        "nuts0": gisco_url(
            config,
            "nuts",
            f"NUTS_RG_01M_{config.nuts_year}_3035_LEVL_0.geojson",
        ),
        "nuts2": gisco_url(
            config,
            "nuts",
            f"NUTS_RG_01M_{config.nuts_year}_3035_LEVL_2.geojson",
        ),
        "nuts3": gisco_url(
            config,
            "nuts",
            f"NUTS_RG_01M_{config.nuts_year}_3035_LEVL_3.geojson",
        ),
        "lau": gisco_url(config, "lau", f"LAU_RG_01M_{config.lau_year}_3035.geojson"),
    }
    layers = {}
    for name, url in urls.items():
        path = download_file(url, admin_dir / Path(url).name, config)
        gdf = gpd.read_file(path).to_crs(config.working_crs)
        if "CNTR_CODE" in gdf.columns:
            gdf = gdf[gdf["CNTR_CODE"].isin(COUNTRY_CODES)].copy()
        elif "NUTS_ID" in gdf.columns and name.startswith("nuts"):
            gdf = gdf[gdf["NUTS_ID"].str[:2].isin(COUNTRY_CODES)].copy()
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
        layers[name] = gdf
        LOGGER.info("Loaded %s admin layer with %s features", name, len(gdf))
    return layers


def download_population(config: PipelineConfig) -> Path:
    """Download the Eurostat 2021 census population grid."""

    population_dir = config.raw_cache_dir / "population"
    population_dir.mkdir(parents=True, exist_ok=True)
    cached_source = find_cached_population_source(population_dir)
    if cached_source is not None:
        LOGGER.info("Using cached population source: %s", cached_source)
        return cached_source

    url = resolve_population_download_url(config)
    zip_name = Path(url.split("?")[0]).name or "eurostat_census_grid_2021.zip"
    zip_path = download_file(url, population_dir / zip_name, config)
    validate_downloaded_archive(zip_path)
    extract_dir = extract_zip(zip_path, population_dir / zip_path.stem)
    source = find_population_source(extract_dir)
    if source is not None:
        return source
    raise FileNotFoundError(f"No population raster/vector found after extracting {zip_path}")


def find_cached_population_source(population_dir: Path) -> Path | None:
    """Return an already extracted/cached population grid source if available."""

    for extracted_dir in sorted(path for path in population_dir.iterdir() if path.is_dir()):
        source = find_population_source(extracted_dir)
        if source is not None:
            return source
    for zip_path in sorted(population_dir.glob("*.zip")):
        if not zipfile.is_zipfile(zip_path):
            continue
        extract_dir = population_dir / zip_path.stem
        try:
            extract_zip(zip_path, extract_dir)
        except Exception:
            continue
        source = find_population_source(extract_dir)
        if source is not None:
            return source
    return None


def find_population_source(extract_dir: Path) -> Path | None:
    """Find the most likely total-population raster/vector in an extracted package."""

    for tokens in (("tot", "pop"), ("population",), ("grid",)):
        candidate = find_first(extract_dir, (".tif", ".tiff", ".gpkg", ".parquet"), contains=tokens)
        if candidate:
            LOGGER.info("Population source selected: %s", candidate)
            return candidate
    candidate = find_first(extract_dir, (".tif", ".tiff", ".gpkg", ".parquet"))
    if candidate:
        LOGGER.warning("Using first population candidate because total-population file name was ambiguous: %s", candidate)
        return candidate
    return None


def resolve_population_download_url(config: PipelineConfig) -> str:
    """Resolve the current official Eurostat 2021 census population grid ZIP URL."""

    configured = os.getenv("POPULATION_GRID_URL")
    if configured:
        return configured

    page_url = "https://ec.europa.eu/eurostat/web/gisco/geodata/population-distribution/population-grids"
    response = requests.get(page_url, timeout=config.request_timeout_s)
    response.raise_for_status()
    text = html.unescape(response.text)
    candidates = []
    for token in text.replace('"', " ").replace("'", " ").split():
        if "gisco-services.ec.europa.eu" in token and ".zip" in token.lower():
            cleaned = token.split(">")[0].strip()
            candidates.append(cleaned)
    for candidate in candidates:
        lower = candidate.lower()
        if "2021" in lower and ("census" in lower or "grid" in lower):
            return candidate
    if candidates:
        LOGGER.warning("Using first GISCO ZIP link from population grid page: %s", candidates[0])
        return candidates[0]
    raise RuntimeError(
        "Could not resolve the Eurostat 2021 population grid ZIP URL. "
        "Set POPULATION_GRID_URL to the official GISCO download URL."
    )


def load_clms_service_key(config: PipelineConfig) -> dict[str, Any] | None:
    """Load and validate a CLMS/Copernicus service-key JSON file."""

    if not config.clms_service_key_path:
        return None
    key_path = config.clms_service_key_path
    if not key_path.exists():
        raise FileNotFoundError(f"CLMS service key file does not exist: {key_path}")
    try:
        service_key = json.loads(key_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"CLMS service key file is not valid JSON: {key_path}") from exc

    aliases = {
        "client_id": ("client_id", "clientId"),
        "user_id": ("user_id", "userId", "sub"),
        "private_key": ("private_key", "privateKey"),
        "token_uri": ("token_uri", "token_url", "tokenUrl"),
    }
    normalized: dict[str, Any] = dict(service_key)
    for canonical, names in aliases.items():
        if canonical not in normalized:
            for name in names:
                if name in service_key:
                    normalized[canonical] = service_key[name]
                    break

    required = {"client_id", "user_id", "private_key", "token_uri"}
    missing = required - set(normalized)
    if missing:
        present = ", ".join(sorted(service_key))
        raise ValueError(
            f"{key_path} does not look like a CLMS service key. "
            f"Missing required fields: {sorted(missing)}. Present fields: {present}"
        )
    return normalized


def generate_clms_bearer_token(config: PipelineConfig) -> str | None:
    """Generate a short-lived CLMS bearer token from a service-key JSON file."""

    service_key = load_clms_service_key(config)
    if not service_key:
        return None

    now = int(time.time())
    claims = {
        "iss": service_key["client_id"],
        "sub": service_key["user_id"],
        "aud": service_key["token_uri"],
        "iat": now,
        "exp": now + config.clms_token_lifetime_s,
    }
    headers = {}
    key_id = service_key.get("key_id") or service_key.get("kid")
    if key_id:
        headers["kid"] = key_id

    assertion = jwt.encode(
        claims,
        service_key["private_key"],
        algorithm="RS256",
        headers=headers or None,
    )
    response = requests.post(
        service_key["token_uri"],
        headers={
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        data={
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
            "assertion": assertion,
        },
        timeout=config.request_timeout_s,
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(
            f"CLMS token request failed with HTTP {response.status_code}. "
            "Check that the service key belongs to the CLMS land.copernicus.eu API."
        ) from exc

    payload = response.json()
    token = payload.get("access_token")
    if not token:
        raise RuntimeError(f"CLMS token response did not contain access_token; keys: {sorted(payload)}")
    LOGGER.info("Generated CLMS bearer token from service key: %s", config.clms_service_key_path)
    return token


def get_clms_bearer_token(config: PipelineConfig) -> str | None:
    """Return an explicit CLMS token or generate one from a configured service key."""

    if config.clms_bearer_token:
        return config.clms_bearer_token
    return generate_clms_bearer_token(config)


def query_clms_packaged_download_url(config: PipelineConfig) -> str | None:
    """Try to request the official CLMS prepackaged CLC2018 raster download URL."""

    try:
        bearer_token = get_clms_bearer_token(config)
    except Exception as exc:
        LOGGER.warning("CLMS bearer token generation failed; using public EEA fallback if needed: %s", exc)
        return None
    if not bearer_token:
        return None
    headers = {"Accept": "application/json", "Authorization": f"Bearer {bearer_token}"}
    search_url = "https://land.copernicus.eu/api/@search"
    params = {
        "portal_type": "DataSet",
        "SearchableText": "CORINE Land Cover 2018",
        "metadata_fields": [
            "UID",
            "title",
            "@id",
            "downloadable_files",
            "dataset_download_information",
            "dataset_full_format",
        ],
        "b_size": 50,
    }
    try:
        response = requests.get(search_url, params=params, headers=headers, timeout=config.request_timeout_s)
        response.raise_for_status()
        items = response.json().get("items", [])
    except Exception as exc:
        LOGGER.warning("CLMS packaged CLC2018 lookup failed; using public EEA fallback if needed: %s", exc)
        return None

    for item in items:
        selected = select_clc2018_prepackaged_raster(item)
        if not selected:
            continue
        dataset_uid, file_id, title = selected
        LOGGER.info("Found CLMS CLC2018 prepackaged raster: dataset=%s file=%s title=%s", dataset_uid, file_id, title)
        return request_clms_prepackaged_download_url(dataset_uid, file_id, headers, config)
    return None


def select_clc2018_prepackaged_raster(item: dict[str, Any]) -> tuple[str, str, str] | None:
    """Select the CLC2018 100 m GeoTIFF prepackaged file ID from a CLMS search item."""

    title = str(item.get("title", ""))
    title_lower = title.lower()
    if "corine land cover 2018" not in title_lower:
        return None
    if "change" in title_lower:
        return None
    dataset_uid = item.get("UID") or item.get("uid")
    if not dataset_uid:
        return None
    downloadable = item.get("downloadable_files") or {}
    files = downloadable.get("items", []) if isinstance(downloadable, dict) else []
    for file_info in files:
        text = json.dumps(file_info).lower()
        if "geotiff" not in text:
            continue
        if "raster" not in text:
            continue
        if "100" not in text:
            continue
        file_id = file_info.get("@id") or file_info.get("id") or file_info.get("UID") or file_info.get("uid")
        if file_id:
            return str(dataset_uid), str(file_id), title
    return None


def request_clms_prepackaged_download_url(
    dataset_uid: str,
    file_id: str,
    headers: dict[str, str],
    config: PipelineConfig,
) -> str | None:
    """Submit or resume a CLMS prepackaged download and return a ready DownloadURL when available."""

    task_cache = config.processed_cache_dir / "clms_clc2018_prepackaged_task.json"
    task_id = load_cached_clms_task_id(task_cache, dataset_uid, file_id)
    if not task_id:
        post_url = "https://land.copernicus.eu/api/@datarequest_post"
        payload = {"Datasets": [{"DatasetID": dataset_uid, "FileID": file_id}]}
        try:
            response = requests.post(post_url, headers={**headers, "Content-Type": "application/json"}, json=payload, timeout=config.request_timeout_s)
            response.raise_for_status()
            task_payload = response.json()
        except Exception as exc:
            LOGGER.warning("CLMS prepackaged download request failed; using public EEA fallback if needed: %s", exc)
            return None
        task_ids = task_payload.get("TaskIds") or []
        if not task_ids:
            LOGGER.warning("CLMS prepackaged download request returned no TaskIds: %s", task_payload)
            return None
        first_task = task_ids[0]
        task_id = str(first_task.get("TaskID") if isinstance(first_task, dict) else first_task)
        task_cache.parent.mkdir(parents=True, exist_ok=True)
        task_cache.write_text(
            json.dumps({"dataset_uid": dataset_uid, "file_id": file_id, "task_id": task_id}, indent=2),
            encoding="utf-8",
        )
        LOGGER.info("Submitted CLMS prepackaged CLC2018 task %s", task_id)

    return poll_clms_download_url(task_id, headers, config)


def load_cached_clms_task_id(task_cache: Path, dataset_uid: str, file_id: str) -> str | None:
    """Load a cached CLMS task ID when it matches the requested dataset/file."""

    if not task_cache.exists():
        return None
    try:
        payload = json.loads(task_cache.read_text(encoding="utf-8"))
    except Exception:
        return None
    if payload.get("dataset_uid") == dataset_uid and payload.get("file_id") == file_id:
        task_id = payload.get("task_id")
        return str(task_id) if task_id else None
    return None


def poll_clms_download_url(task_id: str, headers: dict[str, str], config: PipelineConfig) -> str | None:
    """Poll CLMS task status for a ready DownloadURL."""

    status_url = "https://land.copernicus.eu/api/@datarequest_status_get"
    deadline = time.time() + max(0, config.clms_download_wait_s)
    first_attempt = True
    while first_attempt or time.time() < deadline:
        first_attempt = False
        try:
            response = requests.get(status_url, params={"TaskID": task_id}, headers=headers, timeout=config.request_timeout_s)
            response.raise_for_status()
            status_payload = response.json()
        except Exception as exc:
            LOGGER.warning("CLMS status request failed for task %s; using public EEA fallback if needed: %s", task_id, exc)
            return None
        task_payload = status_payload.get(task_id) if isinstance(status_payload, dict) else None
        if task_payload is None and isinstance(status_payload, dict):
            task_payload = status_payload
        status = str((task_payload or {}).get("Status", "unknown"))
        download_url = (task_payload or {}).get("DownloadURL")
        if download_url:
            LOGGER.info("CLMS prepackaged CLC2018 task %s is ready", task_id)
            return str(download_url)
        LOGGER.info("CLMS prepackaged CLC2018 task %s status is %s", task_id, status)
        if time.time() >= deadline:
            break
        time.sleep(config.clms_download_poll_s)
    LOGGER.warning(
        "CLMS prepackaged CLC2018 task %s is not ready; using public EEA fallback. "
        "Increase --clms-download-wait-s to wait for CLMS packaging.",
        task_id,
    )
    return None


def download_landcover(config: PipelineConfig, study_boundary_3035: gpd.GeoDataFrame) -> Path | None:
    """Resolve the local CORINE Land Cover 2018 raster path."""

    if not config.require_landcover:
        LOGGER.warning("Skipping land-cover extraction because --skip-landcover was supplied")
        return None

    landcover_dir = config.raw_cache_dir / "landcover"
    landcover_dir.mkdir(parents=True, exist_ok=True)

    if config.local_clc2018_path:
        path = config.local_clc2018_path
        if not path.exists():
            raise FileNotFoundError(f"Configured local CLC2018 raster does not exist: {path}")
        validate_clc2018_raster(path, study_boundary_3035, config)
        LOGGER.info("Using local CLC2018 raster: %s", path)
        return path

    if config.clc2018_url:
        return download_landcover_from_url(config.clc2018_url, landcover_dir, config)

    raise FileNotFoundError(
        "CLC2018 raster was not found. Expected the manually downloaded raster at "
        "data/u2018_clc2018_v2020_20u1_raster100m/DATA/U2018_CLC2018_V2020_20u1.tif, "
        "or set LOCAL_CLC2018_PATH / CLC2018_URL."
    )


def validate_clc2018_raster(raster_path: Path, study_boundary_3035: gpd.GeoDataFrame, config: PipelineConfig) -> None:
    """Validate that the local CLC2018 raster is usable for the study countries."""

    with rasterio.open(raster_path) as src:
        if src.count < 1:
            raise ValueError(f"CLC2018 raster has no bands: {raster_path}")
        if src.crs is None:
            raise ValueError(f"CLC2018 raster has no CRS: {raster_path}")
        if not same_crs(src.crs, config.working_crs):
            LOGGER.info("Local CLC2018 raster CRS is %s and will be reprojected to %s for use", src.crs, config.working_crs)
            return
        minx, miny, maxx, maxy = study_boundary_3035.total_bounds
        bounds = src.bounds
        if minx < bounds.left or miny < bounds.bottom or maxx > bounds.right or maxy > bounds.top:
            raise ValueError(
                f"CLC2018 raster bounds {bounds} do not fully cover study bounds "
                f"{(minx, miny, maxx, maxy)}"
            )
        LOGGER.info("Validated local CLC2018 raster: crs=%s res=%s bounds=%s", src.crs, src.res, src.bounds)


def download_landcover_from_url(
    url: str,
    landcover_dir: Path,
    config: PipelineConfig,
) -> Path:
    """Download a packaged CLC2018 URL and return the contained raster path."""

    suffix = ".zip" if url.lower().split("?")[0].endswith(".zip") else ".tif"
    local_path = download_file(url, landcover_dir / f"clc2018{suffix}", config)
    if local_path.suffix.lower() == ".zip":
        extract_dir = extract_zip(local_path, landcover_dir / "clc2018")
        raster = find_first(extract_dir, (".tif", ".tiff"), contains=("clc",))
        if not raster:
            raster = find_first(extract_dir, (".tif", ".tiff"))
        if not raster:
            raise FileNotFoundError(f"No CLC raster found after extracting {local_path}")
        return raster
    return local_path


def download_landcover_from_eea_arcgis(config: PipelineConfig, study_boundary_3035: gpd.GeoDataFrame) -> Path:
    """Download CLC2018 polygons from EEA ArcGIS and rasterize class codes locally."""

    out_path = config.processed_cache_dir / f"clc2018_eea_vectorized_{config.landcover_resolution_m}m_3035.tif"
    if out_path.exists():
        LOGGER.info("Using cached CLC2018 fallback raster: %s", out_path)
        return out_path

    layer_url = "https://image.discomap.eea.europa.eu/arcgis/rest/services/Corine/CLC2018_WM/MapServer/0/query"
    minx, miny, maxx, maxy = study_boundary_3035.total_bounds
    res = config.landcover_resolution_m
    minx = math.floor(minx / res) * res
    miny = math.floor(miny / res) * res
    maxx = math.ceil(maxx / res) * res
    maxy = math.ceil(maxy / res) * res
    width = int(round((maxx - minx) / res))
    height = int(round((maxy - miny) / res))
    transform = from_origin(minx, maxy, res, res)
    geometry_filter = json.dumps(
        {
            "xmin": minx,
            "ymin": miny,
            "xmax": maxx,
            "ymax": maxy,
            "spatialReference": {"wkid": 3035},
        }
    )

    base_params = {
        "where": "1=1",
        "geometry": geometry_filter,
        "geometryType": "esriGeometryEnvelope",
        "inSR": "3035",
        "outSR": "3035",
        "spatialRel": "esriSpatialRelIntersects",
    }
    count_params = dict(base_params, f="json", returnCountOnly="true")
    count_payload = arcgis_get_json(layer_url, count_params, config)
    feature_count = int(count_payload.get("count", 0))
    if feature_count <= 0:
        raise RuntimeError("EEA ArcGIS CLC2018 fallback returned zero features for the study extent")

    LOGGER.info(
        "Rasterizing %s CLC2018 polygons from EEA ArcGIS into %sx%s cells at %sm",
        feature_count,
        width,
        height,
        res,
    )
    landcover = np.zeros((height, width), dtype=np.int16)
    page_size = 1000
    for offset in tqdm(range(0, feature_count, page_size), desc="CLC2018 ArcGIS pages"):
        params = dict(
            base_params,
            f="geojson",
            outFields="OBJECTID,Code_18",
            returnGeometry="true",
            orderByFields="OBJECTID",
            resultOffset=offset,
            resultRecordCount=page_size,
        )
        payload = arcgis_get_json(layer_url, params, config)
        features = payload.get("features", [])
        if not features:
            LOGGER.warning("CLC2018 ArcGIS page at offset %s returned no features", offset)
            continue
        shapes = []
        for feature in features:
            properties = feature.get("properties") or {}
            geometry = feature.get("geometry")
            code = properties.get("Code_18")
            if not geometry or code in (None, ""):
                continue
            try:
                shapes.append((shape(geometry), int(code)))
            except Exception:
                LOGGER.debug("Skipping malformed CLC2018 feature at offset %s", offset, exc_info=True)
        if shapes:
            rasterize(
                shapes,
                out=landcover,
                transform=transform,
                fill=0,
                dtype="int16",
                all_touched=False,
            )

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "int16",
        "crs": config.working_crs,
        "transform": transform,
        "nodata": 0,
        "compress": "deflate",
        "predictor": 2,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(landcover, 1)
    LOGGER.info("Wrote CLC2018 fallback raster: %s", out_path)
    return out_path


def arcgis_get_json(url: str, params: dict[str, Any], config: PipelineConfig) -> dict[str, Any]:
    """GET JSON/GeoJSON from an ArcGIS REST endpoint with retries and error checks."""

    last_exc: Exception | None = None
    for attempt in range(1, config.download_retries + 1):
        try:
            response = requests.get(url, params=params, timeout=config.request_timeout_s)
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and "error" in payload:
                raise RuntimeError(payload["error"])
            if not isinstance(payload, dict):
                raise RuntimeError(f"Expected JSON object from {url}, got {type(payload).__name__}")
            return payload
        except Exception as exc:
            last_exc = exc
            if attempt == config.download_retries:
                break
            LOGGER.warning("ArcGIS request failed on attempt %s/%s: %s", attempt, config.download_retries, exc)
            time.sleep(2 * attempt)
    raise RuntimeError(f"ArcGIS request failed for {url}") from last_exc


def copernicus_dem_tile_name(lat: int, lon: int) -> str:
    """Return the Copernicus DEM GLO-30 AWS COG tile name for integer-degree origin."""

    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def download_dem(config: PipelineConfig, study_boundary_3035: gpd.GeoDataFrame) -> Path:
    """Download Copernicus DEM GLO-30 tiles, mosaic, and reproject to EPSG:3035."""

    dem_out = config.processed_cache_dir / f"dem_copernicus_glo30_{config.terrain_resolution_m}m_3035.tif"
    if dem_out.exists():
        LOGGER.info("Using cached DEM mosaic: %s", dem_out)
        return dem_out

    dem_dir = config.raw_cache_dir / "dem_copernicus_glo30"
    dem_dir.mkdir(parents=True, exist_ok=True)
    boundary_wgs84 = study_boundary_3035.to_crs(config.wgs84_crs)
    minx, miny, maxx, maxy = boundary_wgs84.total_bounds
    lons = range(math.floor(minx), math.ceil(maxx))
    lats = range(math.floor(miny), math.ceil(maxy))

    tile_specs = [(lat, lon) for lat in lats for lon in lons]

    def download_tile(spec: tuple[int, int]) -> Path | None:
        lat, lon = spec
        name = copernicus_dem_tile_name(lat, lon)
        url = f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"
        destination = dem_dir / f"{name}.tif"
        try:
            return download_file(url, destination, config)
        except RuntimeError as exc:
            LOGGER.warning("Skipping DEM tile %s: %s", name, exc)
            return None

    tile_paths = [
        path
        for path in parallel_map_ordered(
            tile_specs,
            download_tile,
            total=len(tile_specs),
            desc="DEM tile downloads",
            config=config,
        )
        if path is not None
    ]

    if not tile_paths:
        raise RuntimeError("No Copernicus DEM tiles were downloaded for the study boundary")

    LOGGER.info("Mosaicking %s DEM tiles", len(tile_paths))
    srcs = [rasterio.open(path) for path in tile_paths]
    try:
        mosaic, transform = raster_merge(srcs, bounds=(minx, miny, maxx, maxy), nodata=-32767)
        meta = srcs[0].meta.copy()
        meta.update(
            {
                "driver": "GTiff",
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "transform": transform,
                "nodata": -32767,
                "compress": "deflate",
                "predictor": 2,
                "tiled": True,
                "blockxsize": 512,
                "blockysize": 512,
            }
        )
        tmp_wgs84 = config.processed_cache_dir / "dem_copernicus_glo30_mosaic_wgs84.tif"
        with rasterio.open(tmp_wgs84, "w", **meta) as dst:
            dst.write(mosaic)
    finally:
        for src in srcs:
            src.close()

    reproject_raster(
        tmp_wgs84,
        dem_out,
        config.working_crs,
        resolution=config.terrain_resolution_m,
        resampling=Resampling.bilinear,
    )
    return dem_out


def reproject_raster(
    source: Path,
    destination: Path,
    dst_crs: str,
    *,
    resolution: int | float | None = None,
    resampling: Any = None,
) -> Path:
    """Reproject a raster to the destination CRS."""

    if destination.exists():
        return destination
    if resampling is None:
        resampling = Resampling.nearest
    with rasterio.open(source) as src:
        kwargs: dict[str, Any] = src.meta.copy()
        transform, width, height = calculate_default_transform(
            src.crs,
            dst_crs,
            src.width,
            src.height,
            *src.bounds,
            resolution=resolution,
        )
        kwargs.update(
            {
                "crs": dst_crs,
                "transform": transform,
                "width": width,
                "height": height,
                "compress": "deflate",
            }
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(destination, "w", **kwargs) as dst:
            for band in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, band),
                    destination=rasterio.band(dst, band),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=dst_crs,
                    resampling=resampling,
                )
    return destination


def derive_terrain_rasters(config: PipelineConfig, dem_path: Path) -> dict[str, Path]:
    """Derive slope and ruggedness rasters from a projected DEM."""

    slope_path = dem_path.with_name(dem_path.stem + "_slope_deg.tif")
    tri_path = dem_path.with_name(dem_path.stem + "_tri.tif")
    if slope_path.exists() and tri_path.exists():
        return {"dem": dem_path, "slope": slope_path, "tri": tri_path}

    LOGGER.info("Deriving terrain rasters from %s", dem_path)
    with rasterio.open(dem_path) as src:
        data = src.read(1, masked=True).astype("float32")
        nodata = src.nodata if src.nodata is not None else -9999
        filled = data.filled(np.nan)
        xres = abs(src.transform.a)
        yres = abs(src.transform.e)
        dz_dy, dz_dx = np.gradient(filled, yres, xres)
        slope = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))).astype("float32")
        neighborhood_mean = ndimage.generic_filter(
            filled,
            np.nanmean,
            size=3,
            mode="nearest",
        )
        tri = np.abs(filled - neighborhood_mean).astype("float32")
        profile = src.profile.copy()
        profile.update(
            dtype="float32",
            nodata=nodata,
            compress="deflate",
            tiled=True,
            blockxsize=512,
            blockysize=512,
        )
        for path, array in ((slope_path, slope), (tri_path, tri)):
            out = np.where(np.isfinite(array), array, nodata).astype("float32")
            with rasterio.open(path, "w", **profile) as dst:
                dst.write(out, 1)
    return {"dem": dem_path, "slope": slope_path, "tri": tri_path}


def download_osm_extracts(config: PipelineConfig) -> dict[str, Path]:
    """Download Geofabrik OSM PBF extracts for the five countries."""

    osm_dir = config.raw_cache_dir / "osm"
    osm_dir.mkdir(parents=True, exist_ok=True)

    def download_osm_item(item: tuple[str, str]) -> tuple[str, Path]:
        country_code, slug = item
        url = f"https://download.geofabrik.de/europe/{slug}-latest.osm.pbf"
        return country_code, download_file(url, osm_dir / f"{slug}-latest.osm.pbf", config)

    downloads = parallel_map_ordered(
        list(GEOFABRIK_COUNTRY_SLUGS.items()),
        download_osm_item,
        total=len(GEOFABRIK_COUNTRY_SLUGS),
        desc="OSM extract downloads",
        config=config,
    )
    return dict(downloads)


def prepare_osm_layers(config: PipelineConfig, pbf_paths: dict[str, Path]) -> dict[str, gpd.GeoDataFrame]:
    """Extract roads, settlements, built-up areas, and hydrology from OSM PBFs."""

    processed_dir = config.processed_cache_dir / "osm"
    processed_dir.mkdir(parents=True, exist_ok=True)
    cached = {
        "roads": processed_dir / "osm_roads_3035.parquet",
        "settlements": processed_dir / "osm_settlements_3035.parquet",
        "builtup": processed_dir / "osm_builtup_3035.parquet",
        "waterways": processed_dir / "osm_waterways_3035.parquet",
        "waterbodies": processed_dir / "osm_waterbodies_3035.parquet",
    }
    if all(path.exists() for path in cached.values()):
        layers = {name: gpd.read_parquet(path) for name, path in cached.items()}
        for name in ("builtup", "waterbodies"):
            layers[name] = repair_geometries(layers[name], name)
        return layers

    layer_frames: dict[str, list[gpd.GeoDataFrame]] = {name: [] for name in cached}
    for country_code, pbf_path in pbf_paths.items():
        LOGGER.info("Extracting OSM layers for %s from %s", country_code, pbf_path)
        layers = {row[0] for row in pyogrio.list_layers(pbf_path)}

        line_layers = [layer for layer in ("lines", "multilinestrings") if layer in layers]
        polygon_layers = [layer for layer in ("multipolygons",) if layer in layers]
        point_layers = [layer for layer in ("points",) if layer in layers]

        line_frames = [read_osm_layer(pbf_path, layer, config, country_code) for layer in line_layers]
        lines = concat_geodataframes(line_frames, config.working_crs)
        if not lines.empty:
            if "highway" in lines.columns:
                roads = lines[lines["highway"].map(normalize_tag_value).notna()].copy()
                if not roads.empty:
                    layer_frames["roads"].append(roads)
            if "waterway" in lines.columns:
                waterways = lines[lines["waterway"].map(normalize_tag_value).notna()].copy()
                if not waterways.empty:
                    layer_frames["waterways"].append(waterways)

        point_frames = [read_osm_layer(pbf_path, layer, config, country_code) for layer in point_layers]
        points = concat_geodataframes(point_frames, config.working_crs)
        if not points.empty and "place" in points.columns:
            place_values = {"village", "town", "city", "hamlet"}
            settlements = points[points["place"].map(normalize_tag_value).isin(place_values)].copy()
            if not settlements.empty:
                layer_frames["settlements"].append(settlements)

        polygon_frames = [read_osm_layer(pbf_path, layer, config, country_code) for layer in polygon_layers]
        polygons = concat_geodataframes(polygon_frames, config.working_crs)
        if not polygons.empty:
            builtup_mask = pd.Series(False, index=polygons.index)
            if "landuse" in polygons.columns:
                builtup_mask = builtup_mask | polygons["landuse"].map(normalize_tag_value).isin(
                    {"residential", "industrial", "commercial", "retail", "farmyard"}
                )
            if "building" in polygons.columns:
                builtup_mask = builtup_mask | polygons["building"].map(normalize_tag_value).notna()
            builtup = polygons[builtup_mask].copy()
            if not builtup.empty:
                layer_frames["builtup"].append(builtup)

            water_mask = pd.Series(False, index=polygons.index)
            if "natural" in polygons.columns:
                water_mask = water_mask | polygons["natural"].map(normalize_tag_value).eq("water")
            if "water" in polygons.columns:
                water_mask = water_mask | polygons["water"].map(normalize_tag_value).notna()
            if "landuse" in polygons.columns:
                water_mask = water_mask | polygons["landuse"].map(normalize_tag_value).eq("reservoir")
            waterbodies = polygons[water_mask].copy()
            if not waterbodies.empty:
                layer_frames["waterbodies"].append(waterbodies)

    outputs = {}
    for name, frames in layer_frames.items():
        if frames:
            gdf = pd.concat(frames, ignore_index=True)
            gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=config.working_crs)
        else:
            gdf = gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=config.working_crs)
        keep_cols = [col for col in ("country_code", "highway", "place", "landuse", "building", "waterway", "water", "natural", "geometry") if col in gdf.columns]
        gdf = gdf[keep_cols].copy()
        for col in [col for col in keep_cols if col != "geometry"]:
            gdf[col] = gdf[col].map(normalize_tag_value)
        if name in {"builtup", "waterbodies"}:
            gdf = repair_geometries(gdf, name)
        gdf.to_parquet(cached[name])
        outputs[name] = gdf
        LOGGER.info("Prepared OSM %s layer with %s features", name, len(gdf))
    return outputs


def repair_geometry(geom: Any) -> Any:
    """Repair invalid geometries before overlay operations."""

    if geom is None or geom.is_empty or geom.is_valid:
        return geom
    try:
        return make_valid(geom)
    except Exception:
        try:
            return geom.buffer(0)
        except Exception:
            return geom


def repair_geometries(gdf: gpd.GeoDataFrame, layer_name: str) -> gpd.GeoDataFrame:
    """Repair invalid geometries in a layer and drop empty results."""

    if gdf.empty:
        return gdf
    invalid = ~gdf.geometry.is_valid
    invalid_count = int(invalid.sum())
    if invalid_count:
        LOGGER.info("Repairing %s invalid geometries in OSM %s layer", invalid_count, layer_name)
        gdf = gdf.copy()
        gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].map(repair_geometry)
    return gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()


def read_osm_layer(pbf_path: Path, layer: str, config: PipelineConfig, country_code: str) -> gpd.GeoDataFrame:
    """Read one OSM PBF layer through GDAL/pyogrio and normalize its CRS."""

    columns = [
        "highway",
        "place",
        "landuse",
        "building",
        "waterway",
        "water",
        "natural",
    ]
    available = pyogrio.read_info(pbf_path, layer=layer).get("fields", [])
    read_columns = [column for column in columns if column in available]
    gdf = pyogrio.read_dataframe(pbf_path, layer=layer, columns=read_columns)
    if gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=config.working_crs)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=config.working_crs)
    if gdf.crs is None:
        gdf = gdf.set_crs(config.wgs84_crs)
    gdf = gdf.to_crs(config.working_crs)
    gdf["country_code"] = country_code
    return gdf


def concat_geodataframes(frames: list[gpd.GeoDataFrame], crs: str) -> gpd.GeoDataFrame:
    """Concatenate non-empty GeoDataFrames while preserving an empty fallback."""

    non_empty = [frame for frame in frames if frame is not None and not frame.empty]
    if not non_empty:
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    combined = pd.concat(non_empty, ignore_index=True)
    return gpd.GeoDataFrame(combined, geometry="geometry", crs=crs)


def normalize_tag_value(value: Any) -> str | None:
    """Normalize OSM tag values that may arrive as scalar, list, or null."""

    if isinstance(value, (list, tuple, set)):
        cleaned = [str(item).strip().lower() for item in value if item is not None and str(item).strip()]
        return cleaned[0] if cleaned else None
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().lower()
    if not text or text == "nan":
        return None
    if ";" in text:
        return text.split(";", 1)[0]
    return text


def download_protected_areas(
    config: PipelineConfig,
    study_boundary_3035: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame | None:
    """Download/query European protected areas for the study extent."""

    if not config.include_protected_areas:
        return None
    arcgis_layer_url = os.getenv(
        "PROTECTED_AREAS_ARCGIS_URL",
        "https://bio.discomap.eea.europa.eu/arcgis/rest/services/ProtectedSites/NatDAv23_Dyna_LAEA/MapServer/4",
    )
    protected_dir = config.raw_cache_dir / "protected_areas"
    protected_dir.mkdir(parents=True, exist_ok=True)
    cache_version = "custom"
    if "NatDAv23" in arcgis_layer_url:
        cache_version = "v23"
    elif "NatDAv22" in arcgis_layer_url:
        cache_version = "v22"
    cached = config.processed_cache_dir / f"protected_areas_natda_{cache_version}_3035.parquet"
    if cached.exists():
        LOGGER.info("Using cached protected-area layer: %s", cached)
        return gpd.read_parquet(cached)
    try:
        gdf = query_protected_areas_arcgis(config, arcgis_layer_url, study_boundary_3035)
        if not gdf.empty:
            cached.parent.mkdir(parents=True, exist_ok=True)
            gdf.to_parquet(cached, index=False)
            LOGGER.info("Cached protected-area layer with %s features: %s", len(gdf), cached)
            return gdf
    except Exception as exc:
        LOGGER.warning("Protected-area ArcGIS query failed: %s", exc)

    url = os.getenv("PROTECTED_AREAS_URL")
    if not url:
        LOGGER.warning("Protected-area layer skipped: ArcGIS query failed and PROTECTED_AREAS_URL is not set")
        return None
    try:
        zip_path = download_file(url, protected_dir / "protected_areas.zip", config)
        validate_downloaded_archive(zip_path)
        extract_dir = extract_zip(zip_path, protected_dir / "protected_areas")
        vector = find_first(extract_dir, (".gpkg", ".shp", ".sqlite"))
        if not vector:
            LOGGER.warning("No protected-area vector found in %s", zip_path)
            return None
        gdf = gpd.read_file(vector).to_crs(config.working_crs)
        gdf = clean_protected_area_geometries(gdf)
        if not gdf.empty:
            gdf.to_parquet(cached, index=False)
        return gdf
    except Exception as exc:
        LOGGER.warning("Protected-area layer skipped: %s", exc)
        return None


def query_protected_areas_arcgis(
    config: PipelineConfig,
    layer_url: str,
    study_boundary_3035: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Query EEA NatDA polygons from ArcGIS REST in EPSG:3035."""

    metadata = arcgis_get_json(layer_url, {"f": "json"}, config)
    object_id_field = metadata.get("objectIdField") or "OBJECTID"
    minx, miny, maxx, maxy = study_boundary_3035.total_bounds
    pad = max(max(config.radii_m, default=0), config.grid_resolution_m) + 50_000
    envelope = f"{minx - pad},{miny - pad},{maxx + pad},{maxy + pad}"
    query_url = f"{layer_url.rstrip('/')}/query"
    base_params = {
        "where": "1=1",
        "geometry": envelope,
        "geometryType": "esriGeometryEnvelope",
        "inSR": "3035",
        "outSR": "3035",
        "spatialRel": "esriSpatialRelIntersects",
    }
    count_payload = arcgis_get_json(query_url, dict(base_params, f="json", returnCountOnly="true"), config)
    feature_count = int(count_payload.get("count", 0))
    if feature_count <= 0:
        return gpd.GeoDataFrame(geometry=[], crs=config.working_crs)

    LOGGER.info("Querying %s protected-area polygons from EEA NatDA ArcGIS", feature_count)
    page_size = int(metadata.get("maxRecordCount") or 2000)
    frames: list[gpd.GeoDataFrame] = []
    for offset in tqdm(range(0, feature_count, page_size), desc="Protected area ArcGIS pages"):
        params = dict(
            base_params,
            f="geojson",
            outFields=object_id_field,
            returnGeometry="true",
            orderByFields=object_id_field,
            resultOffset=offset,
            resultRecordCount=page_size,
        )
        payload = arcgis_get_json(query_url, params, config)
        features = payload.get("features", [])
        if not features:
            continue
        frame = gpd.GeoDataFrame.from_features(features, crs=config.working_crs)
        if not frame.empty:
            frames.append(frame)

    if not frames:
        return gpd.GeoDataFrame(geometry=[], crs=config.working_crs)
    gdf = pd.concat(frames, ignore_index=True)
    gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=config.working_crs)
    return clean_protected_area_geometries(gdf)


def clean_protected_area_geometries(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Keep valid non-empty polygonal protected-area geometries."""

    if gdf.empty:
        return gdf
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if gdf.empty:
        return gdf
    invalid = ~gdf.geometry.is_valid
    if invalid.any():
        LOGGER.info("Repairing %s invalid protected-area geometries", int(invalid.sum()))
        gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].map(repair_geometry)
    polygonal = gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    gdf = gdf[polygonal & gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    return gdf[["geometry"]]


def download_soils(config: PipelineConfig, study_boundary_3035: gpd.GeoDataFrame) -> dict[str, Path]:
    """Download/crop SoilGrids rasters for interpretable soil texture variables."""

    if not config.include_soils:
        return {}
    soil_dir = config.processed_cache_dir / "soilgrids"
    soil_dir.mkdir(parents=True, exist_ok=True)
    soilgrids = {
        "soil_clay_pct": "https://files.isric.org/soilgrids/latest/data/clay/clay_0-5cm_mean.vrt",
        "soil_sand_pct": "https://files.isric.org/soilgrids/latest/data/sand/sand_0-5cm_mean.vrt",
        "soil_silt_pct": "https://files.isric.org/soilgrids/latest/data/silt/silt_0-5cm_mean.vrt",
        "soil_awc": "https://files.isric.org/soilgrids/latest/data/awc/awc_0-5cm_mean.vrt",
        "soil_ph_h2o": "https://files.isric.org/soilgrids/latest/data/phh2o/phh2o_0-5cm_mean.vrt",
        "soil_organic_carbon": "https://files.isric.org/soilgrids/latest/data/soc/soc_0-5cm_mean.vrt",
        "soil_bulk_density": "https://files.isric.org/soilgrids/latest/data/bdod/bdod_0-5cm_mean.vrt",
        "soil_coarse_fragments": "https://files.isric.org/soilgrids/latest/data/cfvo/cfvo_0-5cm_mean.vrt",
        "soil_cec": "https://files.isric.org/soilgrids/latest/data/cec/cec_0-5cm_mean.vrt",
        "soil_nitrogen": "https://files.isric.org/soilgrids/latest/data/nitrogen/nitrogen_0-5cm_mean.vrt",
        "soil_soc_density": "https://files.isric.org/soilgrids/latest/data/ocd/ocd_0-5cm_mean.vrt",
        "soil_soc_stock": "https://files.isric.org/soilgrids/latest/data/ocs/ocs_0-30cm_mean.vrt",
    }
    minx, miny, maxx, maxy = study_boundary_3035.to_crs(config.wgs84_crs).total_bounds
    outputs = {}
    for feature_name, url in soilgrids.items():
        out_path = soil_dir / f"{feature_name}_3035.tif"
        if out_path.exists():
            outputs[feature_name] = out_path
            continue
        try:
            with rasterio.open(url) as src:
                src_bounds = transform_bounds(config.wgs84_crs, src.crs, minx, miny, maxx, maxy, densify_pts=21)
                data, transform = raster_merge([src], bounds=src_bounds)
                tmp = soil_dir / f"{feature_name}_native.tif"
                meta = src.meta.copy()
                meta.update(
                    driver="GTiff",
                    height=data.shape[1],
                    width=data.shape[2],
                    transform=transform,
                    compress="deflate",
                )
                with rasterio.open(tmp, "w", **meta) as dst:
                    dst.write(data)
            reproject_raster(
                tmp,
                out_path,
                config.working_crs,
                resolution=250,
                resampling=Resampling.bilinear,
            )
            outputs[feature_name] = out_path
        except Exception as exc:
            LOGGER.warning("SoilGrids layer %s skipped: %s", feature_name, exc)
    return outputs


def build_country_grid(
    config: PipelineConfig,
    admin_layers: dict[str, gpd.GeoDataFrame],
    country_codes: Iterable[str],
    *,
    cache_name: str,
    desc: str,
) -> gpd.GeoDataFrame:
    """Build 500 m-style grid-cell polygons inside the requested countries."""

    country_codes = tuple(country_codes)
    cache_path = config.processed_cache_dir / f"{cache_name}_{config.grid_resolution_m}m.parquet"
    if cache_path.exists():
        LOGGER.info("Using cached %s grid: %s", desc, cache_path)
        return gpd.read_parquet(cache_path)

    nuts0 = admin_layers["nuts0"]
    res = config.grid_resolution_m
    records = []

    for country_code in country_codes:
        country = nuts0[nuts0["NUTS_ID"].eq(country_code)].copy()
        if country.empty:
            raise RuntimeError(f"{country_code} boundary was not found in the NUTS0 layer")
        boundary = unary_union(country.geometry)
        minx, miny, maxx, maxy = country.total_bounds
        xs = np.arange(math.floor(minx / res) * res, math.ceil(maxx / res) * res, res)
        ys = np.arange(math.floor(miny / res) * res, math.ceil(maxy / res) * res, res)
        cell_index = 0
        for x in tqdm(xs, desc=f"{country_code} grid columns"):
            for y in ys:
                geom = box(x, y, x + res, y + res)
                centroid = geom.centroid
                if boundary.contains(centroid):
                    cell_index += 1
                    records.append(
                        {
                            "cell_id": f"{country_code}_{res}m_{cell_index:08d}",
                            "country_code": country_code,
                            "x_3035": centroid.x,
                            "y_3035": centroid.y,
                            "geometry": geom,
                        }
                    )
        LOGGER.info("Built %s %sm grid cells for %s", cell_index, res, country_code)

    grid = gpd.GeoDataFrame(records, geometry="geometry", crs=config.working_crs)
    grid.to_parquet(cache_path)
    LOGGER.info("Built %s grid with %s cells", desc, len(grid))
    return grid


def build_slovakia_grid(config: PipelineConfig, admin_layers: dict[str, gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
    """Build unlabeled candidate grid-cell polygons inside Slovakia."""

    return build_country_grid(
        config,
        admin_layers,
        ("SK",),
        cache_name="slovakia_grid",
        desc="Slovakia candidate",
    )


def build_training_grid(config: PipelineConfig, admin_layers: dict[str, gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
    """Build full training-country grid cells for HU/AT/HR/SI."""

    return build_country_grid(
        config,
        admin_layers,
        TRAINING_COUNTRY_FILES.keys(),
        cache_name="training_grid",
        desc="training-country",
    )


def prepare_training_grid(
    config: PipelineConfig,
    admin_layers: dict[str, gpd.GeoDataFrame],
    herds: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Build full training grid and attach grid-cell herd-type labels."""

    grid = build_training_grid(config, admin_layers)
    label_table = build_grid_herd_labels(herds, config)
    grid = append_missing_labeled_grid_cells(grid, label_table, config)
    result = add_grid_origin_columns(grid, config)
    result = result.merge(
        label_table,
        on=["country_code", "cell_x0", "cell_y0"],
        how="left",
    )
    result["herd_type_label"] = result["herd_type_label"].fillna(NEGATIVE_HERD_LABEL)
    result["herd_size"] = pd.to_numeric(result["herd_size"], errors="coerce").fillna(0)
    result["herd_long"] = pd.to_numeric(result["herd_long"], errors="coerce")
    result["herd_lat"] = pd.to_numeric(result["herd_lat"], errors="coerce")
    result = result.drop(columns=["cell_x0", "cell_y0"])
    positives = int(result["herd_type_label"].ne(NEGATIVE_HERD_LABEL).sum())
    LOGGER.info(
        "Prepared training grid with %s cells, %s positive labeled cells, and %s negative cells",
        len(result),
        positives,
        len(result) - positives,
    )
    return gpd.GeoDataFrame(result, geometry="geometry", crs=config.working_crs)


def append_missing_labeled_grid_cells(
    grid: gpd.GeoDataFrame,
    label_table: pd.DataFrame,
    config: PipelineConfig,
) -> gpd.GeoDataFrame:
    """Ensure every positive herd-label cell exists in the training grid."""

    if label_table.empty:
        return grid

    keys = ["country_code", "cell_x0", "cell_y0"]
    grid_with_origin = add_grid_origin_columns(grid, config)
    missing = label_table[keys].drop_duplicates().merge(
        grid_with_origin[keys],
        on=keys,
        how="left",
        indicator=True,
    )
    missing = missing[missing["_merge"].eq("left_only")].drop(columns="_merge")
    if missing.empty:
        return grid

    res = config.grid_resolution_m
    records = []
    for i, row in enumerate(missing.itertuples(index=False), start=1):
        x0 = int(row.cell_x0)
        y0 = int(row.cell_y0)
        geom = box(x0, y0, x0 + res, y0 + res)
        centroid = geom.centroid
        records.append(
            {
                "cell_id": f"{row.country_code}_{res}m_labeled_{i:08d}",
                "country_code": row.country_code,
                "x_3035": centroid.x,
                "y_3035": centroid.y,
                "geometry": geom,
            }
        )

    LOGGER.warning(
        "Added %s positive herd-label cells that were outside the centroid-in-boundary training grid",
        len(records),
    )
    extras = gpd.GeoDataFrame(records, geometry="geometry", crs=config.working_crs)
    return gpd.GeoDataFrame(pd.concat([grid, extras], ignore_index=True), geometry="geometry", crs=config.working_crs)


def add_grid_origin_columns(grid: gpd.GeoDataFrame, config: PipelineConfig) -> gpd.GeoDataFrame:
    """Add lower-left grid origin columns derived from stored grid-cell centroids."""

    result = grid.copy()
    res = config.grid_resolution_m
    result["cell_x0"] = np.floor((result["x_3035"] - res / 2) / res).astype("int64") * res
    result["cell_y0"] = np.floor((result["y_3035"] - res / 2) / res).astype("int64") * res
    return result


def build_grid_herd_labels(herds: gpd.GeoDataFrame, config: PipelineConfig) -> pd.DataFrame:
    """Create one herd-type label per grid cell using the configured rule."""

    required = {"country_code", "herd_type_name", "herd_size", "herd_long", "herd_lat", "x_3035", "y_3035"}
    missing = required - set(herds.columns)
    if missing:
        raise ValueError(f"Herd records are missing columns needed for grid labels: {sorted(missing)}")

    labeled_herds = herds[
        herds["herd_type_name"].notna()
        & ~herds["herd_type_name"].isin(EXCLUDED_HERD_TYPE_LABELS)
        & pd.to_numeric(herds["herd_size"], errors="coerce").notna()
    ].copy()
    if labeled_herds.empty:
        return pd.DataFrame(columns=["country_code", "cell_x0", "cell_y0", "herd_type_label", "herd_size", "herd_long", "herd_lat"])

    res = config.grid_resolution_m
    labeled_herds["herd_size"] = pd.to_numeric(labeled_herds["herd_size"], errors="coerce").fillna(0)
    labeled_herds["cell_x0"] = np.floor(labeled_herds["x_3035"] / res).astype("int64") * res
    labeled_herds["cell_y0"] = np.floor(labeled_herds["y_3035"] / res).astype("int64") * res
    keys = ["country_code", "cell_x0", "cell_y0"]

    cell_totals = labeled_herds.groupby(keys).agg(
        herd_size=("herd_size", "sum"),
        herd_count=("herd_size", "size"),
    )
    weighted = labeled_herds.assign(
        weighted_long=labeled_herds["herd_long"] * labeled_herds["herd_size"],
        weighted_lat=labeled_herds["herd_lat"] * labeled_herds["herd_size"],
    ).groupby(keys).agg(
        weighted_long=("weighted_long", "sum"),
        weighted_lat=("weighted_lat", "sum"),
        mean_long=("herd_long", "mean"),
        mean_lat=("herd_lat", "mean"),
    )
    cell_totals = cell_totals.join(weighted)
    positive_mass = cell_totals["herd_size"] > 0
    cell_totals["herd_long"] = np.where(
        positive_mass,
        cell_totals["weighted_long"] / cell_totals["herd_size"],
        cell_totals["mean_long"],
    )
    cell_totals["herd_lat"] = np.where(
        positive_mass,
        cell_totals["weighted_lat"] / cell_totals["herd_size"],
        cell_totals["mean_lat"],
    )

    type_totals = labeled_herds.groupby(keys + ["herd_type_name"]).agg(
        type_herd_size=("herd_size", "sum"),
        type_count=("herd_size", "size"),
    ).reset_index()
    type_totals = type_totals.merge(
        cell_totals[["herd_size", "herd_count"]].reset_index(),
        on=keys,
        how="left",
    )
    type_totals["type_share"] = np.where(
        type_totals["herd_size"] > 0,
        type_totals["type_herd_size"] / type_totals["herd_size"],
        0,
    )
    sorted_types = type_totals.sort_values(
        keys + ["type_herd_size", "type_count", "herd_type_name"],
        ascending=[True, True, True, False, False, True],
    )
    dominant = sorted_types.drop_duplicates(keys, keep="first").copy()
    top_two = sorted_types.groupby(keys).head(2).copy()

    dominant_lookup = dominant.set_index(keys)
    top_two_lookup = {
        key: group["herd_type_name"].tolist()
        for key, group in top_two.groupby(keys, sort=False)
    }
    rows = []
    for key, row in cell_totals.iterrows():
        if key not in dominant_lookup.index:
            continue
        dominant_row = dominant_lookup.loc[key]
        if isinstance(dominant_row, pd.DataFrame):
            dominant_row = dominant_row.iloc[0]
        herd_type_label: str | None = None
        if float(dominant_row["type_share"]) >= HERD_TYPE_DOMINANCE_THRESHOLD:
            herd_type_label = str(dominant_row["herd_type_name"])
        else:
            top_types = top_two_lookup.get(key, [])
            mixture = canonical_herd_type_mixture(top_types)
            if mixture in ALLOWED_HERD_TYPE_MIXTURES:
                herd_type_label = mixture_label(mixture)
        if herd_type_label is None:
            continue
        country_code, cell_x0, cell_y0 = key
        rows.append(
            {
                "country_code": country_code,
                "cell_x0": int(cell_x0),
                "cell_y0": int(cell_y0),
                "herd_type_label": herd_type_label,
                "herd_size": float(row["herd_size"]),
                "herd_long": float(row["herd_long"]),
                "herd_lat": float(row["herd_lat"]),
            }
        )

    label_table = pd.DataFrame(rows)
    LOGGER.info(
        "Created %s positive grid labels from %s non-backyard herd rows",
        len(label_table),
        len(labeled_herds),
    )
    return label_table


def canonical_herd_type_mixture(herd_types: Iterable[str]) -> tuple[str, ...]:
    """Return a stable two-type mixture key."""

    return tuple(sorted(str(value) for value in herd_types if pd.notna(value))[:2])


def mixture_label(mixture: tuple[str, ...]) -> str:
    """Format an allowed herd-type mixture label."""

    return "mixture:" + " + ".join(mixture)


def as_point_geometry(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return a point geometry GeoDataFrame using centroids for non-point inputs."""

    points = gdf.copy()
    if not all(points.geometry.geom_type.isin(["Point", "MultiPoint"])):
        points["geometry"] = points.geometry.centroid
    return points


def add_admin_features(points: gpd.GeoDataFrame, admin_layers: dict[str, gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
    """Spatially join NUTS2, NUTS3, and LAU identifiers."""

    result = points.copy()
    joins = [
        ("nuts2", "NUTS_ID", "nuts2_id"),
        ("nuts3", "NUTS_ID", "nuts3_id"),
        ("lau", "LAU_ID", "lau_id"),
    ]
    for layer_name, source_col, target_col in joins:
        layer = admin_layers[layer_name]
        id_col = source_col if source_col in layer.columns else next((col for col in layer.columns if col.endswith("_ID")), None)
        if not id_col:
            LOGGER.warning("Skipping %s admin feature because no ID column was found", layer_name)
            result[target_col] = pd.NA
            continue
        join_layer = layer[[id_col, "geometry"]].rename(columns={id_col: target_col})
        result = gpd.sjoin(result, join_layer, how="left", predicate="within")
        result = result.drop(columns=[col for col in ("index_right",) if col in result.columns])
    return result


def sample_raster_at_points(points: gpd.GeoDataFrame, raster_path: Path, feature_name: str) -> pd.Series:
    """Sample a single-band raster at point coordinates."""

    with rasterio.open(raster_path) as src:
        point_src = points.to_crs(src.crs) if not same_crs(points.crs, src.crs) else points
        coords = [(geom.x, geom.y) for geom in point_src.geometry]
        values = [val[0] if len(val) else np.nan for val in src.sample(coords)]
        nodata = src.nodata
    series = pd.Series(values, index=points.index, name=feature_name, dtype="float64")
    if nodata is not None:
        series = series.mask(series == nodata)
    return series


def add_landcover_features(points: gpd.GeoDataFrame, config: PipelineConfig, landcover_path: Path | None) -> gpd.GeoDataFrame:
    """Extract CLC point class, class group, proportions, and entropy."""

    if landcover_path is None:
        return points
    lc_3035 = config.processed_cache_dir / "clc2018_3035.tif"
    with rasterio.open(landcover_path) as src:
        if same_crs(src.crs, config.working_crs):
            lc_3035 = landcover_path
        else:
            lc_3035 = reproject_raster(landcover_path, lc_3035, config.working_crs, resampling=Resampling.nearest)
    with rasterio.open(lc_3035) as src:
        lc_nodata = src.nodata

    result = points.copy()
    value_to_code = load_clc_value_map(landcover_path)
    raster_values = sample_raster_at_points(result, lc_3035, "clc_raster_value").round().astype("Int64")
    result["clc_raster_value"] = raster_values
    result["clc_code"] = raster_values.map(lambda value: map_clc_raster_value(value, value_to_code)).astype("Int64")
    reverse_groups = {code: group for group, codes_set in CLC_GROUPS.items() for code in codes_set}
    result["clc_group"] = result["clc_code"].map(reverse_groups).fillna("other")

    for radius in config.radii_m:
        LOGGER.info("Computing CLC proportions for %sm", radius)
        buffers = as_point_geometry(result).geometry.buffer(radius)
        categorical_stats = landcover_categorical_counts(buffers, lc_3035, lc_nodata)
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
                row[f"pct_{group_name}_{radius}m"] = pct
                if total and group_count:
                    probs.append(pct)
            row[f"landcover_entropy_{radius}m"] = float(-sum(p * math.log(p) for p in probs)) if probs else np.nan
            rows.append(row)
        result = pd.concat([result, pd.DataFrame(rows, index=result.index)], axis=1)
    return gpd.GeoDataFrame(result, geometry="geometry", crs=points.crs)


def landcover_categorical_counts(
    geometries: gpd.GeoSeries,
    raster_path: Path,
    nodata: float | int | None,
) -> list[dict[int, int]]:
    """Count categorical raster values inside each geometry using rasterio windows."""

    counts_by_geometry: list[dict[int, int]] = []
    with rasterio.open(raster_path) as src:
        raster_window = Window(0, 0, src.width, src.height)
        for geom in tqdm(geometries, desc="CLC categorical windows"):
            if geom is None or geom.is_empty:
                counts_by_geometry.append({})
                continue
            try:
                window = from_bounds(*geom.bounds, transform=src.transform)
                window = window.round_offsets().round_lengths()
                window = intersect_windows(window, raster_window)
            except Exception:
                counts_by_geometry.append({})
                continue
            if window.width <= 0 or window.height <= 0:
                counts_by_geometry.append({})
                continue
            data = src.read(1, window=window, masked=False)
            if data.size == 0:
                counts_by_geometry.append({})
                continue
            transform = src.window_transform(window)
            outside = geometry_mask(
                [mapping(geom)],
                out_shape=data.shape,
                transform=transform,
                invert=True,
                all_touched=True,
            )
            valid = outside
            if nodata is not None:
                valid = valid & (data != nodata)
            values = data[valid]
            if values.size == 0:
                counts_by_geometry.append({})
                continue
            unique, counts = np.unique(values, return_counts=True)
            counts_by_geometry.append({int(value): int(count) for value, count in zip(unique, counts)})
    return counts_by_geometry


def intersect_windows(window: Window, bounds: Window) -> Window:
    """Clip a rasterio window to raster bounds."""

    col_start = max(int(window.col_off), int(bounds.col_off))
    row_start = max(int(window.row_off), int(bounds.row_off))
    col_stop = min(int(window.col_off + window.width), int(bounds.col_off + bounds.width))
    row_stop = min(int(window.row_off + window.height), int(bounds.row_off + bounds.height))
    return Window(col_start, row_start, max(0, col_stop - col_start), max(0, row_stop - row_start))


def load_clc_value_map(raster_path: Path) -> dict[int, int]:
    """Load CLC raster Value -> CODE_18 mapping from the sidecar VAT DBF when present."""

    candidates = [
        Path(str(raster_path) + ".vat.dbf"),
        raster_path.with_suffix(raster_path.suffix + ".vat.dbf"),
        raster_path.with_name(raster_path.name + ".vat.dbf"),
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        vat = gpd.read_file(candidate)
        if {"Value", "CODE_18"}.issubset(vat.columns):
            mapping = {
                int(row["Value"]): int(row["CODE_18"])
                for _, row in vat[["Value", "CODE_18"]].dropna().iterrows()
            }
            LOGGER.info("Loaded CLC raster value map from %s", candidate)
            return mapping
    LOGGER.warning("No CLC VAT DBF found for %s; assuming raster values are already CODE_18 classes", raster_path)
    return {}


def map_clc_raster_value(value: Any, value_to_code: dict[int, int]) -> Any:
    """Map a raw raster category value to the standard CLC CODE_18 class."""

    if pd.isna(value):
        return pd.NA
    raw = int(value)
    if raw in value_to_code:
        return value_to_code[raw]
    if raw in CLC_ALL_CODES:
        return raw
    if raw in (0, 999, -128):
        return pd.NA
    return raw


def add_raster_stats(
    points: gpd.GeoDataFrame,
    config: PipelineConfig,
    raster_path: Path,
    prefix: str,
    *,
    stats: tuple[str, ...] = ("mean",),
) -> gpd.GeoDataFrame:
    """Add point samples and neighborhood raster summaries."""

    result = points.copy()
    result[prefix] = sample_raster_at_points(as_point_geometry(result), raster_path, prefix)
    for radius in config.radii_m:
        buffers = as_point_geometry(result).geometry.buffer(radius)
        zs = raster_zonal_stats(
            buffers,
            raster_path,
            stats=stats,
            all_touched=True,
            desc=f"{prefix} raster stats {radius}m",
        )
        stat_df = pd.DataFrame(zs, index=result.index)
        for stat in stats:
            if stat in stat_df.columns:
                result[f"{prefix}_{stat}_{radius}m"] = stat_df[stat]
    return gpd.GeoDataFrame(result, geometry="geometry", crs=points.crs)


def add_relief_features(points: gpd.GeoDataFrame, config: PipelineConfig, dem_path: Path) -> gpd.GeoDataFrame:
    """Add relief and topographic-position proxies from DEM neighborhood stats."""

    result = points.copy()
    if "elev_mean" not in result.columns:
        result["elev_mean"] = sample_raster_at_points(as_point_geometry(result), dem_path, "elev_mean")
    for radius in config.radii_m:
        buffers = as_point_geometry(result).geometry.buffer(radius)
        zs = raster_zonal_stats(
            buffers,
            dem_path,
            stats=("min", "max", "mean"),
            all_touched=True,
            desc=f"DEM relief stats {radius}m",
        )
        stat_df = pd.DataFrame(zs, index=result.index)
        result[f"relief_{radius}m"] = stat_df["max"] - stat_df["min"]
        result[f"tpi_{radius}m"] = result["elev_mean"] - stat_df["mean"]
    return gpd.GeoDataFrame(result, geometry="geometry", crs=points.crs)


def raster_zonal_stats(
    geometries: gpd.GeoSeries,
    raster_path: Path,
    *,
    stats: tuple[str, ...],
    all_touched: bool,
    desc: str,
) -> list[dict[str, float | None]]:
    """Compute simple raster zonal stats with rasterio windows.

    This avoids a rasterstats/GDAL compatibility failure that returned all-null
    terrain neighborhoods on some local GDAL builds.
    """

    results: list[dict[str, float | None]] = []
    with rasterio.open(raster_path) as src:
        raster_window = Window(0, 0, src.width, src.height)
        nodata = src.nodata
        for geom in tqdm(geometries, desc=desc):
            empty = {stat: None for stat in stats}
            if geom is None or geom.is_empty:
                results.append(empty)
                continue
            try:
                window = from_bounds(*geom.bounds, transform=src.transform)
                window = window.round_offsets().round_lengths()
                window = intersect_windows(window, raster_window)
            except Exception:
                results.append(empty)
                continue
            if window.width <= 0 or window.height <= 0:
                results.append(empty)
                continue
            data = src.read(1, window=window, masked=False).astype("float64")
            if data.size == 0:
                results.append(empty)
                continue
            transform = src.window_transform(window)
            inside = geometry_mask(
                [mapping(geom)],
                out_shape=data.shape,
                transform=transform,
                invert=True,
                all_touched=all_touched,
            )
            valid = inside & np.isfinite(data)
            if nodata is not None:
                valid = valid & (data != nodata)
            values = data[valid]
            if values.size == 0:
                results.append(empty)
                continue

            row: dict[str, float | None] = {}
            for stat in stats:
                if stat == "mean":
                    row[stat] = float(np.mean(values))
                elif stat == "min":
                    row[stat] = float(np.min(values))
                elif stat == "max":
                    row[stat] = float(np.max(values))
                elif stat == "sum":
                    row[stat] = float(np.sum(values))
                else:
                    raise ValueError(f"Unsupported raster zonal stat: {stat}")
            results.append(row)
    return results


def read_population_layer(
    population_path: Path,
    config: PipelineConfig,
    study_boundary_3035: gpd.GeoDataFrame | None = None,
) -> tuple[str, Path | gpd.GeoDataFrame, str | None]:
    """Load the population source as a raster path or vector layer."""

    suffix = population_path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        with rasterio.open(population_path) as src:
            if same_crs(src.crs, config.working_crs):
                return "raster", population_path, None
        target = config.processed_cache_dir / "population_3035.tif"
        return "raster", reproject_raster(population_path, target, config.working_crs, resampling=Resampling.bilinear), None

    read_bbox = None
    if study_boundary_3035 is not None:
        minx, miny, maxx, maxy = study_boundary_3035.total_bounds
        pad = max(config.radii_m) if config.radii_m else 0
        read_bbox = (minx - pad, miny - pad, maxx + pad, maxy + pad)

    if suffix in {".gpkg", ".shp", ".sqlite"}:
        try:
            gdf = gpd.read_file(population_path, bbox=read_bbox) if read_bbox else gpd.read_file(population_path)
        except Exception:
            gdf = gpd.read_file(population_path)
    else:
        try:
            gdf = gpd.read_parquet(population_path)
        except Exception:
            gdf = pd.read_parquet(population_path)
    if "geometry" not in gdf.columns:
        x_col = next((col for col in gdf.columns if col.upper() in {"X", "X_LLC", "XMIN"}), None)
        y_col = next((col for col in gdf.columns if col.upper() in {"Y", "Y_LLC", "YMIN"}), None)
        if x_col and y_col:
            x = pd.to_numeric(gdf[x_col], errors="coerce") + 500
            y = pd.to_numeric(gdf[y_col], errors="coerce") + 500
            gdf = gpd.GeoDataFrame(gdf, geometry=gpd.points_from_xy(x, y), crs=config.working_crs)
        else:
            raise ValueError(f"Population file has no geometry and no recognizable grid coordinates: {population_path}")
    elif not isinstance(gdf, gpd.GeoDataFrame):
        gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=config.working_crs)
    if gdf.crs is None:
        gdf = gdf.set_crs(config.working_crs)
    gdf = gdf.to_crs(config.working_crs)
    if read_bbox:
        bbox_geom = box(*read_bbox)
        before = len(gdf)
        gdf = gdf[gdf.intersects(bbox_geom)].copy()
        LOGGER.info("Filtered population layer from %s to %s rows for the study extent", before, len(gdf))
    pop_cols = [col for col in gdf.columns if col.upper() in {"TOT_P", "TOT_P_2021", "OBS_VALUE", "T"}]
    if not pop_cols:
        numeric = [col for col in gdf.columns if col != "geometry" and pd.api.types.is_numeric_dtype(gdf[col])]
        if not numeric:
            raise ValueError(f"No population column could be identified in {population_path}")
        pop_col = numeric[0]
        LOGGER.warning("Using %s as population column in %s", pop_col, population_path)
    else:
        pop_col = pop_cols[0]
    gdf[pop_col] = pd.to_numeric(gdf[pop_col], errors="coerce").fillna(0)
    return "vector", gdf[[pop_col, "geometry"]].copy(), pop_col


def add_population_features(
    points: gpd.GeoDataFrame,
    config: PipelineConfig,
    population_source: tuple[str, Path | gpd.GeoDataFrame, str | None],
) -> gpd.GeoDataFrame:
    """Add population value, sums, and density proxies."""

    result = points.copy()
    source_type, source, pop_col = population_source
    if source_type == "raster":
        raster_path = Path(source)
        result["population"] = sample_raster_at_points(as_point_geometry(result), raster_path, "population")
        for radius in config.radii_m:
            buffers = as_point_geometry(result).geometry.buffer(radius)
            zs = raster_zonal_stats(
                buffers,
                raster_path,
                stats=("sum",),
                all_touched=True,
                desc=f"Population raster sums {radius}m",
            )
            sums = pd.DataFrame(zs, index=result.index)["sum"]
            result[f"pop_sum_{radius}m"] = sums
            result[f"pop_density_{radius}m"] = sums / (math.pi * radius * radius / 1_000_000)
        return gpd.GeoDataFrame(result, geometry="geometry", crs=points.crs)

    pop_gdf = source
    assert isinstance(pop_gdf, gpd.GeoDataFrame)
    assert pop_col is not None
    result["population"] = 0.0
    centroids = as_point_geometry(result)
    joined = gpd.sjoin(centroids, pop_gdf[[pop_col, "geometry"]], how="left", predicate="within")
    if pop_col in joined.columns:
        population = joined.groupby(joined.index)[pop_col].first().reindex(result.index).fillna(0)
        result["population"] = population.values

    sindex = pop_gdf.sindex
    for radius in config.radii_m:
        def compute(geom: Any) -> float:
            buf = geom.buffer(radius)
            idx = list(sindex.query(buf, predicate="intersects"))
            if not idx:
                return 0.0
            candidates = pop_gdf.iloc[idx]
            return float(candidates.loc[candidates.intersects(buf), pop_col].sum())

        sums = parallel_map_ordered(
            list(centroids.geometry),
            compute,
            total=len(centroids),
            desc=f"Population sums {radius}m",
            config=config,
        )
        result[f"pop_sum_{radius}m"] = sums
        result[f"pop_density_{radius}m"] = np.array(sums) / (math.pi * radius * radius / 1_000_000)
    return gpd.GeoDataFrame(result, geometry="geometry", crs=points.crs)


def nearest_distance(points: gpd.GeoDataFrame, target: gpd.GeoDataFrame, column_name: str) -> pd.Series:
    """Compute distance to nearest target geometry in projected metres."""

    if target is None or target.empty:
        return pd.Series(np.nan, index=points.index, name=column_name)
    left = as_point_geometry(points)[["geometry"]].copy()
    right = target[["geometry"]].copy()
    joined = gpd.sjoin_nearest(left, right, how="left", distance_col=column_name)
    distances = joined.groupby(joined.index)[column_name].min()
    return distances.reindex(points.index)


def line_density(points: gpd.GeoDataFrame, lines: gpd.GeoDataFrame, radius: int, config: PipelineConfig) -> pd.Series:
    """Compute line length per square kilometre inside each point buffer."""

    if lines is None or lines.empty:
        return pd.Series(np.nan, index=points.index)
    line_sindex = lines.sindex
    centroids = as_point_geometry(points)
    area_km2 = math.pi * radius * radius / 1_000_000

    def compute(geom: Any) -> float:
        buf = geom.buffer(radius)
        idx = list(line_sindex.query(buf, predicate="intersects"))
        if not idx:
            return 0.0
        try:
            length_m = float(lines.geometry.iloc[idx].intersection(buf).length.sum())
        except GEOSException:
            fixed_buf = repair_geometry(buf)
            length_m = sum(safe_intersection_measure(geom, fixed_buf, measure="length") for geom in lines.geometry.iloc[idx])
        return length_m / area_km2

    values = parallel_map_ordered(
        list(centroids.geometry),
        compute,
        total=len(centroids),
        desc=f"Line density {radius}m",
        config=config,
    )
    return pd.Series(values, index=points.index)


def polygon_share(points: gpd.GeoDataFrame, polygons: gpd.GeoDataFrame, radius: int, config: PipelineConfig) -> pd.Series:
    """Compute polygon coverage share inside each point buffer."""

    if polygons is None or polygons.empty:
        return pd.Series(np.nan, index=points.index)
    polygon_sindex = polygons.sindex
    centroids = as_point_geometry(points)
    area = math.pi * radius * radius

    def compute(geom: Any) -> float:
        buf = geom.buffer(radius)
        idx = list(polygon_sindex.query(buf, predicate="intersects"))
        if not idx:
            return 0.0
        candidates = polygons.geometry.iloc[idx]
        try:
            intersect_area = float(candidates.intersection(buf).area.sum())
        except GEOSException:
            fixed_buf = repair_geometry(buf)
            intersect_area = sum(safe_intersection_measure(geom, fixed_buf, measure="area") for geom in candidates)
        return min(intersect_area / area, 1.0)

    values = parallel_map_ordered(
        list(centroids.geometry),
        compute,
        total=len(centroids),
        desc=f"Polygon share {radius}m",
        config=config,
    )
    return pd.Series(values, index=points.index)


def safe_intersection_measure(geom: Any, other: Any, *, measure: str) -> float:
    """Return intersection area/length while repairing invalid geometries on demand."""

    try:
        intersection = geom.intersection(other)
    except GEOSException:
        try:
            intersection = repair_geometry(geom).intersection(repair_geometry(other))
        except Exception:
            return 0.0
    return float(getattr(intersection, measure))


def add_osm_features(points: gpd.GeoDataFrame, config: PipelineConfig, osm_layers: dict[str, gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
    """Add OSM-derived road, settlement, built-up, and hydrology features."""

    result = points.copy()
    roads = osm_layers.get("roads", gpd.GeoDataFrame(geometry=[], crs=config.working_crs))
    roads = roads.copy()
    roads["highway_norm"] = roads["highway"].map(normalize_tag_value) if "highway" in roads.columns else None
    major_roads = roads[roads["highway_norm"].isin(OSM_MAJOR_ROAD_VALUES)].copy()
    local_roads = roads[roads["highway_norm"].isin(OSM_LOCAL_ROAD_VALUES)].copy()
    waterways = osm_layers.get("waterways", gpd.GeoDataFrame(geometry=[], crs=config.working_crs))
    waterbodies = osm_layers.get("waterbodies", gpd.GeoDataFrame(geometry=[], crs=config.working_crs))
    settlements = osm_layers.get("settlements", gpd.GeoDataFrame(geometry=[], crs=config.working_crs))
    builtup = osm_layers.get("builtup", gpd.GeoDataFrame(geometry=[], crs=config.working_crs))

    result["dist_road_m"] = nearest_distance(result, roads, "dist_road_m")
    result["dist_major_road_m"] = nearest_distance(result, major_roads, "dist_major_road_m")
    result["dist_local_road_m"] = nearest_distance(result, local_roads, "dist_local_road_m")
    result["dist_village_m"] = nearest_distance(result, settlements, "dist_village_m")
    result["dist_stream_m"] = nearest_distance(result, waterways, "dist_stream_m")
    result["dist_lake_reservoir_m"] = nearest_distance(result, waterbodies, "dist_lake_reservoir_m")

    major_rivers = waterways
    if "waterway" in major_rivers.columns:
        major_rivers = major_rivers[major_rivers["waterway"].isin(["river", "canal"])].copy()
    result["dist_major_river_m"] = nearest_distance(result, major_rivers, "dist_major_river_m")

    if "highway_norm" in roads.columns and not roads.empty:
        nearest = gpd.sjoin_nearest(as_point_geometry(result)[["geometry"]], roads[["highway_norm", "geometry"]], how="left")
        result["nearest_road_class"] = nearest.groupby(nearest.index)["highway_norm"].first().reindex(result.index).values

    for radius in config.radii_m:
        result[f"road_density_{radius}m"] = line_density(result, roads, radius, config)
        result[f"major_road_density_{radius}m"] = line_density(result, major_roads, radius, config)
        result[f"local_road_density_{radius}m"] = line_density(result, local_roads, radius, config)
        result[f"drainage_density_{radius}m"] = line_density(result, waterways, radius, config)
        result[f"builtup_pct_{radius}m"] = polygon_share(result, builtup, radius, config)
    return gpd.GeoDataFrame(result, geometry="geometry", crs=points.crs)


def add_protected_area_features(points: gpd.GeoDataFrame, protected_areas: gpd.GeoDataFrame | None) -> gpd.GeoDataFrame:
    """Add protected-area membership and boundary distance features."""

    result = points.copy()
    if protected_areas is None or protected_areas.empty:
        result["inside_protected_area"] = pd.NA
        result["dist_protected_area_m"] = np.nan
        return result

    joined = gpd.sjoin(as_point_geometry(result), protected_areas[["geometry"]], how="left", predicate="within")
    inside = joined["index_right"].notna().groupby(joined.index).any().reindex(result.index).fillna(False)
    result["inside_protected_area"] = inside.astype(bool)
    boundaries = gpd.GeoDataFrame(geometry=protected_areas.boundary, crs=protected_areas.crs)
    result["dist_protected_area_m"] = nearest_distance(result, boundaries, "dist_protected_area_m")
    return gpd.GeoDataFrame(result, geometry="geometry", crs=points.crs)


def add_soil_features(points: gpd.GeoDataFrame, soil_rasters: dict[str, Path]) -> gpd.GeoDataFrame:
    """Add point samples from cropped SoilGrids rasters."""

    result = points.copy()
    for feature_name, raster_path in soil_rasters.items():
        result[feature_name] = sample_raster_at_points(as_point_geometry(result), raster_path, feature_name)
    return gpd.GeoDataFrame(result, geometry="geometry", crs=points.crs)


def extract_point_features(
    points: gpd.GeoDataFrame,
    config: PipelineConfig,
    *,
    admin_layers: dict[str, gpd.GeoDataFrame],
    landcover_path: Path | None,
    population_source: tuple[str, Path | gpd.GeoDataFrame, str | None],
    terrain_rasters: dict[str, Path],
    osm_layers: dict[str, gpd.GeoDataFrame] | None,
    protected_areas: gpd.GeoDataFrame | None,
    soil_rasters: dict[str, Path],
) -> gpd.GeoDataFrame:
    """Extract all configured features for a point-like feature table."""

    result = points.copy()
    result = add_admin_features(result, admin_layers)
    result = add_landcover_features(result, config, landcover_path)
    result = add_population_features(result, config, population_source)
    result = add_raster_stats(result, config, terrain_rasters["dem"], "elev", stats=("mean",))
    if "elev" in result.columns:
        result = result.rename(columns={"elev": "elev_mean"})
    result = add_raster_stats(result, config, terrain_rasters["slope"], "slope", stats=("mean",))
    if "slope" in result.columns:
        result = result.rename(columns={"slope": "slope_mean"})
    result = add_raster_stats(result, config, terrain_rasters["tri"], "ruggedness", stats=("mean",))
    if "ruggedness" in result.columns:
        result = result.rename(columns={"ruggedness": "terrain_ruggedness"})
    result = add_relief_features(result, config, terrain_rasters["dem"])
    if osm_layers:
        result = add_osm_features(result, config, osm_layers)
    result = add_protected_area_features(result, protected_areas)
    result = add_soil_features(result, soil_rasters)
    return result


def extract_grid_features(
    grid: gpd.GeoDataFrame,
    config: PipelineConfig,
    **kwargs: Any,
) -> gpd.GeoDataFrame:
    """Extract features for Slovakia candidate grid cells using centroids for sampling."""

    feature_points = grid.copy()
    polygon_geometry = feature_points.geometry.copy()
    feature_points["geometry"] = feature_points.geometry.centroid
    features = extract_point_features(feature_points, config, **kwargs)
    features["geometry"] = polygon_geometry
    return gpd.GeoDataFrame(features, geometry="geometry", crs=config.working_crs)


def extract_features_chunked(
    table: gpd.GeoDataFrame,
    config: PipelineConfig,
    *,
    grid_mode: bool,
    **kwargs: Any,
) -> gpd.GeoDataFrame:
    """Extract features in chunks to limit peak memory use."""

    if len(table) <= config.chunk_size:
        if grid_mode:
            return extract_grid_features(table, config, **kwargs)
        return extract_point_features(table, config, **kwargs)

    chunks = []
    for start in range(0, len(table), config.chunk_size):
        stop = min(start + config.chunk_size, len(table))
        LOGGER.info("Extracting feature chunk rows %s-%s of %s", start, stop, len(table))
        chunk = table.iloc[start:stop].copy()
        if grid_mode:
            chunks.append(extract_grid_features(chunk, config, **kwargs))
        else:
            chunks.append(extract_point_features(chunk, config, **kwargs))
    combined = pd.concat(chunks, ignore_index=True)
    return gpd.GeoDataFrame(combined, geometry="geometry", crs=table.crs)


def normalize_feature_dtypes(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Normalize nullable/string dtypes so chunked Parquet schemas stay stable."""

    result = gdf.reset_index(drop=True).copy()
    for col in result.columns:
        if col == result.geometry.name:
            continue
        if col == "inside_protected_area":
            result[col] = result[col].astype("boolean")
        elif col in STRING_FEATURE_COLUMNS:
            result[col] = result[col].astype("string")
        elif col in INTEGER_FEATURE_COLUMNS:
            result[col] = pd.to_numeric(result[col], errors="coerce").astype("Int64")
        elif pd.api.types.is_numeric_dtype(result[col]):
            result[col] = pd.to_numeric(result[col], errors="coerce").astype("float64")
        elif pd.api.types.is_object_dtype(result[col]) or pd.api.types.is_string_dtype(result[col]):
            numeric = pd.to_numeric(result[col], errors="coerce")
            non_null = result[col].notna()
            if not non_null.any() or numeric[non_null].notna().all():
                result[col] = numeric.astype("float64")
            else:
                result[col] = result[col].astype("string")
    return result


def extract_features_chunked_to_parquet(
    table: gpd.GeoDataFrame,
    config: PipelineConfig,
    output_path: Path,
    *,
    grid_mode: bool,
    **kwargs: Any,
) -> dict[str, Any]:
    """Extract features in chunks and stream them directly to one GeoParquet file."""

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
            stop = min(start + config.chunk_size, len(table))
            LOGGER.info("Extracting feature chunk rows %s-%s of %s", start, stop, len(table))
            chunk = table.iloc[start:stop].copy()
            if grid_mode:
                features = extract_grid_features(chunk, config, **kwargs)
            else:
                features = extract_point_features(chunk, config, **kwargs)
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

    LOGGER.info("Wrote chunked feature table %s with %s rows", output_path, rows)
    return {"rows": rows, "columns": columns, "path": str(output_path)}


def write_metadata(
    training_export: dict[str, Any],
    slovakia_export: dict[str, Any],
    metadata: dict[str, Any],
    config: PipelineConfig,
) -> None:
    """Write run metadata after chunked feature export."""

    metadata_path = config.output_dir / config.output_metadata
    serializable_config = asdict(config)
    for key, value in serializable_config.items():
        if isinstance(value, Path):
            serializable_config[key] = str(value)
    if serializable_config.get("clms_bearer_token"):
        serializable_config["clms_bearer_token"] = "<redacted>"
    metadata["config"] = serializable_config
    metadata["training_rows"] = int(training_export["rows"])
    metadata["slovakia_rows"] = int(slovakia_export["rows"])
    metadata["training_columns"] = list(training_export["columns"])
    metadata["slovakia_columns"] = list(slovakia_export["columns"])
    metadata["training_output"] = training_export["path"]
    metadata["slovakia_output"] = slovakia_export["path"]
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", metadata_path)


def write_outputs(
    training_features: gpd.GeoDataFrame,
    slovakia_features: gpd.GeoDataFrame,
    metadata: dict[str, Any],
    config: PipelineConfig,
) -> None:
    """Write feature tables and run metadata to disk."""

    config.output_dir.mkdir(parents=True, exist_ok=True)
    training_path = config.output_dir / config.output_training_table
    slovakia_path = config.output_dir / config.output_slovakia_table
    metadata_path = config.output_dir / config.output_metadata
    training_features.to_parquet(training_path)
    slovakia_features.to_parquet(slovakia_path)

    serializable_config = asdict(config)
    for key, value in serializable_config.items():
        if isinstance(value, Path):
            serializable_config[key] = str(value)
    if serializable_config.get("clms_bearer_token"):
        serializable_config["clms_bearer_token"] = "<redacted>"
    metadata["config"] = serializable_config
    metadata["training_rows"] = int(len(training_features))
    metadata["slovakia_rows"] = int(len(slovakia_features))
    metadata["training_columns"] = list(training_features.columns)
    metadata["slovakia_columns"] = list(slovakia_features.columns)
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Wrote %s", training_path)
    LOGGER.info("Wrote %s", slovakia_path)
    LOGGER.info("Wrote %s", metadata_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Build FarmGuessr geospatial feature tables.")
    parser.add_argument("--grid-resolution-m", type=int, default=500)
    parser.add_argument("--radii-m", type=int, nargs="+", default=[250, 500, 1000, 3000, 5000])
    parser.add_argument("--terrain-resolution-m", type=int, default=250)
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--number-of-threads", type=int, default=NUMBER_OF_THREADS)
    parser.add_argument(
        "--local-clc2018-path",
        type=Path,
        default=None,
        help="Path to the local CLC2018 100 m raster. Defaults to data/u2018_clc2018_v2020_20u1_raster100m/DATA/U2018_CLC2018_V2020_20u1.tif.",
    )
    parser.add_argument("--skip-landcover", action="store_true")
    parser.add_argument("--skip-osm", action="store_true")
    parser.add_argument("--skip-protected-areas", action="store_true")
    parser.add_argument("--include-soils", action="store_true")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """Create pipeline configuration from parsed CLI options."""

    config = PipelineConfig(
        grid_resolution_m=args.grid_resolution_m,
        radii_m=tuple(args.radii_m),
        terrain_resolution_m=args.terrain_resolution_m,
        chunk_size=args.chunk_size,
        number_of_threads=max(1, args.number_of_threads),
        require_landcover=not args.skip_landcover,
        include_osm=not args.skip_osm,
        include_protected_areas=not args.skip_protected_areas,
        include_soils=args.include_soils,
    )
    if args.local_clc2018_path is not None:
        config.local_clc2018_path = args.local_clc2018_path.expanduser()
    return config


def main(argv: list[str] | None = None) -> None:
    """Run the end-to-end data extraction pipeline."""

    configure_logging()
    args = parse_args(argv)
    config = config_from_args(args)
    ensure_dirs(config)

    metadata: dict[str, Any] = {
        "pipeline": "farmguessr_features",
        "working_crs": config.working_crs,
        "countries": list(COUNTRY_CODES),
        "training_countries": list(TRAINING_COUNTRY_FILES),
        "target_country": "SK",
        "notes": [
            "No model training, scoring, feature selection, or cross-validation is performed.",
            "Training output is a full grid for HU/AT/HR/SI, not farm-centered points.",
            "Backyard herd types are excluded from positive labels.",
            "Grid labels use herd_type with an 80% dominant-mass rule or the configured top-five mixture labels.",
            f"Unsupported mixtures are labeled as {NEGATIVE_HERD_LABEL}.",
            "Slovakia output is an unlabeled candidate grid feature table.",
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

    LOGGER.info("Building labeled training grid")
    training_grid = prepare_training_grid(config, admin_layers, herds)

    LOGGER.info("Building Slovakia candidate grid")
    slovakia_grid = build_slovakia_grid(config, admin_layers)

    common_kwargs = {
        "admin_layers": admin_layers,
        "landcover_path": landcover_path,
        "population_source": population_source,
        "terrain_rasters": terrain_rasters,
        "osm_layers": osm_layers,
        "protected_areas": protected_areas,
        "soil_rasters": soil_rasters,
    }

    LOGGER.info("Extracting training grid features")
    training_export = extract_features_chunked_to_parquet(
        training_grid,
        config,
        config.output_dir / config.output_training_table,
        grid_mode=True,
        **common_kwargs,
    )

    LOGGER.info("Extracting Slovakia candidate grid features")
    slovakia_export = extract_features_chunked_to_parquet(
        slovakia_grid,
        config,
        config.output_dir / config.output_slovakia_table,
        grid_mode=True,
        **common_kwargs,
    )

    write_metadata(training_export, slovakia_export, metadata, config)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        LOGGER.error("Interrupted")
        raise SystemExit(130)
