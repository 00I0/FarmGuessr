# FarmGuessr Geospatial Feature Pipeline

This repository contains a Python-only data extraction pipeline for building harmonized geospatial features for farm-location modeling across Hungary, Austria, Croatia, Slovenia, and Slovakia.

The pipeline does not train models, generate labels for Slovakia, score Slovakia, create negatives, rank features, or perform feature selection.

## Inputs

Expected local files:

```text
data/
  herd_hungary.csv
  herd_austria.csv
  herd_croatia.csv
  herd_slovenia.csv
  farm_type.csv
  herd_type.csv
```

The herd CSVs are read at farm level using `farm ID`, `farm type`, `herd size`, `herd long`, and `herd lat`. `farm_type.csv` is joined to add `farm_type_name`. Coordinates are preserved as WGS84 lon/lat and projected to EPSG:3035 as `x_3035` and `y_3035`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

OSM `.osm.pbf` extraction uses GeoPandas through GDAL/pyogrio. If installation fails, install GDAL/GEOS/PROJ using your system package manager and rerun the `pip install`.

## Hardware Note

All machine learning parts in this repository were run on an Apple Silicon chip with 24 GB RAM. Running on other hardware was not tested.

## Running

```bash
python -m farmguessr_features.pipeline
```

Useful options:

```bash
python -m farmguessr_features.pipeline --grid-resolution-m 500
python -m farmguessr_features.pipeline --radii-m 250 500 1000 3000 5000
python -m farmguessr_features.pipeline --number-of-threads 10
python -m farmguessr_features.pipeline --chunk-size 10000
python -m farmguessr_features.pipeline --skip-landcover
python -m farmguessr_features.pipeline --skip-osm
python -m farmguessr_features.pipeline --include-soils
```

`NUMBER_OF_THREADS` defaults to `13` in `farmguessr_features/pipeline.py` and is exposed as `--number-of-threads`. Threads are used for download fan-out and per-row spatial loops; completed feature chunks are streamed to Parquet immediately to keep memory bounded.

Outputs are written to:

```text
outputs/training_grid_features.parquet
outputs/slovakia_candidate_features.parquet
outputs/feature_pipeline_metadata.json
```

GeoParquet is used so the `geometry` column is preserved with CRS metadata.

## ML Preparation

The standard ML preparation keeps the 250 m circle features and converts larger
cumulative neighborhood features into annuli:

```bash
python -m farmguessr_features.prepare_ml_tables
```

For grid-cell-only features, use the end-to-end grid-level pipeline. It builds
raw grid features for the selected grid size with radius extraction disabled,
then runs imputation, encoding, and Slovakia/training feature alignment:

```bash
python -m farmguessr_features.grid_level_pipeline --grid-resolution-m 500
```

The grid-level pipeline always includes land cover, population, terrain, OSM,
protected-area, SoilGrids, and locally cached CLMS high-resolution-layer
features. It does not expose skip flags for those sources because the grid-level
table is intended to be the full geographical feature set.

For a bounded smoke test, process only the first training chunk and first
Slovakia chunk. Test outputs include `_first_chunk` in the filename so they do
not overwrite full runs:

```bash
python -m farmguessr_features.grid_level_pipeline --grid-resolution-m 500 --first-chunk-only
```

To reuse an existing raw grid-level extraction and only rerun preparation:

```bash
python -m farmguessr_features.grid_level_pipeline --grid-resolution-m 500 --skip-raw-extraction
```

Grid-level outputs are written to:

```text
outputs/grid_level/training_features_grid_level_500m.parquet
outputs/grid_level/slovakia_features_grid_level_500m.parquet
outputs/grid_level/feature_pipeline_metadata_grid_level_500m.json
outputs/ml_prepared/training_ml_prepared_grid_level_500m.parquet
outputs/ml_prepared/slovakia_ml_prepared_grid_level_500m.parquet
outputs/ml_prepared/ml_prep_metadata_grid_level_500m.json
```

The lower-level preparation-only module is still available when you already
have custom raw input paths:

```bash
python -m farmguessr_features.prepare_grid_level_ml_tables
```

## Downloaded Reference Layers

The pipeline downloads and caches reference layers automatically:

- GISCO NUTS level 0, 2, and 3 boundaries in EPSG:3035
- GISCO LAU boundaries in EPSG:3035
- Eurostat 2021 census population grid in EPSG:3035
- Copernicus DEM GLO-30 COG tiles from the public AWS bucket, mosaicked and reprojected to EPSG:3035
- Geofabrik OSM country extracts for roads, settlement/built-up, and hydrology features
- SoilGrids rasters from ISRIC when `--include-soils` is used

CORINE Land Cover 2018 is read from the manually downloaded 100 m raster package by default:

```text
data/u2018_clc2018_v2020_20u1_raster100m/DATA/U2018_CLC2018_V2020_20u1.tif
```

That raster is EPSG:3035 and covers Hungary, Austria, Croatia, Slovenia, and Slovakia. The pipeline reads the sidecar VAT DBF to map raster category values to standard `CODE_18` classes such as `111`, `211`, and `311`.

To override the local path:

```bash
python -m farmguessr_features.pipeline --local-clc2018-path /path/to/U2018_CLC2018_V2020_20u1.tif
```

If the local raster is absent, `CLC2018_URL` may point to a ZIP or GeoTIFF containing the official CLC 2018 100 m raster:

```bash
export CLC2018_URL="https://..."
```

No other local geographic layers are assumed; downloaded/cached files are created under `cache/`.

## Farm-Level EDA (Grid-Level Table)

Use the EDA utility to generate farm-level summary statistics and plots from the
200 m grid-level training table:

```bash
python -m farmguessr_features.farm_eda \
  --input-table outputs/grid_level/training_features_grid_level_200m.parquet \
  --output-dir outputs/herd_grid_eda/grid_level_200m \
  --min-size 0
```

To avoid writing files and instead show plots interactively and pretty-print
tables to stdout use the `--no-save` flag:

```bash
python -m farmguessr_features.farm_eda --no-save --min-size 10
```

`--min-size` is a global `MIN_SIZE` filter. Any row with `herd_size < MIN_SIZE`
is excluded from *all* printed statistics and all generated plots.

You can also set `MIN_SIZE` via environment variable:

```bash
MIN_SIZE=10 python -m farmguessr_features.farm_eda
```

Main outputs include:

```text
outputs/herd_grid_eda/grid_level_200m/farm_eda_global_stats.json
outputs/herd_grid_eda/grid_level_200m/farm_eda_by_country.csv
outputs/herd_grid_eda/grid_level_200m/farm_eda_by_herd_type.csv
outputs/herd_grid_eda/grid_level_200m/herd_locations_hexbin.png
outputs/herd_grid_eda/grid_level_200m/herd_locations_scatter_sampled.png
```

The location visualizations include a density-style scatter (`hexbin`) over all
points and a sampled point-scatter for readability on very large tables.
