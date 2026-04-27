# FarmGuessr

FarmGuessr is a geospatial machine learning project for predicting herd presence, herd type, and herd size from open geographic context. The repository includes data feature extraction, ML table preparation, model benchmarking, model implementations, and spatial representation learning.

## Repository Structure

- `farmguessr_features`: raw geospatial feature extraction and ML-table preparation.
- `farmguessr_ml`: model-agnostic benchmark runner and model interface contracts.
- `farmguessr_models`: concrete model implementations and experiment scripts.
- `farmguessr_representation`: spatial autoencoder pretraining and feature representation learning.
- `docs`: methodology and background notes.
- `tests`: unit and integration tests.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Generate features and ML tables:

```bash
python -m farmguessr_features.pipeline
python -m farmguessr_features.prepare_ml_tables
```

Run benchmark with a model:

```bash
python -m farmguessr_ml.benchmark \
  --experiment-name torch_mlp_baseline_v3 \
  --model-factory farmguessr_models.torch_mlp_baseline_v3:create_model
```

## Hardware and Reproducibility Note

All machine learning parts in this repository were run on an Apple Silicon chip with 24 GB RAM. Running on other hardware was not tested.

