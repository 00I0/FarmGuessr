# FarmGuessr Models

This package contains concrete model implementations used with the `farmguessr_ml.benchmark` runner.

## What Lives Here

- tabular baselines (`torch_mlp_baseline_*`, `xgboost_*`, `mlx_boosting_*`)
- spatial/CNN model variants (`cnn_autoencode_backbone_spatial_*`, `torch_spatial_unet_v1`)
- model evaluation and fusion scripts (`evaluate_*`, `decode_sweep_*`, `fuse_*`)

Each benchmark-compatible model module should expose:

```python
def create_model(config: dict):
    ...
```

## Typical Usage

```bash
python -m farmguessr_ml.benchmark \
  --experiment-name torch_mlp_baseline_v3 \
  --model-factory farmguessr_models.torch_mlp_baseline_v3:create_model
```

## Hardware Note

All machine learning parts in this repository were run on an Apple Silicon chip with 24 GB RAM. Running on other hardware was not tested.

