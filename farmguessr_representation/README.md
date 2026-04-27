# FarmGuessr Representation Learning

This package contains spatial autoencoder pretraining code used to learn reusable grid-level feature representations.

The modules are versioned (`torch_cnn_autoencoder_v2` ... `v5`) to preserve reproducible experiments while iterating architecture and training strategy.

## Typical Usage

```bash
python -m farmguessr_representation.torch_cnn_autoencoder_v5
```

Autoencoder checkpoints are written under `outputs/autoencoders/` by default.

## Hardware Note

All machine learning parts in this repository were run on an Apple Silicon chip with 24 GB RAM. Running on other hardware was not tested.

