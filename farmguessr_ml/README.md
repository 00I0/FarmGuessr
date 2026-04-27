# FarmGuessr ML Benchmark Framework

This package contains the model-agnostic training and evaluation framework for
FarmGuessr. It does not contain concrete model implementations. Each model type
should live in its own file or package and plug into this framework through the
interface in `model_interface.py`.

The framework is responsible for:

- loading the prepared ML tables
- creating and reusing spatial cross-validation folds
- training each fold from scratch
- preventing target and coordinate leakage
- calling model code through a strict interface
- evaluating the three required prediction tasks
- writing fold metrics, summaries, and metadata
- recording git revision metadata for reproducible experiments

The current entrypoint is:

```bash
.venv/bin/python -m farmguessr_ml.benchmark
```

## Hardware Note

All machine learning parts in this repository were run on an Apple Silicon chip with 24 GB RAM. Running on other hardware was not tested.

## Input Tables

The benchmark expects the prepared ML tables created by:

```bash
.venv/bin/python farmguessr_features/prepare_ml_tables.py
```

Default training table:

```text
outputs/ml_prepared/training_ml_prepared_grid_level_200m.parquet
```

This table contains:

- targets:
  - `herd_type_label`
  - `herd_size`
- spatial grouping metadata:
  - `nuts3_id`
- internal spatial metadata:
  - `x_3035`
  - `y_3035`
- model feature columns

The benchmark uses `nuts3_id`, `x_3035`, and `y_3035` internally, but does not
pass them as ordinary model features.

## Feature Contract

Models receive a feature matrix `X_train` / `X_validation` with leakage-sensitive
columns removed.

The following columns are never passed as model features:

```text
herd_type_label
herd_size
herd_long
herd_lat
nuts3_id
x_3035
y_3035
```

Rationale:

- `herd_type_label` and `herd_size` are targets.
- `herd_long` and `herd_lat` are target/oracle coordinates.
- `nuts3_id` is used for spatial grouped CV, not as a learned feature.
- `x_3035` and `y_3035` can allow direct geographic memorization.

Spatial topology is available separately for models that explicitly need it.
See the CNN / topology section below.

## Cross-Validation Design

The benchmark uses spatial grouped cross-validation. The default grouping column
is:

```text
nuts3_id
```

Run a dry-run to create or inspect folds without training:

```bash
.venv/bin/python -m farmguessr_ml.benchmark --dry-run
```

Default fold settings:

```text
n_folds = 5
patches_per_fold = 4
fold_seed = 42
group_column = nuts3_id
```

The framework first aggregates rows to NUTS3 groups. It then creates spatial
patches from group centroids and assigns patches to folds. The goal is to avoid
ordinary random CV while also avoiding one giant contiguous holdout block per
fold. Fold assignment tries to balance approximate area / row count and spread
held-out patches around the map.

The fold assignment file is stable and reused across experiments:

```text
outputs/benchmarks/folds_nuts3_id_k5_patches4_seed42.csv
```

This guarantees that every model experiment uses the same folds unless the fold
configuration changes.

### Stale Fold Protection

When a fold file already exists, the framework validates it before reuse.

It checks:

- every current group appears exactly once in the fold file
- no stale/extra groups exist in the fold file
- no duplicated groups exist in the fold file
- fold IDs exactly match `0..K-1`
- stored group row counts match the current training table

If any check fails, the benchmark raises an error instead of silently using
invalid folds.

### Boundary Buffer

Optional buffer exclusion is supported:

```bash
.venv/bin/python -m farmguessr_ml.benchmark \
  --boundary-buffer-m 5000 \
  --model-factory your_model:create_model
```

When enabled, rows within the specified distance of validation cells are removed
from the training split for that fold. Validation rows are unchanged.

## Training Session Contract

If there are `K` folds, the framework creates exactly `K` independent training
sessions.

For each fold:

1. Build training and validation masks.
2. Construct `X_train`, `X_validation`.
3. Construct `TargetBundle` from training targets only.
4. Create a new model object by calling the model factory.
5. Call `model.fit(...)`.
6. Call `model.predict(...)`.
7. Evaluate validation predictions.

Important rules:

- no warm start across folds
- no carrying weights across folds
- no reuse of partially trained state
- no validation targets are passed into `fit` or `predict`
- each model factory call must return a fresh model instance

## Model Interface

Model code should live outside the framework, for example:

```text
farmguessr_models/lightgbm_v1.py
farmguessr_models/xgboost_v1.py
farmguessr_models/cnn_v1.py
```

A model module should expose:

```python
def create_model(config: dict):
    return MyModel(config)
```

The returned object must implement:

```python
class MyModel:
    def fit(self, features, targets, context):
        ...
        return self

    def predict(self, features, context):
        ...
        return PredictionBundle(...)
```

Run a model:

```bash
.venv/bin/python -m farmguessr_ml.benchmark \
  --experiment-name my_model_v1 \
  --model-factory farmguessr_models.my_model_v1:create_model \
  --model-config configs/my_model_v1.json
```

If the module exposes `create_model`, this shorter form is also valid:

```bash
.venv/bin/python -m farmguessr_ml.benchmark \
  --model-factory farmguessr_models.my_model_v1
```

## PyCharm Selected-File Launcher

For interactive benchmarking from PyCharm, use the selected-file launcher:

```text
farmguessr_ml.benchmark_selected_model
```

This is a small wrapper around `farmguessr_ml.benchmark`. It derives the model
factory from the currently focused model file and then runs the normal benchmark.

Create a PyCharm run configuration:

```text
Run -> Edit Configurations... -> + -> Python
```

Set:

```text
Name:
Benchmark Selected Model

Run:
Module name

Module name:
farmguessr_ml.benchmark_selected_model

Python interpreter:
/Users/oliver/Development/FarmGuessr/.venv/bin/python

Working directory:
/Users/oliver/Development/FarmGuessr
```

Use these parameters:

```bash
--model-file "$FilePath$"
```

Now open or focus a model file such as:

```text
farmguessr_models/mlx_boosting_baseline_v1.py
```

Then run `Benchmark Selected Model`. The launcher resolves that file to:

```text
--model-factory farmguessr_models.mlx_boosting_baseline_v1:create_model
--experiment-name mlx_boosting_baseline_v1
--git-label mlx_boosting_baseline_v1
```

If a config exists at:

```text
configs/mlx_boosting_baseline_v1.json
```

it is passed automatically as:

```text
--model-config configs/mlx_boosting_baseline_v1.json
```

Any extra benchmark options can be added after the selected-file option:

```bash
--model-file "$FilePath$"
--n-folds 5
--boundary-buffer-m 5000
--require-clean-git
```

Useful launcher options:

```bash
--choose-file
```

Open a native file chooser instead of using the focused PyCharm file.

```bash
--print-only
```

Print the resolved benchmark arguments without running training.

```bash
--experiment-name custom_name
--git-label custom_label
--model-config configs/custom.json
--no-auto-model-config
```

Override the derived experiment name, git label, or config lookup.

## Git Versioning Support

The benchmark records git metadata in every run's `benchmark_metadata.json`.

It captures metadata for:

- the FarmGuessr project repository
- the model source file repository, when a model factory is supplied

Captured fields include:

- repository root
- branch
- full commit SHA
- short commit SHA
- `remote.origin.url`, if configured
- dirty/clean status
- `git status --porcelain` lines
- tracked modified files
- staged modified files

This means model files can live either in this repository or in a separate git
repository. The benchmark resolves the model factory source file and records the
git state for that file's repository independently.

Example:

```bash
.venv/bin/python -m farmguessr_ml.benchmark \
  --experiment-name lightgbm_v1 \
  --git-label lightgbm-baseline-before-tuning \
  --model-factory farmguessr_models.lightgbm_v1:create_model
```

The optional `--git-label` is a human-readable label stored in metadata. It can
be a branch name, tag name, experiment note, or any other string.

For stricter reproducibility, require a clean git checkout:

```bash
.venv/bin/python -m farmguessr_ml.benchmark \
  --experiment-name lightgbm_v1 \
  --require-clean-git \
  --model-factory farmguessr_models.lightgbm_v1:create_model
```

With `--require-clean-git`, the benchmark fails if the project repository or the
model source repository has uncommitted changes. This is useful for final
benchmark runs. During active development, omit this flag so exploratory runs
can still be recorded with `dirty: true`.

Recommended workflow:

1. Develop model changes in a model file such as `farmguessr_models/lightgbm_v1.py`.
2. Commit the model version.
3. Run the benchmark with `--require-clean-git`.
4. Use the generated `benchmark_metadata.json` to recover the exact code
   revision for the run.

The fold assignment file is also recorded in metadata, so a result is tied to
both a code revision and a deterministic CV split.

### `TargetBundle`

During `fit`, the model receives:

```python
TargetBundle(
    location=...,
    herd_type=...,
    herd_size=...,
)
```

Where:

- `location`: binary target, `1` if `herd_type_label != "no_herd"`, else `0`
- `herd_type`: original herd type label, including `no_herd`
- `herd_size`: numeric herd size

Only training-fold targets are supplied.

### `FoldContext`

The model also receives `FoldContext`:

```python
FoldContext(
    fold_id=...,
    feature_columns=...,
    target_columns=...,
    group_column="nuts3_id",
    train_rows=...,
    validation_rows=...,
    topology=...,
    metadata=...,
)
```

This contains fold metadata and, optionally, a topology helper for spatial/CNN
models.

### Required Predictions

Every model must return all three prediction components for every validation
row:

```python
PredictionBundle(
    location_score=...,
    herd_type_label=...,
    herd_type_proba=...,
    herd_size=...,
)
```

The benchmark validates:

- all required components are present
- output lengths match validation rows
- no missing `herd_type_label`
- no missing `herd_size`
- `herd_size` is nonnegative after clipping
- `herd_type_proba` has one row per validation cell
- `herd_type_proba` has no missing or negative values
- `herd_type_proba` rows have positive finite mass

`herd_type_proba` is row-normalized by the benchmark before log-loss is
computed, so small floating-point row-sum drift is acceptable. The probability
columns must be class labels matching `herd_type_label`.

## Leakage Rules

During validation inference, the model must never see true held-out target
values:

- true `herd_type_label`
- true `herd_size`
- true `herd_long`
- true `herd_lat`

No oracle chaining is allowed.

This means:

- do not use true herd type to predict herd size on validation rows
- do not use true herd size to predict herd type on validation rows
- do not use true coordinates of held-out herds except via benchmark evaluation

Allowed:

- geographic features passed in `features`
- fold-safe aggregates computed on training rows only
- predicted upstream outputs
- out-of-fold predictions, if generated without leakage
- `context.topology` for explicit spatial models

## CNN / Spatial Topology

Coordinates are not passed as features. However, CNN-style models may need the
grid topology. For that, the framework provides:

```python
context.topology
```

This is a `SpatialTopology` object. It exposes grid row/column positions rather
than raw projected coordinates.

Useful methods:

```python
positions = context.topology.subset_positions(X_train.index)
```

```python
tensor, mask = context.topology.dense_feature_grid(X_train)
```

```python
for patch in context.topology.iter_feature_patches(
    X_train,
    patch_size=64,
    stride=32,
):
    features = patch["features"]
    mask = patch["mask"]
    index = patch["index"]
```

Patch fields:

- `row0`: patch row origin in topology grid space
- `col0`: patch column origin in topology grid space
- `features`: `patch_size x patch_size x channels`
- `mask`: observed-cell mask
- `index`: original row indices included in the patch

This allows spatial models to use neighborhood structure without receiving
`x_3035` or `y_3035` as ordinary predictors.

Disable topology if desired:

```bash
.venv/bin/python -m farmguessr_ml.benchmark \
  --no-topology \
  --model-factory your_model:create_model
```

## Evaluation Metrics

The framework does not define a training loss. Each model implementation may
use its own loss internally.

The framework defines a strict benchmark evaluation score.

There are three tasks:

1. location
2. herd type
3. herd size

All models must predict all three.

## Task 1: Location

Validation target:

```python
y_location = herd_type_label != "no_herd"
```

Required model output:

```python
location_score
```

This is a ranking score. Larger means more likely to contain a herd.

Metrics:

```text
location_average_precision
location_recall_at_100
location_recall_at_500
location_recall_at_1000
location_recall_at_5000
location_recall_at_num_positives
nearest_pred_dist_mean_m
nearest_pred_dist_median_m
nearest_pred_dist_p90_m
location_count_calibration_ratio
```

The location task score used in the composite is:

```text
S_loc =
    0.55 * location_average_precision
  + 0.25 * location_recall_at_num_positives
  + 0.20 * exp(-nearest_pred_dist_mean_m / tau_loc_m)
```

Average precision is computed by sorting validation cells by `location_score`
descending and averaging precision at each true positive rank:

```text
AP = (1 / P) * sum_k Precision@k * I(row_k is positive)
```

Where:

- `P` is the number of true positive validation cells
- `k` indexes the ranked validation cells

`location_recall_at_num_positives` is Recall@P, where `P` is the number of true
positive validation cells in the fold. The nearest-distance term also uses the
top-P predicted cells and measures the mean distance from each true positive
cell to its nearest selected prediction.

Default:

```text
tau_loc_m = 5000.0
```

## Task 2: Herd Type

Farm type is currently represented by `herd_type_label`.

The farm-type metrics are evaluated on true positive validation cells only:

```python
validation[herd_type_label != "no_herd"]
```

Required model output:

```python
herd_type_label
herd_type_proba
```

Metrics:

```text
farm_type_macro_f1
farm_type_balanced_accuracy
farm_type_log_loss
```

The composite uses:

```text
S_type =
    0.75 * farm_type_macro_f1
  + 0.25 * exp(-farm_type_log_loss / tau_type)
```

Macro F1 is the unweighted mean of per-class F1:

```text
F1_c = 2 * precision_c * recall_c / (precision_c + recall_c)
macro_f1 = mean_c(F1_c)
```

Balanced accuracy is the unweighted mean of per-class recall.

Default:

```text
tau_type = 1.0
```

## Task 3: Herd Size

Herd-size metrics are also evaluated on true positive validation cells only.

Required model output:

```python
herd_size
```

Primary metric:

```text
herd_size_log1p_mae
```

Definition:

```text
mean(abs(log1p(predicted_herd_size) - log1p(true_herd_size)))
```

Secondary metric:

```text
herd_size_log1p_rmse
```

Definition:

```text
sqrt(mean((log1p(predicted_herd_size) - log1p(true_herd_size))^2))
```

For the composite score, lower MAE is converted to a higher-is-better score:

```text
S_size = exp(-herd_size_log1p_mae / tau_size)
```

This maps:

- `0.0` log-MAE to `1.0`
- larger errors toward `0.0`

Default:

```text
tau_size = 1.0
```

## Composite Score

Default weights:

```text
location: 0.60
farm_type: 0.25
herd_size: 0.15
```

Strict composite:

```text
composite_score =
    0.60 * S_loc
  + 0.25 * S_type
  + 0.15 * S_size
```

With default task definitions:

```text
S_loc =
    0.55 * AP
  + 0.25 * Recall@P
  + 0.20 * exp(-MeanNearestDist / tau_loc_m)

S_type =
    0.75 * MacroF1
  + 0.25 * exp(-LogLoss / tau_type)

S_size =
    exp(-MAE_log1p / tau_size)
```

Weights and tau values are configurable:

```bash
.venv/bin/python -m farmguessr_ml.benchmark \
  --composite-weights location=0.70,farm_type=0.20,herd_size=0.10 \
  --location-score-weights ap=0.55,recall_at_p=0.25,nearest_distance=0.20 \
  --type-score-weights macro_f1=0.75,log_loss=0.25 \
  --tau-loc-m 5000 \
  --tau-type 1.0 \
  --tau-size 1.0 \
  --model-factory your_model:create_model
```

Since all models are required to emit all three outputs, this strict composite is
the main benchmark score.

The framework also reports:

```text
composite_score_available_tasks
```

This is retained for debugging, but should not be used to rank benchmark
experiments now that all tasks are required.

## Outputs

Dry-run outputs:

```text
outputs/benchmarks/folds_nuts3_id_k5_patches4_seed42.csv
outputs/benchmarks/<experiment_name>_fold_summary.csv
```

Full benchmark outputs:

```text
outputs/benchmarks/<experiment_name>/fold_metrics.csv
outputs/benchmarks/<experiment_name>/metric_summary.csv
outputs/benchmarks/<experiment_name>/benchmark_metadata.json
```

`fold_metrics.csv` contains one row per fold.

`metric_summary.csv` reports, for each numeric metric:

- mean
- standard deviation
- worst fold
- best fold
- number of folds with non-null values

## Minimal Model Example

This is only an interface example, not a recommended model.

```python
# farmguessr_models/constant_baseline_v1.py

import numpy as np
import pandas as pd

from farmguessr_ml.model_interface import PredictionBundle


class ConstantBaseline:
    def __init__(self, config):
        self.config = config

    def fit(self, features, targets, context):
        self.positive_rate = float(targets.location.mean())
        positive = targets.herd_type[targets.herd_type != "no_herd"]
        self.majority_type = positive.mode().iloc[0]
        self.median_size = float(targets.herd_size[targets.herd_size > 0].median())
        return self

    def predict(self, features, context):
        n = len(features)
        return PredictionBundle(
            location_score=np.full(n, self.positive_rate),
            herd_type_label=pd.Series([self.majority_type] * n, index=features.index),
            herd_size=np.full(n, self.median_size),
        )


def create_model(config):
    return ConstantBaseline(config)
```

Run:

```bash
.venv/bin/python -m farmguessr_ml.benchmark \
  --experiment-name constant_baseline_v1 \
  --model-factory farmguessr_models.constant_baseline_v1:create_model
```

## Recommended Model Development Pattern

Use one file per model family/version:

```text
farmguessr_models/
  lightgbm_v1.py
  lightgbm_v2.py
  xgboost_v1.py
  cnn_v1.py
```

Keep model code responsible for:

- internal preprocessing fit within each fold
- scaling/standardization fit only on training rows
- model-specific training loss
- any multitask/chained/stacked logic

Keep benchmark framework responsible for:

- folds
- leakage prevention
- repeated from-scratch fold training
- metrics
- composite scoring
- logging and output files

This separation makes experiments comparable while allowing model files to
evolve independently under git.
