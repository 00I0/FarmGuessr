"""Strict model interface for FarmGuessr benchmark experiments.

Concrete model implementations should live in separate files/modules. A model
module should expose either:

* ``create_model(config: dict) -> FarmGuessrModel``
* or another factory callable passed as ``module:function`` to the benchmark CLI.

The benchmark runner creates a fresh model object for every fold. Models must
not warm-start across folds or retain state outside the object returned by the
factory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SpatialTopology:
    """Fold-local topology helper for spatial/CNN-style models.

    This intentionally exposes grid row/column placement, not raw projected
    coordinates. Tabular feature matrices passed by the benchmark exclude
    ``x_3035``, ``y_3035``, and grouping IDs. Models that genuinely need spatial
    topology can use this object explicitly instead of receiving coordinates as
    ordinary features.
    """

    grid_resolution_m: float
    n_rows: int
    n_cols: int
    positions: pd.DataFrame

    def subset_positions(self, index: pd.Index) -> pd.DataFrame:
        """Return grid positions for the supplied feature-row index."""

        return self.positions.loc[index, ["grid_row", "grid_col", "split"]].copy()

    def dense_feature_grid(
        self,
        features: pd.DataFrame,
        *,
        fill_value: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project row features into a dense ``rows x cols x channels`` tensor.

        Returns:
            feature_tensor:
                Dense float tensor with one channel per feature column.
            observed_mask:
                Boolean ``rows x cols`` mask showing which cells are present in
                the supplied feature frame.
        """

        positions = self.subset_positions(features.index)
        tensor = np.full((self.n_rows, self.n_cols, features.shape[1]), fill_value, dtype=np.float32)
        mask = np.zeros((self.n_rows, self.n_cols), dtype=bool)
        row = positions["grid_row"].to_numpy(dtype=int)
        col = positions["grid_col"].to_numpy(dtype=int)
        tensor[row, col, :] = features.to_numpy(dtype=np.float32)
        mask[row, col] = True
        return tensor, mask

    def split_mask_grid(self, split: str) -> np.ndarray:
        """Return a dense mask for a split name: train, validation, or buffer."""

        selected = self.positions[self.positions["split"].eq(split)]
        mask = np.zeros((self.n_rows, self.n_cols), dtype=bool)
        if not selected.empty:
            mask[selected["grid_row"].to_numpy(dtype=int), selected["grid_col"].to_numpy(dtype=int)] = True
        return mask

    def iter_feature_patches(
        self,
        features: pd.DataFrame,
        *,
        patch_size: int,
        stride: int | None = None,
        fill_value: float = 0.0,
        include_empty: bool = False,
    ):
        """Yield spatial feature patches without materializing the full grid.

        Each yielded item is a dictionary containing:

        * ``row0`` / ``col0``: patch origin in topology grid coordinates
        * ``features``: ``patch_size x patch_size x channels`` float tensor
        * ``mask``: observed-cell mask for the patch
        * ``index``: original table indices present in the patch
        """

        if stride is None:
            stride = patch_size
        if patch_size <= 0 or stride <= 0:
            raise ValueError("patch_size and stride must be positive")

        positions = self.subset_positions(features.index)
        values = features.to_numpy(dtype=np.float32)
        rows = positions["grid_row"].to_numpy(dtype=int)
        cols = positions["grid_col"].to_numpy(dtype=int)
        index_values = positions.index.to_numpy()

        max_row0 = max(self.n_rows - patch_size, 0)
        max_col0 = max(self.n_cols - patch_size, 0)
        for row0 in range(0, max_row0 + 1, stride):
            row1 = row0 + patch_size
            row_mask = (rows >= row0) & (rows < row1)
            for col0 in range(0, max_col0 + 1, stride):
                col1 = col0 + patch_size
                selected = row_mask & (cols >= col0) & (cols < col1)
                if not selected.any() and not include_empty:
                    continue
                patch = np.full((patch_size, patch_size, features.shape[1]), fill_value, dtype=np.float32)
                mask = np.zeros((patch_size, patch_size), dtype=bool)
                if selected.any():
                    local_rows = rows[selected] - row0
                    local_cols = cols[selected] - col0
                    patch[local_rows, local_cols, :] = values[selected]
                    mask[local_rows, local_cols] = True
                yield {
                    "row0": row0,
                    "col0": col0,
                    "features": patch,
                    "mask": mask,
                    "index": index_values[selected],
                }


@dataclass(frozen=True)
class FoldContext:
    """Metadata provided to model implementations for one fold."""

    fold_id: int
    feature_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    group_column: str
    train_rows: int
    validation_rows: int
    topology: SpatialTopology | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TargetBundle:
    """Training targets supplied to model implementations."""

    location: pd.Series
    herd_type: pd.Series
    herd_size: pd.Series


@dataclass
class PredictionBundle:
    """Validation predictions returned by model implementations.

    Required:
        ``location_score``: continuous score where larger means more likely to
        contain a herd.
        ``herd_type_label``: predicted herd-type label for every validation row.
        ``herd_type_proba``: herd-type probability table for every validation row.
        ``herd_size``: predicted herd size for every validation row.
    """

    location_score: pd.Series | np.ndarray | list[float] | None = None
    herd_type_label: pd.Series | np.ndarray | list[str] | None = None
    herd_type_proba: pd.DataFrame | None = None
    herd_size: pd.Series | np.ndarray | list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class FarmGuessrModel(Protocol):
    """Protocol every benchmarked model should implement."""

    def fit(self, features: pd.DataFrame, targets: TargetBundle, context: FoldContext) -> "FarmGuessrModel":
        """Train from scratch on one fold's training rows."""

    def predict(self, features: pd.DataFrame, context: FoldContext) -> PredictionBundle | dict[str, Any]:
        """Predict validation rows without access to held-out targets."""
