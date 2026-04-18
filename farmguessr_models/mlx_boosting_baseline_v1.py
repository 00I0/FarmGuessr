"""MLX Boosting tabular baseline for the FarmGuessr benchmark.

The benchmark constructs a fresh model object for every fold. This module keeps
all fitted state on that object and only uses fold-local training features and
targets passed through the documented model interface.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from farmguessr_ml.model_interface import FoldContext, PredictionBundle, TargetBundle


LOGGER = logging.getLogger(__name__)
NEGATIVE_LABEL = "no_herd"
DEFAULT_POSITIVE_HERD_TYPE = "small commercial beef"
FORBIDDEN_FEATURE_COLUMNS = {
    "herd_type_label",
    "herd_size",
    "herd_long",
    "herd_lat",
    "nuts3_id",
    "x_3035",
    "y_3035",
}


def create_model(config: dict[str, Any]):
    """Factory used by the FarmGuessr benchmark runner."""

    return MLXBoostingBaseline(config)


@dataclass
class ConstantClassifier:
    """Small fold-local fallback for degenerate classification targets."""

    label: Any
    probability: float = 1.0

    def predict(self, n_rows: int) -> np.ndarray:
        return np.full(n_rows, self.label, dtype=object)

    def predict_proba(self, n_rows: int, classes: list[Any]) -> np.ndarray:
        proba = np.zeros((n_rows, len(classes)), dtype=np.float32)
        if classes:
            try:
                class_idx = classes.index(self.label)
            except ValueError:
                class_idx = 0
            proba[:, class_idx] = float(self.probability)
        return proba


@dataclass
class MLXBoostingBaseline:
    """Three-component MLX Boosting baseline.

    Components:
    * binary location classifier on all training rows
    * multiclass herd-type classifier on positive training rows only
    * log1p herd-size regressor on positive training rows only
    """

    config: dict[str, Any]
    random_seed: int = field(init=False)
    verbose: int = field(init=False)
    log_training_info: bool = field(init=False)
    location_model: Any = field(default=None, init=False)
    type_model: Any = field(default=None, init=False)
    size_model: Any = field(default=None, init=False)
    type_classes_: list[str] = field(default_factory=list, init=False)
    feature_columns_: tuple[str, ...] = field(default_factory=tuple, init=False)
    fallback_herd_type_: str = field(default=DEFAULT_POSITIVE_HERD_TYPE, init=False)
    fallback_herd_size_: float = field(default=1.0, init=False)
    positive_rate_: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self.config = dict(self.config or {})
        self.random_seed = int(self.config.get("random_seed", 42))
        self.verbose = int(self.config.get("verbose", self.config.get("verbosity", 0)))
        self.log_training_info = bool(self.config.get("log_training_info", True))
        self.fallback_herd_type_ = str(self.config.get("default_herd_type", DEFAULT_POSITIVE_HERD_TYPE))
        self.fallback_herd_size_ = float(self.config.get("default_herd_size", 1.0))

    def fit(self, features: pd.DataFrame, targets: TargetBundle, context: FoldContext) -> "MLXBoostingBaseline":
        """Fit all three fold-local components from scratch."""

        self.feature_columns_ = tuple(features.columns)
        X = self._features_to_numpy(features, expected_columns=None)
        y_location = self._target_series(targets.location, features.index, "location").astype(int)
        positive_mask = y_location.eq(1).to_numpy()
        positive_count = int(positive_mask.sum())

        y_type = self._target_series(targets.herd_type, features.index, "herd_type").astype("string")
        positive_types = y_type.iloc[np.flatnonzero(positive_mask & y_type.ne(NEGATIVE_LABEL).to_numpy())]
        self.fallback_herd_type_ = self._majority_label(positive_types, self.fallback_herd_type_)

        y_size = self._target_series(targets.herd_size, features.index, "herd_size").astype(float)
        positive_sizes = y_size.iloc[np.flatnonzero(positive_mask)]
        if not positive_sizes.empty:
            self.fallback_herd_size_ = float(np.nanmedian(positive_sizes.to_numpy(dtype=float)))
            if not np.isfinite(self.fallback_herd_size_):
                self.fallback_herd_size_ = 1.0

        self.positive_rate_ = float(y_location.mean()) if len(y_location) else 0.0

        if self.log_training_info:
            LOGGER.info(
                "Fold %s MLX baseline fit: rows=%s positives=%s features=%s herd_type_classes=%s",
                context.fold_id,
                len(features),
                positive_count,
                features.shape[1],
                int(positive_types.nunique(dropna=True)),
            )

        mlx_api = self._load_mlx_boosting()
        XGBoostClassifier = mlx_api["XGBoostClassifier"]
        XGBoostRegressor = mlx_api["XGBoostRegressor"]

        self._fit_location_model(XGBoostClassifier, X, y_location.to_numpy(dtype=np.int32), context)
        self._fit_type_model(XGBoostClassifier, X, y_type, positive_mask, context)
        self._fit_size_model(XGBoostRegressor, X, y_size, positive_mask, context)
        return self

    def predict(self, features: pd.DataFrame, context: FoldContext) -> PredictionBundle:
        """Predict all required outputs for every validation row."""

        X = self._features_to_numpy(features, expected_columns=self.feature_columns_)
        n_rows = len(features)

        location_score = self._predict_location_score(X, n_rows)
        herd_type_proba = self._predict_type_proba(X, features.index)
        herd_type_label = self._labels_from_type_proba(herd_type_proba, n_rows)
        herd_size = self._predict_herd_size(X, features.index)

        return PredictionBundle(
            location_score=pd.Series(location_score, index=features.index, dtype=float),
            herd_type_label=pd.Series(herd_type_label, index=features.index, dtype="string"),
            herd_type_proba=herd_type_proba,
            herd_size=herd_size,
            metadata={
                "model": "mlx_boosting_baseline_v1",
                "fold_id": context.fold_id,
                "type_classes": list(self.type_classes_),
            },
        )

    def _fit_location_model(
        self,
        classifier_cls: type,
        X: np.ndarray,
        y_location: np.ndarray,
        context: FoldContext,
    ) -> None:
        classes = np.unique(y_location)
        if len(classes) < 2:
            self.location_model = ConstantClassifier(label=int(classes[0]) if len(classes) else 0, probability=self.positive_rate_)
            return

        np.random.seed(self.random_seed + context.fold_id * 1009 + 1)
        params = self._merged_params(
            {
                "n_estimators": 60,
                "learning_rate": 0.1,
                "max_depth": 5,
                "min_samples_split": 20,
                "min_samples_leaf": 10,
                "min_child_weight": 5.0,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.0,
                "reg_alpha": 0.0,
                "gamma": 0.0,
                "n_bins": 128,
                "objective": "binary:logistic",
                "verbose": self.verbose,
            },
            "location_model_params",
            "location_params",
        )
        self.location_model = classifier_cls(**params)
        self.location_model.fit(X, y_location)

    def _fit_type_model(
        self,
        classifier_cls: type,
        X: np.ndarray,
        y_type: pd.Series,
        positive_mask: np.ndarray,
        context: FoldContext,
    ) -> None:
        train_mask = positive_mask & y_type.ne(NEGATIVE_LABEL).to_numpy()
        y_type_positive = y_type.iloc[np.flatnonzero(train_mask)].dropna().astype(str)
        self.type_classes_ = sorted(y_type_positive.unique().tolist())

        if len(self.type_classes_) < 2:
            label = self.type_classes_[0] if self.type_classes_ else self.fallback_herd_type_
            self.type_classes_ = [label]
            self.type_model = ConstantClassifier(label=label, probability=1.0)
            return

        label_to_code = {label: code for code, label in enumerate(self.type_classes_)}
        y_codes = y_type_positive.map(label_to_code).to_numpy(dtype=np.int32)
        X_positive = X[train_mask]

        np.random.seed(self.random_seed + context.fold_id * 1009 + 2)
        params = self._merged_params(
            {
                "n_estimators": 50,
                "learning_rate": 0.1,
                "max_depth": 4,
                "min_samples_split": 10,
                "min_samples_leaf": 5,
                "min_child_weight": 1.0,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.0,
                "reg_alpha": 0.0,
                "gamma": 0.0,
                "n_bins": 128,
                "objective": "multi:softmax",
                "verbose": self.verbose,
            },
            "type_model_params",
            "herd_type_model_params",
            "type_params",
        )
        self.type_model = classifier_cls(**params)
        self.type_model.fit(X_positive, y_codes)

    def _fit_size_model(
        self,
        regressor_cls: type,
        X: np.ndarray,
        y_size: pd.Series,
        positive_mask: np.ndarray,
        context: FoldContext,
    ) -> None:
        y_positive = y_size.iloc[np.flatnonzero(positive_mask)].clip(lower=0)
        if y_positive.empty:
            self.size_model = None
            return

        X_positive = X[positive_mask]
        y_log = np.log1p(y_positive.to_numpy(dtype=np.float32))

        np.random.seed(self.random_seed + context.fold_id * 1009 + 3)
        params = self._merged_params(
            {
                "n_estimators": 80,
                "learning_rate": 0.08,
                "max_depth": 4,
                "min_samples_split": 10,
                "min_samples_leaf": 5,
                "min_child_weight": 1.0,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.0,
                "reg_alpha": 0.0,
                "gamma": 0.0,
                "n_bins": 128,
                "objective": "reg:squarederror",
                "base_score": float(np.mean(y_log)),
                "verbose": self.verbose,
            },
            "size_model_params",
            "herd_size_model_params",
            "size_params",
        )
        self.size_model = regressor_cls(**params)
        self.size_model.fit(X_positive, y_log)

    def _predict_location_score(self, X: np.ndarray, n_rows: int) -> np.ndarray:
        if isinstance(self.location_model, ConstantClassifier):
            return np.full(n_rows, self.positive_rate_, dtype=np.float32)

        proba = self._to_numpy(self.location_model.predict_proba(X))
        classes = self._to_numpy(self.location_model.classes_).astype(int).tolist()
        positive_idx = classes.index(1) if 1 in classes else proba.shape[1] - 1
        return np.asarray(proba[:, positive_idx], dtype=np.float32).clip(0.0, 1.0)

    def _predict_type_proba(self, X: np.ndarray, index: pd.Index) -> pd.DataFrame:
        if not self.type_classes_:
            self.type_classes_ = [self.fallback_herd_type_]

        if isinstance(self.type_model, ConstantClassifier) or self.type_model is None:
            proba = ConstantClassifier(self.type_classes_[0]).predict_proba(len(X), self.type_classes_)
        else:
            proba = self._to_numpy(self.type_model.predict_proba(X)).astype(np.float32)
            if proba.shape[1] != len(self.type_classes_):
                raise ValueError(
                    "Herd-type probability shape does not match fitted class labels: "
                    f"{proba.shape[1]} probabilities for {len(self.type_classes_)} labels"
                )
        return pd.DataFrame(proba, index=index, columns=self.type_classes_)

    def _labels_from_type_proba(self, proba: pd.DataFrame, n_rows: int) -> np.ndarray:
        if proba.empty:
            return np.full(n_rows, self.fallback_herd_type_, dtype=object)
        labels = proba.columns.to_numpy(dtype=object)
        return labels[np.asarray(proba.to_numpy().argmax(axis=1), dtype=int)]

    def _predict_herd_size(self, X: np.ndarray, index: pd.Index) -> pd.Series:
        if self.size_model is None:
            values = np.full(len(X), self.fallback_herd_size_, dtype=np.float32)
        else:
            pred_log = self._to_numpy(self.size_model.predict(X)).astype(np.float32)
            values = np.expm1(pred_log)
            values = np.nan_to_num(values, nan=self.fallback_herd_size_, posinf=self.fallback_herd_size_, neginf=0.0)
            values = np.clip(values, 0.0, None)
        return pd.Series(values, index=index, dtype=float)

    def _features_to_numpy(
        self,
        features: pd.DataFrame,
        *,
        expected_columns: tuple[str, ...] | None,
    ) -> np.ndarray:
        if not isinstance(features, pd.DataFrame):
            raise TypeError(f"features must be a pandas DataFrame, got {type(features)!r}")

        leaked = sorted(FORBIDDEN_FEATURE_COLUMNS.intersection(features.columns))
        if leaked:
            raise ValueError(f"Leakage-sensitive columns were passed as features: {leaked}")

        if expected_columns is not None and tuple(features.columns) != expected_columns:
            raise ValueError("Prediction feature columns do not match columns seen during fit")

        non_numeric = [
            column
            for column in features.columns
            if not pd.api.types.is_numeric_dtype(features[column])
        ]
        if non_numeric:
            raise TypeError(f"All features must be numeric; non-numeric columns: {non_numeric[:20]}")

        missing_counts = features.isna().sum()
        missing_counts = missing_counts[missing_counts.gt(0)]
        if not missing_counts.empty:
            raise ValueError(f"Features contain missing values: {missing_counts.head(20).to_dict()}")

        X = features.to_numpy(dtype=np.float32, copy=True)
        if not np.isfinite(X).all():
            raise ValueError("Features contain non-finite values")
        return X

    @staticmethod
    def _target_series(values: Any, index: pd.Index, name: str) -> pd.Series:
        if isinstance(values, pd.Series):
            if values.index.equals(index):
                return values.copy()
            if pd.Index(index).isin(values.index).all():
                return values.reindex(index)
            if len(values) == len(index):
                return pd.Series(values.to_numpy(), index=index, name=name)
            raise ValueError(f"Target {name!r} cannot be aligned to feature rows")
        return pd.Series(values, index=index, name=name)

    def _merged_params(self, defaults: dict[str, Any], *config_keys: str) -> dict[str, Any]:
        params = dict(defaults)
        for key in config_keys:
            params.update(dict(self.config.get(key, {}) or {}))
        return params

    @staticmethod
    def _majority_label(labels: pd.Series, default: str) -> str:
        labels = labels.dropna().astype(str)
        labels = labels[labels.ne(NEGATIVE_LABEL)]
        if labels.empty:
            return default
        return str(labels.value_counts().idxmax())

    @staticmethod
    def _to_numpy(values: Any) -> np.ndarray:
        return np.asarray(values)

    @staticmethod
    def _load_mlx_boosting() -> dict[str, type]:
        try:
            from mlx_boosting import XGBoostClassifier, XGBoostRegressor
        except ImportError as exc:
            raise ImportError(
                "mlx-boosting is required for farmguessr_models.mlx_boosting_baseline_v1. "
                "Install it with `pip install mlx-boosting` in the benchmark environment."
            ) from exc
        except Exception as exc:
            raise ImportError(
                "Failed to import mlx-boosting. Ensure mlx-boosting and MLX are installed "
                "and available on a supported Apple Silicon/Metal environment."
            ) from exc
        return {
            "XGBoostClassifier": XGBoostClassifier,
            "XGBoostRegressor": XGBoostRegressor,
        }
