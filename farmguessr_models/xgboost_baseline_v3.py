"""XGBoost tabular baseline for the FarmGuessr benchmark.

This model mirrors the three-component baseline shape used by the MLX version,
but uses plain XGBoost with histogram trees. It keeps all fitted state inside the
per-fold model instance created by the benchmark runner.
"""

from __future__ import annotations

import logging
import os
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

    return XGBoostBaselineV3(config)


@dataclass
class XGBoostBaselineV3:
    """Three-component XGBoost baseline (v3 heavily engineered).

    Components:
    * binary location classifier on all training rows
    * multiclass herd-type classifier on positive training rows only
    * log1p herd-size regressor on positive training rows only
    """

    config: dict[str, Any]
    random_seed: int = field(init=False)
    verbose: int = field(init=False)
    log_training_info: bool = field(init=False)
    show_progress: bool = field(init=False)
    cpu_threads: int = field(init=False)
    prediction_chunk_rows: int = field(init=False)
    use_quantile_dmatrix: bool = field(init=False)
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
        self.show_progress = bool(self.config.get("show_progress", True))
        self.cpu_threads = int(self.config.get("cpu_threads", max(1, (os.cpu_count() or 2) - 1)))
        self.prediction_chunk_rows = int(self.config.get("prediction_chunk_rows", 50_000))
        self.use_quantile_dmatrix = bool(self.config.get("use_quantile_dmatrix", True))
        self.fallback_herd_type_ = str(self.config.get("default_herd_type", DEFAULT_POSITIVE_HERD_TYPE))
        self.fallback_herd_size_ = float(self.config.get("default_herd_size", 1.0))



    def fit(self, features: pd.DataFrame, targets: TargetBundle, context: FoldContext) -> "XGBoostBaselineV3":
        """Fit all three fold-local components from scratch."""

        features = self._engineer_features(features)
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
                (
                    "Fold %s XGBoost baseline fit: rows=%s positives=%s features=%s "
                    "herd_type_classes=%s cpu_threads=%s prediction_chunk_rows=%s quantile_dmatrix=%s"
                ),
                context.fold_id,
                len(features),
                positive_count,
                features.shape[1],
                int(positive_types.nunique(dropna=True)),
                self.cpu_threads,
                self.prediction_chunk_rows,
                self.use_quantile_dmatrix,
            )

        xgb = self._load_xgboost()
        progress = self._make_progress(total=3, desc=f"fold {context.fold_id} xgboost fit", unit="model")
        try:
            self._fit_location_model(xgb, X, y_location.to_numpy(dtype=np.int32), context)
            self._progress_update(progress, "location")
            self._fit_type_model(xgb, X, y_type, positive_mask, context)
            self._progress_update(progress, "herd type")
            self._fit_size_model(xgb, X, y_size, positive_mask, context)
            self._progress_update(progress, "herd size")
        finally:
            if progress is not None:
                progress.close()
        return self

    def predict(self, features: pd.DataFrame, context: FoldContext) -> PredictionBundle:
        """Predict all required outputs for every validation row."""

        features = self._engineer_features(features)
        self._validate_feature_frame(features, expected_columns=self.feature_columns_)
        n_rows = len(features)
        location_score = np.empty(n_rows, dtype=np.float32)
        herd_size_values = np.empty(n_rows, dtype=np.float32)
        proba_chunks: list[np.ndarray] = []

        progress = self._make_progress(
            total=max(1, (n_rows + self.prediction_chunk_rows - 1) // self.prediction_chunk_rows),
            desc=f"fold {context.fold_id} xgboost predict",
            unit="chunk",
        )
        try:
            for start, end in self._row_slices(n_rows, self.prediction_chunk_rows):
                X_chunk = self._frame_to_numpy(features.iloc[start:end])
                location_score[start:end] = self._predict_location_score(X_chunk, end - start)
                proba_chunks.append(self._predict_type_proba_array(X_chunk))
                herd_size_values[start:end] = self._predict_herd_size_array(X_chunk)
                self._progress_update(progress)
        finally:
            if progress is not None:
                progress.close()

        proba_array = np.vstack(proba_chunks) if proba_chunks else np.zeros((0, len(self.type_classes_)), dtype=np.float32)
        herd_type_proba = pd.DataFrame(proba_array, index=features.index, columns=self.type_classes_)
        herd_type_label = self._labels_from_type_proba(herd_type_proba, n_rows)

        return PredictionBundle(
            location_score=pd.Series(location_score, index=features.index, dtype=float),
            herd_type_label=pd.Series(herd_type_label, index=features.index, dtype="string"),
            herd_type_proba=herd_type_proba,
            herd_size=pd.Series(herd_size_values, index=features.index, dtype=float),
            metadata={
                "model": "xgboost_baseline_v3",
                "fold_id": context.fold_id,
                "type_classes": list(self.type_classes_),
                "cpu_threads": self.cpu_threads,
                "prediction_chunk_rows": self.prediction_chunk_rows,
                "use_quantile_dmatrix": self.use_quantile_dmatrix,
            },
        )

    def _fit_location_model(self, xgb: Any, X: np.ndarray, y_location: np.ndarray, context: FoldContext) -> None:
        classes = np.unique(y_location)
        if len(classes) < 2:
            self.location_model = ("constant_location", self.positive_rate_)
            return

        params = self._merged_params(
            {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "tree_method": "hist",
                "max_depth": 8,
                "eta": 0.04,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 5.0,
                "scale_pos_weight": max(1.0, (1.0 - self.positive_rate_) / max(0.001, self.positive_rate_)),
                "lambda": 1.0,
                "alpha": 0.5,
                "gamma": 0.1,
                "max_bin": 256,
                "nthread": self.cpu_threads,
                "seed": self.random_seed + context.fold_id * 1009 + 1,
                "verbosity": self.verbose,
            },
            "location_model_params",
            "location_params",
        )
        num_boost_round = int(params.pop("num_boost_round", params.pop("n_estimators", 400)))
        dtrain = self._make_dmatrix(xgb, X, y_location, params)
        self.location_model = xgb.train(params, dtrain, num_boost_round=num_boost_round, verbose_eval=False)

    def _fit_type_model(
        self,
        xgb: Any,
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
            self.type_model = ("constant_type", label)
            return

        label_to_code = {label: code for code, label in enumerate(self.type_classes_)}
        y_codes = y_type_positive.map(label_to_code).to_numpy(dtype=np.int32)
        X_positive = X[train_mask]

        params = self._merged_params(
            {
                "objective": "multi:softprob",
                "eval_metric": "mlogloss",
                "num_class": len(self.type_classes_),
                "tree_method": "hist",
                "max_depth": 6,
                "eta": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 2.0,
                "lambda": 1.5,
                "alpha": 0.5,
                "gamma": 0.1,
                "max_bin": 256,
                "nthread": self.cpu_threads,
                "seed": self.random_seed + context.fold_id * 1009 + 2,
                "verbosity": self.verbose,
            },
            "type_model_params",
            "herd_type_model_params",
            "type_params",
        )
        num_boost_round = int(params.pop("num_boost_round", params.pop("n_estimators", 200)))
        dtrain = self._make_dmatrix(xgb, X_positive, y_codes, params)
        self.type_model = xgb.train(params, dtrain, num_boost_round=num_boost_round, verbose_eval=False)

    def _fit_size_model(
        self,
        xgb: Any,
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

        params = self._merged_params(
            {
                "objective": "reg:squarederror",
                "eval_metric": "rmse",
                "tree_method": "hist",
                "max_depth": 6,
                "eta": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 3.0,
                "lambda": 2.0,
                "alpha": 1.0,
                "gamma": 0.2,
                "max_bin": 256,
                "nthread": self.cpu_threads,
                "seed": self.random_seed + context.fold_id * 1009 + 3,
                "verbosity": self.verbose,
            },
            "size_model_params",
            "herd_size_model_params",
            "size_params",
        )
        num_boost_round = int(params.pop("num_boost_round", params.pop("n_estimators", 350)))
        dtrain = self._make_dmatrix(xgb, X_positive, y_log, params)
        self.size_model = xgb.train(params, dtrain, num_boost_round=num_boost_round, verbose_eval=False)

    def _predict_location_score(self, X: np.ndarray, n_rows: int) -> np.ndarray:
        if isinstance(self.location_model, tuple):
            return np.full(n_rows, float(self.location_model[1]), dtype=np.float32)

        xgb = self._load_xgboost()
        dmatrix = xgb.DMatrix(X)
        score = np.asarray(self.location_model.predict(dmatrix), dtype=np.float32)
        return score.reshape(-1).clip(0.0, 1.0)

    def _predict_type_proba_array(self, X: np.ndarray) -> np.ndarray:
        if not self.type_classes_:
            self.type_classes_ = [self.fallback_herd_type_]

        if isinstance(self.type_model, tuple) or self.type_model is None:
            proba = np.zeros((len(X), len(self.type_classes_)), dtype=np.float32)
            proba[:, 0] = 1.0
            return proba

        xgb = self._load_xgboost()
        raw = np.asarray(self.type_model.predict(xgb.DMatrix(X)), dtype=np.float32)
        if raw.ndim == 1:
            raw = raw.reshape(len(X), len(self.type_classes_))
        if raw.shape[1] != len(self.type_classes_):
            raise ValueError(
                "Herd-type probability shape does not match fitted class labels: "
                f"{raw.shape[1]} probabilities for {len(self.type_classes_)} labels"
            )
        return raw

    def _labels_from_type_proba(self, proba: pd.DataFrame, n_rows: int) -> np.ndarray:
        if proba.empty:
            return np.full(n_rows, self.fallback_herd_type_, dtype=object)
        labels = proba.columns.to_numpy(dtype=object)
        return labels[np.asarray(proba.to_numpy().argmax(axis=1), dtype=int)]

    def _predict_herd_size_array(self, X: np.ndarray) -> np.ndarray:
        if self.size_model is None:
            return np.full(len(X), self.fallback_herd_size_, dtype=np.float32)

        xgb = self._load_xgboost()
        pred_log = np.asarray(self.size_model.predict(xgb.DMatrix(X)), dtype=np.float32)
        values = np.expm1(pred_log)
        values = np.nan_to_num(values, nan=self.fallback_herd_size_, posinf=self.fallback_herd_size_, neginf=0.0)
        return np.clip(values, 0.0, None).astype(np.float32)

    def _make_dmatrix(self, xgb: Any, X: np.ndarray, y: np.ndarray, params: dict[str, Any]) -> Any:
        if self.use_quantile_dmatrix and hasattr(xgb, "QuantileDMatrix"):
            return xgb.QuantileDMatrix(X, label=y, max_bin=int(params.get("max_bin", 256)))
        return xgb.DMatrix(X, label=y)

    def _engineer_features(self, features: pd.DataFrame) -> pd.DataFrame:
        df = features.copy()
        vals = features.to_numpy(dtype=np.float32)
        df["_eng_mean"] = vals.mean(axis=1)
        df["_eng_std"] = vals.std(axis=1)
        df["_eng_min"] = vals.min(axis=1)
        df["_eng_max"] = vals.max(axis=1)
        df["_eng_median"] = np.median(vals, axis=1)
        df["_eng_range"] = df["_eng_max"] - df["_eng_min"]
        
        # Return cleanly replaced dataset
        return df.fillna(0.0).replace([np.inf, -np.inf], 0.0)

    def _features_to_numpy(
        self,
        features: pd.DataFrame,
        *,
        expected_columns: tuple[str, ...] | None,
    ) -> np.ndarray:
        self._validate_feature_frame(features, expected_columns=expected_columns)
        return self._frame_to_numpy(features)

    def _validate_feature_frame(
        self,
        features: pd.DataFrame,
        *,
        expected_columns: tuple[str, ...] | None,
    ) -> None:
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

    @staticmethod
    def _frame_to_numpy(features: pd.DataFrame) -> np.ndarray:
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
    def _row_slices(n_rows: int, chunk_rows: int):
        chunk_rows = max(1, int(chunk_rows))
        for start in range(0, n_rows, chunk_rows):
            yield start, min(start + chunk_rows, n_rows)

    def _make_progress(self, *, total: int, desc: str, unit: str):
        if not self.show_progress:
            return None
        try:
            from tqdm.auto import tqdm
        except ImportError:
            return None
        return tqdm(total=total, desc=desc, unit=unit, leave=False)

    @staticmethod
    def _progress_update(progress: Any, label: str | None = None) -> None:
        if progress is None:
            return
        if label is not None:
            progress.set_postfix_str(label)
        progress.update(1)

    @staticmethod
    def _load_xgboost() -> Any:
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError(
                "xgboost is required for farmguessr_models.xgboost_basline_v1. "
                "Install it with `pip install xgboost` in the benchmark environment."
            ) from exc
        return xgb
