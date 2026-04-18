"""PyTorch MLP tabular baseline v4 for the FarmGuessr benchmark.

This version trains three independent specialist MLPs instead of one shared
multi-task network:

* presence model trained on all rows
* herd-type model trained on positive rows only
* herd-size model trained on positive rows only

* tabular/vector features only
* no convolutional layers
* no graph/topological features
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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

    return TorchMLPBaseline(config)


def select_torch_device() -> torch.device:
    """Select the preferred torch device in one explicit place.

    Apple Silicon MPS is preferred for this project, then CUDA, then CPU.
    Some torch builds can report MPS availability but fail on first tensor
    allocation, so availability is validated before selecting a device.
    """

    if _mps_is_available() and _device_is_usable(torch.device("mps")):
        return torch.device("mps")
    if torch.cuda.is_available() and _device_is_usable(torch.device("cuda")):
        return torch.device("cuda")
    return torch.device("cpu")


def _mps_is_available() -> bool:
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def _device_is_usable(device: torch.device) -> bool:
    try:
        torch.empty(1, device=device)
    except Exception as exc:
        LOGGER.warning("Torch device %s reported available but is not usable: %s", device, exc)
        return False
    return True


class TabularMLP(nn.Module):
    """Single-task MLP for one FarmGuessr prediction target."""

    def __init__(
        self,
        *,
        input_dim: int,
        output_dim: int,
        hidden_dims: tuple[int, ...] = (1024, 512, 512, 256, 128),
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if output_dim <= 0:
            raise ValueError(f"output_dim must be positive, got {output_dim}")

        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden_dim in hidden_dims:
            if hidden_dim <= 0:
                raise ValueError(f"hidden_dims must be positive, got {hidden_dims}")
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.Mish())
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            last_dim = hidden_dim

        self.network = nn.Sequential(*layers) if layers else nn.Identity()
        self.head = nn.Linear(last_dim, output_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return logits or regression values for feature tensor ``[batch, input_dim]``."""

        return self.head(self.network(features))


@dataclass
class TorchMLPBaseline:
    """Fold-local PyTorch MLP baseline using the FarmGuessr model interface."""

    config: dict[str, Any]
    random_seed: int = field(init=False)
    hidden_dims: tuple[int, ...] = field(init=False)
    dropout: float = field(init=False)
    epochs: int = field(init=False)
    batch_size: int = field(init=False)
    optimizer_name: str = field(init=False)
    scheduler_name: str = field(init=False)
    learning_rate: float = field(init=False)
    weight_decay: float = field(init=False)
    onecycle_div_factor: float = field(init=False)
    onecycle_final_div_factor: float = field(init=False)
    onecycle_pct_start: float = field(init=False)
    onecycle_cycle_momentum: bool = field(init=False)
    cosine_eta_min: float = field(init=False)
    gradient_clip_norm: float = field(init=False)
    presence_pos_weight_cap: float = field(init=False)
    prediction_chunk_rows: int = field(init=False)
    num_workers: int = field(init=False)
    log_training_info: bool = field(init=False)
    device_: torch.device = field(default_factory=select_torch_device, init=False)
    presence_network_: TabularMLP | None = field(default=None, init=False)
    herd_type_network_: TabularMLP | None = field(default=None, init=False)
    herd_size_network_: TabularMLP | None = field(default=None, init=False)
    presence_criterion_: nn.Module | None = field(default=None, init=False)
    feature_columns_: tuple[str, ...] = field(default_factory=tuple, init=False)
    feature_mean_: np.ndarray | None = field(default=None, init=False)
    feature_scale_: np.ndarray | None = field(default=None, init=False)
    type_classes_: list[str] = field(default_factory=list, init=False)
    fallback_herd_type_: str = field(default=DEFAULT_POSITIVE_HERD_TYPE, init=False)
    fallback_herd_size_: float = field(default=1.0, init=False)

    def __post_init__(self) -> None:
        self.config = dict(self.config or {})
        self.random_seed = int(self.config.get("random_seed", 42))
        self.hidden_dims = tuple(int(value) for value in self.config.get("hidden_dims", (1024, 512, 256, 128)))
        self.dropout = float(self.config.get("dropout", 0.20))
        self.epochs = int(self.config.get("epochs", 8))
        self.batch_size = int(self.config.get("batch_size", 16384))
        self.optimizer_name = str(self.config.get("optimizer", "adamw")).lower()
        self.scheduler_name = str(self.config.get("scheduler", "cosine")).lower()
        self.learning_rate = float(self.config.get("learning_rate", 1e-3))
        self.weight_decay = float(self.config.get("weight_decay", 5e-3))
        self.onecycle_div_factor = float(self.config.get("onecycle_div_factor", 10.0))
        self.onecycle_final_div_factor = float(self.config.get("onecycle_final_div_factor", 100.0))
        self.onecycle_pct_start = float(self.config.get("onecycle_pct_start", 0.25))
        self.onecycle_cycle_momentum = bool(self.config.get("onecycle_cycle_momentum", True))
        self.cosine_eta_min = float(self.config.get("cosine_eta_min", self.learning_rate * 0.01))
        self.gradient_clip_norm = float(self.config.get("gradient_clip_norm", 5.0))
        self.presence_pos_weight_cap = float(self.config.get("presence_pos_weight_cap", 3.0))
        self.prediction_chunk_rows = int(self.config.get("prediction_chunk_rows", 50_000))
        self.num_workers = int(self.config.get("num_workers", 13))
        self.log_training_info = bool(self.config.get("log_training_info", True))
        self.fallback_herd_type_ = str(self.config.get("default_herd_type", DEFAULT_POSITIVE_HERD_TYPE))
        self.fallback_herd_size_ = float(self.config.get("default_herd_size", 1.0))

    def fit(self, features: pd.DataFrame, targets: TargetBundle, context: FoldContext) -> "TorchMLPBaseline":
        """Fit the MLP from scratch for one benchmark fold."""

        self._set_random_seed(context.fold_id)
        self.feature_columns_ = tuple(features.columns)
        X = self._features_to_numpy(features, expected_columns=None)
        X = self._fit_transform_features(X)

        y_present = self._target_series(targets.location, features.index, "location").astype(int)
        y_type = self._target_series(targets.herd_type, features.index, "herd_type").astype("string")
        y_size = pd.to_numeric(
            self._target_series(targets.herd_size, features.index, "herd_size"),
            errors="coerce",
        ).fillna(0.0).clip(lower=0.0)

        positive_mask = y_present.eq(1).to_numpy()
        positive_count = int(positive_mask.sum())
        non_negative_type_mask = y_type.fillna(NEGATIVE_LABEL).ne(NEGATIVE_LABEL).to_numpy(dtype=bool)
        positive_types = y_type.iloc[np.flatnonzero(positive_mask & non_negative_type_mask)]
        self.type_classes_ = sorted(positive_types.dropna().astype(str).unique().tolist())
        if not self.type_classes_:
            self.type_classes_ = [self.fallback_herd_type_]
        self.fallback_herd_type_ = self._majority_label(positive_types, self.fallback_herd_type_)

        positive_sizes = y_size.iloc[np.flatnonzero(positive_mask)]
        if not positive_sizes.empty:
            self.fallback_herd_size_ = float(np.nanmedian(positive_sizes.to_numpy(dtype=float)))
            if not np.isfinite(self.fallback_herd_size_):
                self.fallback_herd_size_ = 1.0

        y_type_codes = self._encode_herd_types(y_type)
        y_size_log = np.log1p(y_size.to_numpy(dtype=np.float32))

        negative_count = len(y_present) - positive_count
        pos_weight_val = min(
            self.presence_pos_weight_cap,
            float(negative_count) / max(1.0, float(positive_count)),
        )
        self.presence_criterion_ = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=self.device_))

        if self.log_training_info:
            LOGGER.info(
                (
                    "Fold %s Torch MLP fit: rows=%s positives=%s features=%s "
                    "herd_type_classes=%s device=%s epochs=%s batch_size=%s "
                    "optimizer=%s scheduler=%s lr=%.2g soft_pos_weight=%.2f "
                    "training=three_specialist_mlps"
                ),
                context.fold_id,
                len(X),
                positive_count,
                X.shape[1],
                len(self.type_classes_),
                self.device_,
                self.epochs,
                self.batch_size,
                self.optimizer_name,
                self.scheduler_name,
                self.learning_rate,
                pos_weight_val,
            )

        self.presence_network_ = TabularMLP(
            input_dim=X.shape[1],
            output_dim=1,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device_)
        self.herd_type_network_ = TabularMLP(
            input_dim=X.shape[1],
            output_dim=len(self.type_classes_),
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device_) if positive_count > 0 else None
        self.herd_size_network_ = TabularMLP(
            input_dim=X.shape[1],
            output_dim=1,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device_) if positive_count > 0 else None

        self._fit_single_task_network(
            name="presence",
            network=self.presence_network_,
            X=X,
            y=y_present.to_numpy(dtype=np.float32),
            criterion=self.presence_criterion_,
            context=context,
            seed_offset=0,
        )
        if positive_count > 0:
            positive_indices = np.flatnonzero(positive_mask)
            if self.herd_type_network_ is not None:
                self._fit_single_task_network(
                    name="herd_type",
                    network=self.herd_type_network_,
                    X=X[positive_indices],
                    y=y_type_codes[positive_indices],
                    criterion=nn.CrossEntropyLoss(),
                    context=context,
                    seed_offset=101,
                )
            if self.herd_size_network_ is not None:
                self._fit_single_task_network(
                    name="herd_size",
                    network=self.herd_size_network_,
                    X=X[positive_indices],
                    y=y_size_log[positive_indices].astype(np.float32),
                    criterion=nn.SmoothL1Loss(),
                    context=context,
                    seed_offset=202,
                )
        return self

    def predict(self, features: pd.DataFrame, context: FoldContext) -> PredictionBundle:
        """Predict all required outputs for every validation row."""

        if self.presence_network_ is None:
            raise RuntimeError("Model must be fitted before predict()")
        X = self._features_to_numpy(features, expected_columns=self.feature_columns_)
        X = self._transform_features(X)

        location_chunks: list[np.ndarray] = []
        size_chunks: list[np.ndarray] = []
        type_proba_chunks: list[np.ndarray] = []

        self.presence_network_.eval()
        if self.herd_type_network_ is not None:
            self.herd_type_network_.eval()
        if self.herd_size_network_ is not None:
            self.herd_size_network_.eval()
        with torch.inference_mode():
            for start, end in self._row_slices(len(X), self.prediction_chunk_rows):
                batch = torch.from_numpy(X[start:end]).to(self.device_)
                presence_logits = torch.nan_to_num(
                    self.presence_network_(batch).squeeze(-1),
                    nan=0.0,
                    posinf=20.0,
                    neginf=-20.0,
                ).clamp(-20.0, 20.0)

                location = torch.sigmoid(presence_logits).detach().cpu().numpy()
                fallback_log_size = np.log1p(max(self.fallback_herd_size_, 0.0))
                if self.herd_size_network_ is not None:
                    size_log = self.herd_size_network_(batch).squeeze(-1).detach().cpu().numpy()
                else:
                    size_log = np.full(end - start, fallback_log_size, dtype=np.float32)
                if self.herd_type_network_ is not None:
                    type_logits = torch.nan_to_num(
                        self.herd_type_network_(batch),
                        nan=0.0,
                        posinf=20.0,
                        neginf=-20.0,
                    ).clamp(-20.0, 20.0)
                    type_proba = torch.softmax(type_logits, dim=1).detach().cpu().numpy()
                else:
                    type_proba = np.full(
                        (end - start, len(self.type_classes_)),
                        1.0 / max(1, len(self.type_classes_)),
                        dtype=np.float32,
                    )
                size_log = np.nan_to_num(
                    size_log,
                    nan=fallback_log_size,
                    posinf=fallback_log_size,
                    neginf=0.0,
                )
                size_log = np.clip(size_log, 0.0, 20.0)
                type_proba = self._sanitize_probability_array(type_proba)

                location_chunks.append(location.astype(np.float32))
                size_chunks.append(np.clip(np.expm1(size_log), 0.0, None).astype(np.float32))
                type_proba_chunks.append(type_proba.astype(np.float32))

        n_rows = len(features)
        location_score = np.concatenate(location_chunks) if location_chunks else np.zeros(0, dtype=np.float32)
        herd_size = np.concatenate(size_chunks) if size_chunks else np.zeros(0, dtype=np.float32)
        proba_array = (
            np.vstack(type_proba_chunks)
            if type_proba_chunks
            else np.zeros((0, len(self.type_classes_)), dtype=np.float32)
        )
        herd_type_proba = pd.DataFrame(proba_array, index=features.index, columns=self.type_classes_)
        herd_type_label = self._labels_from_type_proba(herd_type_proba, n_rows)

        return PredictionBundle(
            location_score=pd.Series(location_score, index=features.index, dtype=float),
            herd_type_label=pd.Series(herd_type_label, index=features.index, dtype="string"),
            herd_type_proba=herd_type_proba,
            herd_size=pd.Series(herd_size, index=features.index, dtype=float),
            metadata={
                "model": "torch_mlp_baseline_v4",
                "training": "three_specialist_mlps",
                "fold_id": context.fold_id,
                "type_classes": list(self.type_classes_),
                "device": str(self.device_),
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "has_type_specialist": self.herd_type_network_ is not None,
                "has_size_specialist": self.herd_size_network_ is not None,
            },
        )

    def _fit_transform_features(self, X: np.ndarray) -> np.ndarray:
        self.feature_mean_ = X.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = X.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale < 1e-6] = 1.0
        self.feature_scale_ = scale
        return self._transform_features(X)

    def _transform_features(self, X: np.ndarray) -> np.ndarray:
        if self.feature_mean_ is None or self.feature_scale_ is None:
            raise RuntimeError("Feature normalization statistics are not fitted")
        return ((X - self.feature_mean_) / self.feature_scale_).astype(np.float32, copy=False)

    def _sanitize_probability_array(self, proba: np.ndarray) -> np.ndarray:
        proba = np.nan_to_num(proba, nan=0.0, posinf=0.0, neginf=0.0)
        proba = np.clip(proba, 0.0, None)
        row_sums = proba.sum(axis=1, keepdims=True)
        bad_rows = (~np.isfinite(row_sums)) | (row_sums <= 0.0)
        if bad_rows.any():
            proba[bad_rows.reshape(-1), :] = 1.0 / max(1, len(self.type_classes_))
            row_sums = proba.sum(axis=1, keepdims=True)
        return (proba / row_sums).astype(np.float32, copy=False)

    def _fit_single_task_network(
        self,
        *,
        name: str,
        network: TabularMLP,
        X: np.ndarray,
        y: np.ndarray,
        criterion: nn.Module,
        context: FoldContext,
        seed_offset: int,
    ) -> None:
        dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        generator = torch.Generator()
        generator.manual_seed(self.random_seed + context.fold_id * 1009 + seed_offset)
        loader = DataLoader(
            dataset,
            batch_size=max(1, self.batch_size),
            shuffle=True,
            generator=generator,
            num_workers=max(0, self.num_workers),
            pin_memory=self.device_.type == "cuda",
        )

        optimizer = self._make_optimizer(network)
        scheduler = self._make_scheduler(optimizer, total_steps=max(1, len(loader) * max(1, self.epochs)))
        network.train()
        for _ in range(max(1, self.epochs)):
            for batch_features, batch_target in loader:
                batch_features = batch_features.to(self.device_, non_blocking=True)
                batch_target = batch_target.to(self.device_, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                prediction = network(batch_features)
                if name == "herd_type":
                    loss = criterion(prediction, batch_target.long())
                else:
                    loss = criterion(prediction.squeeze(-1), batch_target.float())
                if not torch.isfinite(loss):
                    LOGGER.warning(
                        "Skipping non-finite Torch MLP %s loss in fold %s: %s",
                        name,
                        context.fold_id,
                        float(loss.detach().cpu()),
                    )
                    optimizer.zero_grad(set_to_none=True)
                    continue
                loss.backward()
                if self.gradient_clip_norm > 0:
                    grad_norm = nn.utils.clip_grad_norm_(network.parameters(), self.gradient_clip_norm)
                    if not bool(torch.isfinite(grad_norm).item()):
                        LOGGER.warning(
                            "Skipping Torch MLP %s optimizer step with non-finite gradient norm in fold %s",
                            name,
                            context.fold_id,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        continue
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

    def _make_optimizer(self, network: nn.Module) -> torch.optim.Optimizer:
        params = network.parameters()
        if self.optimizer_name == "adamw":
            return torch.optim.AdamW(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        if self.optimizer_name == "adam":
            return torch.optim.Adam(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        if self.optimizer_name == "radam":
            return torch.optim.RAdam(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        raise ValueError(f"Unsupported optimizer {self.optimizer_name!r}")

    def _make_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_steps: int,
    ) -> torch.optim.lr_scheduler.LRScheduler | None:
        if self.scheduler_name in {"", "none", "constant"}:
            return None
        if self.scheduler_name == "onecycle":
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=self.learning_rate,
                total_steps=total_steps,
                pct_start=self.onecycle_pct_start,
                anneal_strategy="cos",
                cycle_momentum=self.onecycle_cycle_momentum,
                div_factor=self.onecycle_div_factor,
                final_div_factor=self.onecycle_final_div_factor,
            )
        if self.scheduler_name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=total_steps,
                eta_min=self.cosine_eta_min,
            )
        raise ValueError(f"Unsupported scheduler {self.scheduler_name!r}")

    def _encode_herd_types(self, y_type: pd.Series) -> np.ndarray:
        label_to_code = {label: code for code, label in enumerate(self.type_classes_)}
        codes = y_type.astype("string").astype(object).map(label_to_code).fillna(0)
        return codes.to_numpy(dtype=np.int64)

    def _features_to_numpy(
        self,
        features: pd.DataFrame,
        *,
        expected_columns: tuple[str, ...] | None,
    ) -> np.ndarray:
        self._validate_feature_frame(features, expected_columns=expected_columns)
        X = features.to_numpy(dtype=np.float32, copy=True)
        if not np.isfinite(X).all():
            raise ValueError("Features contain non-finite values")
        return X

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

    def _set_random_seed(self, fold_id: int) -> None:
        seed = self.random_seed + fold_id * 1009
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _labels_from_type_proba(self, proba: pd.DataFrame, n_rows: int) -> np.ndarray:
        if proba.empty:
            return np.full(n_rows, self.fallback_herd_type_, dtype=object)
        labels = proba.columns.to_numpy(dtype=object)
        return labels[np.asarray(proba.to_numpy().argmax(axis=1), dtype=int)]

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
