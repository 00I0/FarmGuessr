"""PyTorch MLP tabular baseline v3 for the FarmGuessr benchmark.

This version first pretrains a tabular masked autoencoder to reconstruct
randomly hidden landscape features, then fine-tunes the MLP heads for herd
prediction with homoscedastic uncertainty loss weighting.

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


@dataclass
class MultiTaskLossOutput:
    """Named components returned by the multi-task loss helper."""

    total_loss: torch.Tensor
    presence_loss: torch.Tensor
    herd_size_loss: torch.Tensor
    herd_type_loss: torch.Tensor
    num_positive: int


class HomoscedasticUncertaintyLoss(nn.Module):
    """Learn task loss scales via homoscedastic uncertainty.

    The learnable parameters are log sigmas for numerical stability:

        0.5 * exp(-2 * log_sigma_i) * L_i + log_sigma_i
    """

    def __init__(self, initial_log_sigma: float = 0.0) -> None:
        super().__init__()
        self.log_sigmas = nn.Parameter(torch.full((3,), float(initial_log_sigma)))

    def forward(
        self,
        *,
        location_loss: torch.Tensor,
        herd_type_loss: torch.Tensor,
        herd_size_loss: torch.Tensor,
        active_tasks: tuple[bool, bool, bool] = (True, True, True),
    ) -> torch.Tensor:
        losses = torch.stack((location_loss, herd_type_loss, herd_size_loss))
        weighted_terms = 0.5 * torch.exp(-2.0 * self.log_sigmas) * losses + self.log_sigmas
        active_mask = torch.tensor(active_tasks, dtype=torch.bool, device=weighted_terms.device)
        return weighted_terms[active_mask].sum()

    def detached_sigmas(self) -> dict[str, float]:
        sigmas = torch.exp(self.log_sigmas.detach()).cpu().tolist()
        return {
            "location": float(sigmas[0]),
            "herd_type": float(sigmas[1]),
            "herd_size": float(sigmas[2]),
        }


def compute_multitask_loss(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    *,
    uncertainty_loss: HomoscedasticUncertaintyLoss,
    presence_criterion: nn.Module | None = None,
    herd_size_criterion: nn.Module | None = None,
    herd_type_criterion: nn.Module | None = None,
) -> MultiTaskLossOutput:
    """Compute masked multi-task loss for the three FarmGuessr heads.

    Shapes:
        presence_logits: ``[batch]``
        herd_size_pred: ``[batch]`` on log1p herd-size scale
        herd_type_logits: ``[batch, num_herd_type_classes]``
        farm_present: ``[batch]`` with 0/1 values
        herd_size: ``[batch]`` on log1p herd-size scale
        herd_type: ``[batch]`` integer class IDs
    """

    if presence_criterion is None:
        presence_criterion = nn.BCEWithLogitsLoss()
    if herd_size_criterion is None:
        herd_size_criterion = nn.SmoothL1Loss()
    if herd_type_criterion is None:
        herd_type_criterion = nn.CrossEntropyLoss()

    presence_logits = outputs["presence_logits"].reshape(-1)
    herd_size_pred = outputs["herd_size_pred"].reshape(-1)
    herd_type_logits = outputs["herd_type_logits"]

    farm_present = targets["farm_present"].reshape(-1).float()
    herd_size_target = targets["herd_size"].reshape(-1).float()
    herd_type_target = targets["herd_type"].reshape(-1).long()

    presence_loss = presence_criterion(presence_logits, farm_present)
    positive_mask = farm_present.eq(1.0)
    num_positive = int(positive_mask.sum().item())

    if num_positive > 0:
        herd_size_loss = herd_size_criterion(
            herd_size_pred[positive_mask],
            herd_size_target[positive_mask],
        )
        herd_type_loss = herd_type_criterion(
            herd_type_logits[positive_mask],
            herd_type_target[positive_mask],
        )
    else:
        # Keep the zero tensors connected to the relevant heads, but with zero
        # derivative, so negative-only batches do not train size/type heads.
        herd_size_loss = herd_size_pred.sum() * 0.0
        herd_type_loss = herd_type_logits.sum() * 0.0

    total_loss = uncertainty_loss(
        location_loss=presence_loss,
        herd_type_loss=herd_type_loss,
        herd_size_loss=herd_size_loss,
        active_tasks=(True, num_positive > 0, num_positive > 0),
    )
    return MultiTaskLossOutput(
        total_loss=total_loss,
        presence_loss=presence_loss,
        herd_size_loss=herd_size_loss,
        herd_type_loss=herd_type_loss,
        num_positive=num_positive,
    )


class FarmGuessrMLP(nn.Module):
    """Shared representation MLP with early branches and reconstruction decoder."""

    def __init__(
        self,
        *,
        input_dim: int,
        num_herd_types: int,
        hidden_dims: tuple[int, ...] = (1024, 512, 512, 256, 128),
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if num_herd_types <= 0:
            raise ValueError(f"num_herd_types must be positive, got {num_herd_types}")

        for hidden_dim in hidden_dims:
            if hidden_dim <= 0:
                raise ValueError(f"hidden_dims must be positive, got {hidden_dims}")

        shared_dims = hidden_dims[:1]
        branch_dims = hidden_dims[1:]
        self.trunk, trunk_dim = self._make_mlp(input_dim, shared_dims, dropout)
        self.presence_branch, presence_dim = self._make_mlp(trunk_dim, branch_dims, dropout)
        self.herd_size_branch, herd_size_dim = self._make_mlp(trunk_dim, branch_dims, dropout)
        self.herd_type_branch, herd_type_dim = self._make_mlp(trunk_dim, branch_dims, dropout)
        self.presence_head = nn.Linear(presence_dim, 1)
        self.herd_size_head = nn.Linear(herd_size_dim, 1)
        self.herd_type_head = nn.Linear(herd_type_dim, num_herd_types)
        decoder_dims = tuple(reversed(branch_dims))
        self.reconstruction_decoder, reconstruction_dim = self._make_mlp(trunk_dim, decoder_dims, dropout)
        self.reconstruction_head = nn.Linear(reconstruction_dim, input_dim)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return all three heads for feature tensor ``[batch, input_dim]``."""

        trunk = self.trunk(features)
        presence_features = self.presence_branch(trunk)
        herd_size_features = self.herd_size_branch(trunk)
        herd_type_features = self.herd_type_branch(trunk)

        return {
            "presence_logits": self.presence_head(presence_features).squeeze(-1),
            "herd_size_pred": self.herd_size_head(herd_size_features).squeeze(-1),
            "herd_type_logits": self.herd_type_head(herd_type_features),
        }

    def reconstruct(self, masked_features: torch.Tensor) -> torch.Tensor:
        """Reconstruct normalized input features from masked feature rows."""

        trunk = self.trunk(masked_features)
        reconstruction_features = self.reconstruction_decoder(trunk)
        return self.reconstruction_head(reconstruction_features)

    @staticmethod
    def _make_mlp(
        input_dim: int,
        hidden_dims: tuple[int, ...],
        dropout: float,
    ) -> tuple[nn.Module, int]:
        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.Mish())
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            last_dim = hidden_dim
        return (nn.Sequential(*layers) if layers else nn.Identity()), last_dim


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
    pretrain_epochs: int = field(init=False)
    pretrain_mask_ratio: float = field(init=False)
    pretrain_learning_rate: float = field(init=False)
    pretrain_weight_decay: float = field(init=False)
    presence_pos_weight_cap: float = field(init=False)
    prediction_chunk_rows: int = field(init=False)
    num_workers: int = field(init=False)
    log_training_info: bool = field(init=False)
    device_: torch.device = field(default_factory=select_torch_device, init=False)
    network_: FarmGuessrMLP | None = field(default=None, init=False)
    uncertainty_loss_: HomoscedasticUncertaintyLoss | None = field(default=None, init=False)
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
        self.pretrain_epochs = int(self.config.get("pretrain_epochs", 3))
        self.pretrain_mask_ratio = float(self.config.get("pretrain_mask_ratio", 0.40))
        self.pretrain_learning_rate = float(self.config.get("pretrain_learning_rate", self.learning_rate))
        self.pretrain_weight_decay = float(self.config.get("pretrain_weight_decay", self.weight_decay))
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
                    "loss_weighting=homoscedastic_uncertainty pretrain_epochs=%s "
                    "pretrain_mask_ratio=%.2f"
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
                self.pretrain_epochs,
                self.pretrain_mask_ratio,
            )

        self.network_ = FarmGuessrMLP(
            input_dim=X.shape[1],
            num_herd_types=len(self.type_classes_),
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device_)
        self.uncertainty_loss_ = HomoscedasticUncertaintyLoss(
            initial_log_sigma=float(self.config.get("initial_log_sigma", 0.0))
        ).to(self.device_)

        if self.pretrain_epochs > 0:
            self._pretrain_masked_autoencoder(X, context)

        dataset = TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(y_present.to_numpy(dtype=np.float32)),
            torch.from_numpy(y_size_log.astype(np.float32)),
            torch.from_numpy(y_type_codes.astype(np.int64)),
        )
        generator = torch.Generator()
        generator.manual_seed(self.random_seed + context.fold_id * 1009)
        loader = DataLoader(
            dataset,
            batch_size=max(1, self.batch_size),
            shuffle=True,
            generator=generator,
            num_workers=max(0, self.num_workers),
            pin_memory=self.device_.type == "cuda",
        )

        optimizer = self._make_optimizer()
        scheduler = self._make_scheduler(optimizer, total_steps=max(1, len(loader) * max(1, self.epochs)))
        self.network_.train()
        for _ in range(max(1, self.epochs)):
            for batch_features, batch_present, batch_size_log, batch_type in loader:
                batch_features = batch_features.to(self.device_, non_blocking=True)
                batch_present = batch_present.to(self.device_, non_blocking=True)
                batch_size_log = batch_size_log.to(self.device_, non_blocking=True)
                batch_type = batch_type.to(self.device_, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                outputs = self.network_(batch_features)
                losses = compute_multitask_loss(
                    outputs,
                    {
                        "farm_present": batch_present,
                        "herd_size": batch_size_log,
                        "herd_type": batch_type,
                    },
                    uncertainty_loss=self.uncertainty_loss_,
                    presence_criterion=self.presence_criterion_,
                )
                if not torch.isfinite(losses.total_loss):
                    LOGGER.warning(
                        "Skipping non-finite Torch MLP loss in fold %s: %s",
                        context.fold_id,
                        float(losses.total_loss.detach().cpu()),
                    )
                    optimizer.zero_grad(set_to_none=True)
                    continue
                losses.total_loss.backward()
                if self.gradient_clip_norm > 0:
                    grad_norm = nn.utils.clip_grad_norm_(
                        [*self.network_.parameters(), *self.uncertainty_loss_.parameters()],
                        self.gradient_clip_norm,
                    )
                    if not bool(torch.isfinite(grad_norm).item()):
                        LOGGER.warning(
                            "Skipping Torch MLP optimizer step with non-finite gradient norm in fold %s",
                            context.fold_id,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        continue
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
        return self

    def predict(self, features: pd.DataFrame, context: FoldContext) -> PredictionBundle:
        """Predict all required outputs for every validation row."""

        if self.network_ is None:
            raise RuntimeError("Model must be fitted before predict()")
        X = self._features_to_numpy(features, expected_columns=self.feature_columns_)
        X = self._transform_features(X)

        location_chunks: list[np.ndarray] = []
        size_chunks: list[np.ndarray] = []
        type_proba_chunks: list[np.ndarray] = []

        self.network_.eval()
        with torch.inference_mode():
            for start, end in self._row_slices(len(X), self.prediction_chunk_rows):
                batch = torch.from_numpy(X[start:end]).to(self.device_)
                outputs = self.network_(batch)
                presence_logits = torch.nan_to_num(
                    outputs["presence_logits"],
                    nan=0.0,
                    posinf=20.0,
                    neginf=-20.0,
                ).clamp(-20.0, 20.0)
                type_logits = torch.nan_to_num(
                    outputs["herd_type_logits"],
                    nan=0.0,
                    posinf=20.0,
                    neginf=-20.0,
                ).clamp(-20.0, 20.0)

                location = torch.sigmoid(presence_logits).detach().cpu().numpy()
                size_log = outputs["herd_size_pred"].detach().cpu().numpy()
                type_proba = torch.softmax(type_logits, dim=1).detach().cpu().numpy()
                fallback_log_size = np.log1p(max(self.fallback_herd_size_, 0.0))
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
                "model": "torch_mlp_baseline_v3",
                "pretraining": "tabular_masked_autoencoder",
                "pretrain_epochs": self.pretrain_epochs,
                "pretrain_mask_ratio": self.pretrain_mask_ratio,
                "loss_weighting": "homoscedastic_uncertainty",
                "loss_sigmas": self.uncertainty_loss_.detached_sigmas() if self.uncertainty_loss_ is not None else {},
                "fold_id": context.fold_id,
                "type_classes": list(self.type_classes_),
                "device": str(self.device_),
                "epochs": self.epochs,
                "batch_size": self.batch_size,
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

    def _make_optimizer(self) -> torch.optim.Optimizer:
        if self.network_ is None:
            raise RuntimeError("Network is not initialized")
        if self.uncertainty_loss_ is None:
            raise RuntimeError("Uncertainty loss is not initialized")
        params = [*self.network_.parameters(), *self.uncertainty_loss_.parameters()]
        if self.optimizer_name == "adamw":
            return torch.optim.AdamW(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        if self.optimizer_name == "adam":
            return torch.optim.Adam(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        if self.optimizer_name == "radam":
            return torch.optim.RAdam(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        raise ValueError(f"Unsupported optimizer {self.optimizer_name!r}")

    def _pretrain_masked_autoencoder(self, X: np.ndarray, context: FoldContext) -> None:
        if self.network_ is None:
            raise RuntimeError("Network is not initialized")

        dataset = TensorDataset(torch.from_numpy(X))
        generator = torch.Generator()
        generator.manual_seed(self.random_seed + context.fold_id * 1009 + 17)
        loader = DataLoader(
            dataset,
            batch_size=max(1, self.batch_size),
            shuffle=True,
            generator=generator,
            num_workers=max(0, self.num_workers),
            pin_memory=self.device_.type == "cuda",
        )
        optimizer = self._make_pretrain_optimizer()
        criterion = nn.MSELoss(reduction="none")

        self.network_.train()
        for _ in range(max(1, self.pretrain_epochs)):
            for (batch_features,) in loader:
                batch_features = batch_features.to(self.device_, non_blocking=True)
                mask = self._sample_feature_mask(batch_features)
                masked_features = batch_features.masked_fill(mask, 0.0)

                optimizer.zero_grad(set_to_none=True)
                reconstructed = self.network_.reconstruct(masked_features)
                reconstruction_loss = criterion(reconstructed, batch_features)
                reconstruction_loss = reconstruction_loss.masked_select(mask).mean()
                if not torch.isfinite(reconstruction_loss):
                    LOGGER.warning(
                        "Skipping non-finite masked-autoencoder pretrain loss in fold %s: %s",
                        context.fold_id,
                        float(reconstruction_loss.detach().cpu()),
                    )
                    optimizer.zero_grad(set_to_none=True)
                    continue
                reconstruction_loss.backward()
                if self.gradient_clip_norm > 0:
                    grad_norm = nn.utils.clip_grad_norm_(self.network_.parameters(), self.gradient_clip_norm)
                    if not bool(torch.isfinite(grad_norm).item()):
                        LOGGER.warning(
                            "Skipping masked-autoencoder pretrain step with non-finite gradient norm in fold %s",
                            context.fold_id,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        continue
                optimizer.step()

    def _sample_feature_mask(self, batch_features: torch.Tensor) -> torch.Tensor:
        mask = torch.rand_like(batch_features).lt(self.pretrain_mask_ratio)
        empty_rows = ~mask.any(dim=1)
        if bool(empty_rows.any().item()):
            row_indices = empty_rows.nonzero(as_tuple=True)[0]
            columns = torch.randint(
                0,
                batch_features.shape[1],
                (int(row_indices.numel()),),
                device=batch_features.device,
            )
            mask[row_indices, columns] = True
        return mask

    def _make_pretrain_optimizer(self) -> torch.optim.Optimizer:
        if self.network_ is None:
            raise RuntimeError("Network is not initialized")
        if self.optimizer_name == "adamw":
            return torch.optim.AdamW(
                self.network_.parameters(),
                lr=self.pretrain_learning_rate,
                weight_decay=self.pretrain_weight_decay,
            )
        if self.optimizer_name == "adam":
            return torch.optim.Adam(
                self.network_.parameters(),
                lr=self.pretrain_learning_rate,
                weight_decay=self.pretrain_weight_decay,
            )
        if self.optimizer_name == "radam":
            return torch.optim.RAdam(
                self.network_.parameters(),
                lr=self.pretrain_learning_rate,
                weight_decay=self.pretrain_weight_decay,
            )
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
