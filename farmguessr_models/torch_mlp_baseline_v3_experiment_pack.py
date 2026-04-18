from __future__ import annotations

import logging
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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


FEATURE_FAMILY_RULES: OrderedDict[str, Callable[[str], bool]] = OrderedDict(
    [
        ("landcover_pct", lambda c: c.startswith("pct_")),
        ("landcover_entropy", lambda c: c.startswith("landcover_entropy")),
        ("population", lambda c: c == "population" or c.startswith("pop_")),
        ("elevation", lambda c: c.startswith("elev_")),
        ("slope", lambda c: c.startswith("slope_")),
        (
            "ruggedness",
            lambda c: c.startswith("terrain_ruggedness") or c.startswith("ruggedness_"),
        ),
        ("relief_tpi", lambda c: c.startswith("relief_") or c.startswith("tpi_")),
        (
            "road_distance",
            lambda c: c.startswith("dist_road")
            or c.startswith("dist_major_road")
            or c.startswith("dist_local_road")
            or c.startswith("dist_village"),
        ),
        (
            "hydrology_distance",
            lambda c: c.startswith("dist_stream")
            or c.startswith("dist_lake_reservoir")
            or c.startswith("dist_major_river"),
        ),
        (
            "density_builtup",
            lambda c: c.startswith("road_density")
            or c.startswith("major_road_density")
            or c.startswith("local_road_density")
            or c.startswith("drainage_density")
            or c.startswith("builtup_pct"),
        ),
        (
            "protected",
            lambda c: c.startswith("inside_protected_area") or c.startswith("dist_protected_area"),
        ),
        ("clc_onehot", lambda c: c.startswith("clc_code_")),
        ("road_class_onehot", lambda c: c.startswith("nearest_road_class_")),
    ]
)


EXPERIMENT_PRESETS: dict[str, dict[str, Any]] = {
    "exp01_focal_location": {
        "architecture": "shared_multitask",
        "presence_loss": "focal",
        "type_loss": "ce",
        "size_loss": "smoothl1",
        "use_uncertainty_weighting": True,
        "use_mae_pretrain": False,
        "use_residual_backbone": False,
        "use_feature_family_encoder": False,
        "epochs": 12,
        "learning_rate": 8e-4,
        "dropout": 0.15,
        "focal_gamma": 2.0,
        "focal_alpha": 0.75,
        "hidden_dims": (1024, 512, 256, 128),
    },
    "exp02_focal_plus_cb_type": {
        "architecture": "shared_multitask",
        "presence_loss": "focal",
        "type_loss": "class_balanced_focal",
        "size_loss": "smoothl1",
        "use_uncertainty_weighting": True,
        "use_mae_pretrain": False,
        "use_residual_backbone": False,
        "use_feature_family_encoder": False,
        "epochs": 12,
        "learning_rate": 8e-4,
        "dropout": 0.15,
        "focal_gamma": 2.0,
        "focal_alpha": 0.75,
        "class_balanced_beta": 0.999,
        "hidden_dims": (1024, 512, 256, 128),
    },
    "exp03_family_residual": {
        "architecture": "shared_multitask",
        "presence_loss": "focal",
        "type_loss": "class_balanced_ce",
        "size_loss": "smoothl1",
        "use_uncertainty_weighting": True,
        "use_mae_pretrain": False,
        "use_residual_backbone": True,
        "use_feature_family_encoder": True,
        "family_embedding_dim": 48,
        "epochs": 14,
        "learning_rate": 6e-4,
        "dropout": 0.10,
        "focal_gamma": 2.0,
        "focal_alpha": 0.75,
        "class_balanced_beta": 0.999,
        "hidden_dims": (768, 512, 256),
    },
    "exp04_two_stage_specialists": {
        "architecture": "two_stage_specialists",
        "presence_loss": "focal",
        "type_loss": "class_balanced_ce",
        "size_loss": "smoothl1",
        "use_uncertainty_weighting": False,
        "use_mae_pretrain": False,
        "use_residual_backbone": True,
        "use_feature_family_encoder": False,
        "epochs": 12,
        "learning_rate": 8e-4,
        "dropout": 0.10,
        "focal_gamma": 2.0,
        "focal_alpha": 0.75,
        "class_balanced_beta": 0.999,
        "hidden_dims": (1024, 512, 256, 128),
    },
    "exp05_gated_family_mlp": {
        "architecture": "shared_multitask",
        "presence_loss": "focal",
        "type_loss": "class_balanced_focal",
        "size_loss": "smoothl1",
        "use_uncertainty_weighting": True,
        "use_mae_pretrain": False,
        "use_residual_backbone": True,
        "use_feature_family_encoder": True,
        "use_family_gating": True,
        "family_embedding_dim": 64,
        "epochs": 14,
        "learning_rate": 6e-4,
        "dropout": 0.10,
        "focal_gamma": 2.0,
        "focal_alpha": 0.75,
        "class_balanced_beta": 0.999,
        "hidden_dims": (768, 512, 256),
    },
}


def create_model(config: dict[str, Any]):
    config = dict(config or {})
    preset_name = str(config.pop("preset", "exp01_focal_location"))
    merged = dict(EXPERIMENT_PRESETS.get(preset_name, {}))
    merged.update(config)
    return TorchMLPExperimentModel(merged)


def create_model_exp01(config: dict[str, Any]):
    return create_model({"preset": "exp01_focal_location", **dict(config or {})})


def create_model_exp02(config: dict[str, Any]):
    return create_model({"preset": "exp02_focal_plus_cb_type", **dict(config or {})})


def create_model_exp03(config: dict[str, Any]):
    return create_model({"preset": "exp03_family_residual", **dict(config or {})})


def create_model_exp04(config: dict[str, Any]):
    return create_model({"preset": "exp04_two_stage_specialists", **dict(config or {})})


def create_model_exp05(config: dict[str, Any]):
    return create_model({"preset": "exp05_gated_family_mlp", **dict(config or {})})


def select_torch_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            torch.empty(1, device="mps")
            return torch.device("mps")
        except Exception:
            pass
    if torch.cuda.is_available():
        try:
            torch.empty(1, device="cuda")
            return torch.device("cuda")
        except Exception:
            pass
    return torch.device("cpu")


class BinaryFocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 0.75) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = float(alpha)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.reshape(-1)
        targets = targets.reshape(-1).float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        loss = alpha_t * (1.0 - pt).pow(self.gamma) * bce
        return loss.mean()


class ClassBalancedCrossEntropyLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights.float())

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets.long(), weight=self.class_weights)


class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights.float())
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.long()
        ce = F.cross_entropy(logits, targets, weight=self.class_weights, reduction="none")
        pt = torch.exp(-ce)
        loss = (1.0 - pt).pow(self.gamma) * ce
        return loss.mean()


class HomoscedasticUncertaintyLoss(nn.Module):
    def __init__(self, initial_log_sigma: float = 0.0) -> None:
        super().__init__()
        self.log_sigmas = nn.Parameter(torch.full((3,), float(initial_log_sigma)))

    def forward(
        self,
        *,
        location_loss: torch.Tensor,
        herd_type_loss: torch.Tensor,
        herd_size_loss: torch.Tensor,
        active_tasks: tuple[bool, bool, bool],
    ) -> torch.Tensor:
        losses = torch.stack((location_loss, herd_type_loss, herd_size_loss))
        weighted = 0.5 * torch.exp(-2.0 * self.log_sigmas) * losses + self.log_sigmas
        mask = torch.tensor(active_tasks, dtype=torch.bool, device=weighted.device)
        return weighted[mask].sum()

    def detached_sigmas(self) -> dict[str, float]:
        sigmas = torch.exp(self.log_sigmas.detach()).cpu().tolist()
        return {"location": float(sigmas[0]), "herd_type": float(sigmas[1]), "herd_size": float(sigmas[2])}


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, hidden_mult: int = 2, dropout: float = 0.10) -> None:
        super().__init__()
        hidden_dim = int(dim * hidden_mult)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return residual + x


class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.dropout(x)
        return x


class FeatureFamilyEncoder(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        family_indices: dict[str, list[int]],
        embedding_dim: int,
        dropout: float,
        use_family_gating: bool,
    ) -> None:
        super().__init__()
        self.family_names = list(family_indices)
        self.family_indices = {name: torch.tensor(indices, dtype=torch.long) for name, indices in family_indices.items()}
        self.encoders = nn.ModuleDict()
        self.gates = nn.ParameterDict()
        for name, indices in family_indices.items():
            family_in_dim = len(indices)
            self.encoders[name] = nn.Sequential(
                MLPBlock(family_in_dim, embedding_dim, dropout),
                nn.Linear(embedding_dim, embedding_dim),
                nn.LayerNorm(embedding_dim),
                nn.GELU(),
            )
            if use_family_gating:
                self.gates[name] = nn.Parameter(torch.tensor(1.0))
        self.output_dim = max(1, len(self.family_names)) * embedding_dim
        self.use_family_gating = bool(use_family_gating)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for name in self.family_names:
            idx = self.family_indices[name].to(x.device)
            family_x = x.index_select(dim=1, index=idx)
            family_out = self.encoders[name](family_x)
            if self.use_family_gating:
                family_out = family_out * torch.sigmoid(self.gates[name])
            parts.append(family_out)
        return torch.cat(parts, dim=1)


class SharedMultitaskNetwork(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        num_herd_types: int,
        hidden_dims: tuple[int, ...],
        dropout: float,
        family_indices: dict[str, list[int]] | None,
        use_feature_family_encoder: bool,
        family_embedding_dim: int,
        use_family_gating: bool,
        use_residual_backbone: bool,
    ) -> None:
        super().__init__()
        if use_feature_family_encoder and family_indices:
            self.family_encoder = FeatureFamilyEncoder(
                input_dim=input_dim,
                family_indices=family_indices,
                embedding_dim=family_embedding_dim,
                dropout=dropout,
                use_family_gating=use_family_gating,
            )
            current_dim = self.family_encoder.output_dim
        else:
            self.family_encoder = None
            current_dim = input_dim

        layers: list[nn.Module] = []
        if use_residual_backbone:
            first_dim = hidden_dims[0]
            layers.append(MLPBlock(current_dim, first_dim, dropout))
            current_dim = first_dim
            for _ in hidden_dims[1:]:
                layers.append(ResidualBlock(current_dim, hidden_mult=2, dropout=dropout))
        else:
            for hidden_dim in hidden_dims:
                layers.append(MLPBlock(current_dim, hidden_dim, dropout))
                current_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)

        self.presence_branch = nn.Sequential(MLPBlock(current_dim, current_dim, dropout), nn.Linear(current_dim, 1))
        self.type_branch = nn.Sequential(MLPBlock(current_dim, current_dim, dropout), nn.Linear(current_dim, num_herd_types))
        self.size_branch = nn.Sequential(MLPBlock(current_dim, current_dim, dropout), nn.Linear(current_dim, 1))
        self.reconstruction_head = nn.Linear(current_dim, input_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.family_encoder is not None:
            x = self.family_encoder(x)
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encode(x)
        return {
            "presence_logits": self.presence_branch(z).squeeze(-1),
            "herd_type_logits": self.type_branch(z),
            "herd_size_pred": self.size_branch(z).squeeze(-1),
        }

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.reconstruction_head(z)


class SingleTaskNetwork(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        output_dim: int,
        hidden_dims: tuple[int, ...],
        dropout: float,
        family_indices: dict[str, list[int]] | None,
        use_feature_family_encoder: bool,
        family_embedding_dim: int,
        use_family_gating: bool,
        use_residual_backbone: bool,
    ) -> None:
        super().__init__()
        self.core = SharedMultitaskNetwork(
            input_dim=input_dim,
            num_herd_types=max(2, output_dim),
            hidden_dims=hidden_dims,
            dropout=dropout,
            family_indices=family_indices,
            use_feature_family_encoder=use_feature_family_encoder,
            family_embedding_dim=family_embedding_dim,
            use_family_gating=use_family_gating,
            use_residual_backbone=use_residual_backbone,
        )
        encoded_dim = hidden_dims[0] if use_residual_backbone else hidden_dims[-1]
        self.head = nn.Linear(encoded_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.core.encode(x)
        return self.head(z)


@dataclass
class TorchMLPExperimentModel:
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
    gradient_clip_norm: float = field(init=False)
    pretrain_epochs: int = field(init=False)
    pretrain_mask_ratio: float = field(init=False)
    pretrain_learning_rate: float = field(init=False)
    pretrain_weight_decay: float = field(init=False)
    prediction_chunk_rows: int = field(init=False)
    num_workers: int = field(init=False)
    log_training_info: bool = field(init=False)
    architecture: str = field(init=False)
    presence_loss_name: str = field(init=False)
    type_loss_name: str = field(init=False)
    size_loss_name: str = field(init=False)
    use_uncertainty_weighting: bool = field(init=False)
    use_mae_pretrain: bool = field(init=False)
    use_residual_backbone: bool = field(init=False)
    use_feature_family_encoder: bool = field(init=False)
    use_family_gating: bool = field(init=False)
    family_embedding_dim: int = field(init=False)
    focal_gamma: float = field(init=False)
    focal_alpha: float = field(init=False)
    class_balanced_beta: float = field(init=False)
    device_: torch.device = field(default_factory=select_torch_device, init=False)
    multitask_network_: SharedMultitaskNetwork | None = field(default=None, init=False)
    presence_network_: SingleTaskNetwork | None = field(default=None, init=False)
    type_network_: SingleTaskNetwork | None = field(default=None, init=False)
    size_network_: SingleTaskNetwork | None = field(default=None, init=False)
    uncertainty_loss_: HomoscedasticUncertaintyLoss | None = field(default=None, init=False)
    presence_criterion_: nn.Module | None = field(default=None, init=False)
    type_criterion_: nn.Module | None = field(default=None, init=False)
    size_criterion_: nn.Module | None = field(default=None, init=False)
    feature_columns_: tuple[str, ...] = field(default_factory=tuple, init=False)
    feature_mean_: np.ndarray | None = field(default=None, init=False)
    feature_scale_: np.ndarray | None = field(default=None, init=False)
    family_indices_: dict[str, list[int]] = field(default_factory=dict, init=False)
    type_classes_: list[str] = field(default_factory=list, init=False)
    fallback_herd_type_: str = field(default=DEFAULT_POSITIVE_HERD_TYPE, init=False)
    fallback_herd_size_: float = field(default=1.0, init=False)

    def __post_init__(self) -> None:
        self.config = dict(self.config or {})
        self.random_seed = int(self.config.get("random_seed", 42))
        self.hidden_dims = tuple(int(v) for v in self.config.get("hidden_dims", (1024, 512, 256, 128)))
        self.dropout = float(self.config.get("dropout", 0.15))
        self.epochs = int(self.config.get("epochs", 12))
        self.batch_size = int(self.config.get("batch_size", 16384))
        self.optimizer_name = str(self.config.get("optimizer", "adamw")).lower()
        self.scheduler_name = str(self.config.get("scheduler", "cosine")).lower()
        self.learning_rate = float(self.config.get("learning_rate", 8e-4))
        self.weight_decay = float(self.config.get("weight_decay", 5e-3))
        self.gradient_clip_norm = float(self.config.get("gradient_clip_norm", 5.0))
        self.pretrain_epochs = int(self.config.get("pretrain_epochs", 3))
        self.pretrain_mask_ratio = float(self.config.get("pretrain_mask_ratio", 0.40))
        self.pretrain_learning_rate = float(self.config.get("pretrain_learning_rate", self.learning_rate))
        self.pretrain_weight_decay = float(self.config.get("pretrain_weight_decay", self.weight_decay))
        self.prediction_chunk_rows = int(self.config.get("prediction_chunk_rows", 50_000))
        self.num_workers = int(self.config.get("num_workers", 0))
        self.log_training_info = bool(self.config.get("log_training_info", True))
        self.architecture = str(self.config.get("architecture", "shared_multitask"))
        self.presence_loss_name = str(self.config.get("presence_loss", "focal")).lower()
        self.type_loss_name = str(self.config.get("type_loss", "ce")).lower()
        self.size_loss_name = str(self.config.get("size_loss", "smoothl1")).lower()
        self.use_uncertainty_weighting = bool(self.config.get("use_uncertainty_weighting", True))
        self.use_mae_pretrain = bool(self.config.get("use_mae_pretrain", False))
        self.use_residual_backbone = bool(self.config.get("use_residual_backbone", False))
        self.use_feature_family_encoder = bool(self.config.get("use_feature_family_encoder", False))
        self.use_family_gating = bool(self.config.get("use_family_gating", False))
        self.family_embedding_dim = int(self.config.get("family_embedding_dim", 48))
        self.focal_gamma = float(self.config.get("focal_gamma", 2.0))
        self.focal_alpha = float(self.config.get("focal_alpha", 0.75))
        self.class_balanced_beta = float(self.config.get("class_balanced_beta", 0.999))

    def fit(self, features: pd.DataFrame, targets: TargetBundle, context: FoldContext) -> "TorchMLPExperimentModel":
        self._set_random_seed(context.fold_id)
        self.feature_columns_ = tuple(features.columns)
        self.family_indices_ = self._build_feature_family_indices(self.feature_columns_)
        X = self._features_to_numpy(features, expected_columns=None)
        X = self._fit_transform_features(X)

        y_present = self._target_series(targets.location, features.index, "location").astype(int)
        y_type = self._target_series(targets.herd_type, features.index, "herd_type").astype("string")
        y_size = pd.to_numeric(self._target_series(targets.herd_size, features.index, "herd_size"), errors="coerce").fillna(0.0).clip(lower=0.0)
        y_size_log = np.log1p(y_size.to_numpy(dtype=np.float32))

        positive_mask = y_present.eq(1).to_numpy(dtype=bool)
        positive_count = int(positive_mask.sum())
        positive_types = y_type.iloc[np.flatnonzero(positive_mask & y_type.fillna(NEGATIVE_LABEL).ne(NEGATIVE_LABEL).to_numpy(dtype=bool))]
        self.type_classes_ = sorted(positive_types.dropna().astype(str).unique().tolist()) or [self.fallback_herd_type_]
        self.fallback_herd_type_ = self._majority_label(positive_types, self.fallback_herd_type_)
        positive_sizes = y_size.iloc[np.flatnonzero(positive_mask)]
        if not positive_sizes.empty:
            self.fallback_herd_size_ = float(np.nanmedian(positive_sizes.to_numpy(dtype=float)))
            if not np.isfinite(self.fallback_herd_size_):
                self.fallback_herd_size_ = 1.0
        y_type_codes = self._encode_herd_types(y_type)

        self.presence_criterion_ = self._make_presence_criterion()
        class_weights = self._make_type_class_weights(y_type_codes[positive_mask])
        self.type_criterion_ = self._make_type_criterion(class_weights)
        self.size_criterion_ = nn.SmoothL1Loss() if self.size_loss_name == "smoothl1" else nn.MSELoss()

        if self.log_training_info:
            LOGGER.info(
                "Fold %s fit: rows=%s positives=%s features=%s architecture=%s presence_loss=%s type_loss=%s residual=%s family_encoder=%s",
                context.fold_id,
                len(X),
                positive_count,
                X.shape[1],
                self.architecture,
                self.presence_loss_name,
                self.type_loss_name,
                self.use_residual_backbone,
                self.use_feature_family_encoder,
            )

        if self.architecture == "two_stage_specialists":
            self._fit_two_stage(X, y_present.to_numpy(dtype=np.float32), y_type_codes, y_size_log, positive_mask, context)
        else:
            self._fit_shared_multitask(X, y_present.to_numpy(dtype=np.float32), y_type_codes, y_size_log, context)
        return self

    def predict(self, features: pd.DataFrame, context: FoldContext) -> PredictionBundle:
        X = self._features_to_numpy(features, expected_columns=self.feature_columns_)
        X = self._transform_features(X)

        if self.architecture == "two_stage_specialists":
            location_score = self._predict_presence_single(self.presence_network_, X)
            herd_type_proba = self._predict_type_single(self.type_network_, X, features.index)
            herd_size = self._predict_size_single(self.size_network_, X)
        else:
            if self.multitask_network_ is None:
                raise RuntimeError("Model must be fitted before predict")
            location_score, herd_type_proba, herd_size = self._predict_multitask(X, features.index)

        herd_type_label = self._labels_from_type_proba(herd_type_proba, len(features))
        metadata = {
            "model": "torch_mlp_experiment_pack",
            "preset": self.config.get("preset", "custom"),
            "architecture": self.architecture,
            "presence_loss": self.presence_loss_name,
            "type_loss": self.type_loss_name,
            "feature_family_encoder": self.use_feature_family_encoder,
            "residual_backbone": self.use_residual_backbone,
            "fold_id": context.fold_id,
            "type_classes": list(self.type_classes_),
            "device": str(self.device_),
        }
        if self.uncertainty_loss_ is not None:
            metadata["loss_sigmas"] = self.uncertainty_loss_.detached_sigmas()
        return PredictionBundle(
            location_score=pd.Series(location_score, index=features.index, dtype=float),
            herd_type_label=pd.Series(herd_type_label, index=features.index, dtype="string"),
            herd_type_proba=herd_type_proba,
            herd_size=pd.Series(herd_size, index=features.index, dtype=float),
            metadata=metadata,
        )

    def _fit_shared_multitask(
        self,
        X: np.ndarray,
        y_present: np.ndarray,
        y_type_codes: np.ndarray,
        y_size_log: np.ndarray,
        context: FoldContext,
    ) -> None:
        self.multitask_network_ = SharedMultitaskNetwork(
            input_dim=X.shape[1],
            num_herd_types=len(self.type_classes_),
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            family_indices=self.family_indices_,
            use_feature_family_encoder=self.use_feature_family_encoder,
            family_embedding_dim=self.family_embedding_dim,
            use_family_gating=self.use_family_gating,
            use_residual_backbone=self.use_residual_backbone,
        ).to(self.device_)
        if self.use_uncertainty_weighting:
            self.uncertainty_loss_ = HomoscedasticUncertaintyLoss(
                initial_log_sigma=float(self.config.get("initial_log_sigma", 0.0))
            ).to(self.device_)
        else:
            self.uncertainty_loss_ = None

        if self.use_mae_pretrain and self.pretrain_epochs > 0:
            self._pretrain_masked_autoencoder(self.multitask_network_, X, context)

        dataset = TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(y_present.astype(np.float32)),
            torch.from_numpy(y_size_log.astype(np.float32)),
            torch.from_numpy(y_type_codes.astype(np.int64)),
        )
        loader = self._make_loader(dataset, context, seed_offset=0)
        optimizer = self._make_optimizer([*self.multitask_network_.parameters(), *([] if self.uncertainty_loss_ is None else self.uncertainty_loss_.parameters())], self.learning_rate, self.weight_decay)
        scheduler = self._make_scheduler(optimizer, total_steps=max(1, len(loader) * self.epochs))

        self.multitask_network_.train()
        for _ in range(max(1, self.epochs)):
            for batch_features, batch_present, batch_size_log, batch_type in loader:
                batch_features = batch_features.to(self.device_, non_blocking=True)
                batch_present = batch_present.to(self.device_, non_blocking=True)
                batch_size_log = batch_size_log.to(self.device_, non_blocking=True)
                batch_type = batch_type.to(self.device_, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                outputs = self.multitask_network_(batch_features)
                losses = self._compute_multitask_losses(outputs, batch_present, batch_type, batch_size_log)
                total_loss = losses["total_loss"]
                if not torch.isfinite(total_loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                total_loss.backward()
                self._clip_gradients([*self.multitask_network_.parameters(), *([] if self.uncertainty_loss_ is None else self.uncertainty_loss_.parameters())])
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

    def _fit_two_stage(
        self,
        X: np.ndarray,
        y_present: np.ndarray,
        y_type_codes: np.ndarray,
        y_size_log: np.ndarray,
        positive_mask: np.ndarray,
        context: FoldContext,
    ) -> None:
        self.presence_network_ = SingleTaskNetwork(
            input_dim=X.shape[1],
            output_dim=1,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            family_indices=self.family_indices_,
            use_feature_family_encoder=self.use_feature_family_encoder,
            family_embedding_dim=self.family_embedding_dim,
            use_family_gating=self.use_family_gating,
            use_residual_backbone=self.use_residual_backbone,
        ).to(self.device_)
        self.type_network_ = SingleTaskNetwork(
            input_dim=X.shape[1],
            output_dim=len(self.type_classes_),
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            family_indices=self.family_indices_,
            use_feature_family_encoder=self.use_feature_family_encoder,
            family_embedding_dim=self.family_embedding_dim,
            use_family_gating=self.use_family_gating,
            use_residual_backbone=self.use_residual_backbone,
        ).to(self.device_)
        self.size_network_ = SingleTaskNetwork(
            input_dim=X.shape[1],
            output_dim=1,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            family_indices=self.family_indices_,
            use_feature_family_encoder=self.use_feature_family_encoder,
            family_embedding_dim=self.family_embedding_dim,
            use_family_gating=self.use_family_gating,
            use_residual_backbone=self.use_residual_backbone,
        ).to(self.device_)

        presence_ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y_present.astype(np.float32)))
        self._train_single_task_binary(self.presence_network_, presence_ds, context, seed_offset=0)

        pos_X = X[positive_mask]
        pos_type = y_type_codes[positive_mask]
        pos_size = y_size_log[positive_mask]
        type_ds = TensorDataset(torch.from_numpy(pos_X), torch.from_numpy(pos_type.astype(np.int64)))
        size_ds = TensorDataset(torch.from_numpy(pos_X), torch.from_numpy(pos_size.astype(np.float32)))
        self._train_single_task_multiclass(self.type_network_, type_ds, context, seed_offset=17)
        self._train_single_task_regression(self.size_network_, size_ds, context, seed_offset=31)

    def _train_single_task_binary(self, network: SingleTaskNetwork, dataset: TensorDataset, context: FoldContext, seed_offset: int) -> None:
        loader = self._make_loader(dataset, context, seed_offset)
        optimizer = self._make_optimizer(network.parameters(), self.learning_rate, self.weight_decay)
        scheduler = self._make_scheduler(optimizer, total_steps=max(1, len(loader) * self.epochs))
        criterion = self.presence_criterion_
        assert criterion is not None
        network.train()
        for _ in range(max(1, self.epochs)):
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device_)
                batch_y = batch_y.to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                logits = network(batch_x).reshape(-1)
                loss = criterion(logits, batch_y)
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                self._clip_gradients(network.parameters())
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

    def _train_single_task_multiclass(self, network: SingleTaskNetwork, dataset: TensorDataset, context: FoldContext, seed_offset: int) -> None:
        loader = self._make_loader(dataset, context, seed_offset)
        optimizer = self._make_optimizer(network.parameters(), self.learning_rate, self.weight_decay)
        scheduler = self._make_scheduler(optimizer, total_steps=max(1, len(loader) * self.epochs))
        criterion = self.type_criterion_
        assert criterion is not None
        network.train()
        for _ in range(max(1, self.epochs)):
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device_)
                batch_y = batch_y.to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                logits = network(batch_x)
                loss = criterion(logits, batch_y)
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                self._clip_gradients(network.parameters())
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

    def _train_single_task_regression(self, network: SingleTaskNetwork, dataset: TensorDataset, context: FoldContext, seed_offset: int) -> None:
        loader = self._make_loader(dataset, context, seed_offset)
        optimizer = self._make_optimizer(network.parameters(), self.learning_rate, self.weight_decay)
        scheduler = self._make_scheduler(optimizer, total_steps=max(1, len(loader) * self.epochs))
        criterion = self.size_criterion_
        assert criterion is not None
        network.train()
        for _ in range(max(1, self.epochs)):
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device_)
                batch_y = batch_y.to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                preds = network(batch_x).reshape(-1)
                loss = criterion(preds, batch_y)
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                self._clip_gradients(network.parameters())
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

    def _compute_multitask_losses(
        self,
        outputs: dict[str, torch.Tensor],
        batch_present: torch.Tensor,
        batch_type: torch.Tensor,
        batch_size_log: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        assert self.presence_criterion_ is not None
        assert self.type_criterion_ is not None
        assert self.size_criterion_ is not None

        presence_logits = outputs["presence_logits"].reshape(-1)
        herd_type_logits = outputs["herd_type_logits"]
        herd_size_pred = outputs["herd_size_pred"].reshape(-1)

        presence_loss = self.presence_criterion_(presence_logits, batch_present)
        positive_mask = batch_present.eq(1.0)
        num_positive = int(positive_mask.sum().item())
        if num_positive > 0:
            type_loss = self.type_criterion_(herd_type_logits[positive_mask], batch_type[positive_mask])
            size_loss = self.size_criterion_(herd_size_pred[positive_mask], batch_size_log[positive_mask])
        else:
            type_loss = herd_type_logits.sum() * 0.0
            size_loss = herd_size_pred.sum() * 0.0

        if self.uncertainty_loss_ is not None:
            total_loss = self.uncertainty_loss_(
                location_loss=presence_loss,
                herd_type_loss=type_loss,
                herd_size_loss=size_loss,
                active_tasks=(True, num_positive > 0, num_positive > 0),
            )
        else:
            total_loss = presence_loss + type_loss + size_loss
        return {
            "total_loss": total_loss,
            "presence_loss": presence_loss,
            "type_loss": type_loss,
            "size_loss": size_loss,
        }

    def _predict_multitask(self, X: np.ndarray, index: pd.Index):
        assert self.multitask_network_ is not None
        location_chunks: list[np.ndarray] = []
        size_chunks: list[np.ndarray] = []
        type_chunks: list[np.ndarray] = []
        self.multitask_network_.eval()
        with torch.inference_mode():
            for start, end in self._row_slices(len(X), self.prediction_chunk_rows):
                batch = torch.from_numpy(X[start:end]).to(self.device_)
                outputs = self.multitask_network_(batch)
                loc = torch.sigmoid(outputs["presence_logits"].clamp(-20.0, 20.0)).cpu().numpy()
                type_proba = torch.softmax(outputs["herd_type_logits"].clamp(-20.0, 20.0), dim=1).cpu().numpy()
                size_log = outputs["herd_size_pred"].cpu().numpy()
                type_chunks.append(self._sanitize_probability_array(type_proba).astype(np.float32))
                size_chunks.append(np.clip(np.expm1(np.clip(np.nan_to_num(size_log, nan=0.0), 0.0, 20.0)), 0.0, None).astype(np.float32))
                location_chunks.append(loc.astype(np.float32))
        location_score = np.concatenate(location_chunks)
        herd_size = np.concatenate(size_chunks)
        herd_type_proba = pd.DataFrame(np.vstack(type_chunks), index=index, columns=self.type_classes_)
        return location_score, herd_type_proba, herd_size

    def _predict_presence_single(self, network: SingleTaskNetwork | None, X: np.ndarray) -> np.ndarray:
        assert network is not None
        chunks: list[np.ndarray] = []
        network.eval()
        with torch.inference_mode():
            for start, end in self._row_slices(len(X), self.prediction_chunk_rows):
                batch = torch.from_numpy(X[start:end]).to(self.device_)
                logits = network(batch).reshape(-1).clamp(-20.0, 20.0)
                chunks.append(torch.sigmoid(logits).cpu().numpy().astype(np.float32))
        return np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.float32)

    def _predict_type_single(self, network: SingleTaskNetwork | None, X: np.ndarray, index: pd.Index) -> pd.DataFrame:
        assert network is not None
        chunks: list[np.ndarray] = []
        network.eval()
        with torch.inference_mode():
            for start, end in self._row_slices(len(X), self.prediction_chunk_rows):
                batch = torch.from_numpy(X[start:end]).to(self.device_)
                logits = network(batch).clamp(-20.0, 20.0)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                chunks.append(self._sanitize_probability_array(probs).astype(np.float32))
        arr = np.vstack(chunks) if chunks else np.zeros((0, len(self.type_classes_)), dtype=np.float32)
        return pd.DataFrame(arr, index=index, columns=self.type_classes_)

    def _predict_size_single(self, network: SingleTaskNetwork | None, X: np.ndarray) -> np.ndarray:
        assert network is not None
        chunks: list[np.ndarray] = []
        network.eval()
        with torch.inference_mode():
            for start, end in self._row_slices(len(X), self.prediction_chunk_rows):
                batch = torch.from_numpy(X[start:end]).to(self.device_)
                preds = network(batch).reshape(-1).cpu().numpy()
                preds = np.clip(np.expm1(np.clip(np.nan_to_num(preds, nan=0.0), 0.0, 20.0)), 0.0, None)
                chunks.append(preds.astype(np.float32))
        return np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.float32)

    def _make_presence_criterion(self) -> nn.Module:
        if self.presence_loss_name == "focal":
            return BinaryFocalLoss(gamma=self.focal_gamma, alpha=self.focal_alpha)
        if self.presence_loss_name == "bce":
            return nn.BCEWithLogitsLoss()
        raise ValueError(f"Unsupported presence loss: {self.presence_loss_name!r}")

    def _make_type_criterion(self, class_weights: np.ndarray) -> nn.Module:
        weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=self.device_)
        if self.type_loss_name == "ce":
            return nn.CrossEntropyLoss()
        if self.type_loss_name == "class_balanced_ce":
            return ClassBalancedCrossEntropyLoss(weights_tensor)
        if self.type_loss_name == "class_balanced_focal":
            return ClassBalancedFocalLoss(weights_tensor, gamma=self.focal_gamma)
        raise ValueError(f"Unsupported type loss: {self.type_loss_name!r}")

    def _make_type_class_weights(self, positive_type_codes: np.ndarray) -> np.ndarray:
        if len(self.type_classes_) == 0:
            return np.ones((1,), dtype=np.float32)
        counts = np.bincount(positive_type_codes.astype(np.int64), minlength=len(self.type_classes_)).astype(np.float64)
        counts[counts <= 0] = 1.0
        effective_num = 1.0 - np.power(self.class_balanced_beta, counts)
        weights = (1.0 - self.class_balanced_beta) / np.maximum(effective_num, 1e-12)
        weights = weights / weights.mean()
        return weights.astype(np.float32)

    def _make_loader(self, dataset: TensorDataset, context: FoldContext, seed_offset: int) -> DataLoader:
        generator = torch.Generator()
        generator.manual_seed(self.random_seed + context.fold_id * 1009 + seed_offset)
        return DataLoader(
            dataset,
            batch_size=max(1, self.batch_size),
            shuffle=True,
            generator=generator,
            num_workers=max(0, self.num_workers),
            pin_memory=self.device_.type == "cuda",
        )

    def _make_optimizer(self, params, lr: float, weight_decay: float) -> torch.optim.Optimizer:
        params = list(params)
        if self.optimizer_name == "adamw":
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        if self.optimizer_name == "adam":
            return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        if self.optimizer_name == "radam":
            return torch.optim.RAdam(params, lr=lr, weight_decay=weight_decay)
        raise ValueError(f"Unsupported optimizer {self.optimizer_name!r}")

    def _make_scheduler(self, optimizer: torch.optim.Optimizer, total_steps: int):
        if self.scheduler_name in {"", "none", "constant"}:
            return None
        if self.scheduler_name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=self.learning_rate * 0.01)
        if self.scheduler_name == "onecycle":
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=self.learning_rate,
                total_steps=max(1, total_steps),
                pct_start=0.25,
                anneal_strategy="cos",
                div_factor=10.0,
                final_div_factor=100.0,
                cycle_momentum=False,
            )
        raise ValueError(f"Unsupported scheduler {self.scheduler_name!r}")

    def _pretrain_masked_autoencoder(self, network: SharedMultitaskNetwork, X: np.ndarray, context: FoldContext) -> None:
        dataset = TensorDataset(torch.from_numpy(X))
        loader = self._make_loader(dataset, context, seed_offset=99)
        optimizer = self._make_optimizer(network.parameters(), self.pretrain_learning_rate, self.pretrain_weight_decay)
        criterion = nn.MSELoss(reduction="none")
        network.train()
        for _ in range(max(1, self.pretrain_epochs)):
            for (batch_features,) in loader:
                batch_features = batch_features.to(self.device_)
                mask = self._sample_feature_mask(batch_features)
                masked_features = batch_features.masked_fill(mask, 0.0)
                optimizer.zero_grad(set_to_none=True)
                reconstructed = network.reconstruct(masked_features)
                loss = criterion(reconstructed, batch_features).masked_select(mask).mean()
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                self._clip_gradients(network.parameters())
                optimizer.step()

    def _sample_feature_mask(self, batch_features: torch.Tensor) -> torch.Tensor:
        mask = torch.rand_like(batch_features).lt(self.pretrain_mask_ratio)
        empty_rows = ~mask.any(dim=1)
        if bool(empty_rows.any().item()):
            row_indices = empty_rows.nonzero(as_tuple=True)[0]
            columns = torch.randint(0, batch_features.shape[1], (int(row_indices.numel()),), device=batch_features.device)
            mask[row_indices, columns] = True
        return mask

    def _clip_gradients(self, params) -> None:
        if self.gradient_clip_norm <= 0:
            return
        nn.utils.clip_grad_norm_(list(params), self.gradient_clip_norm)

    def _fit_transform_features(self, X: np.ndarray) -> np.ndarray:
        self.feature_mean_ = X.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.feature_scale_ = X.std(axis=0, dtype=np.float64).astype(np.float32)
        self.feature_scale_[self.feature_scale_ < 1e-6] = 1.0
        return self._transform_features(X)

    def _transform_features(self, X: np.ndarray) -> np.ndarray:
        if self.feature_mean_ is None or self.feature_scale_ is None:
            raise RuntimeError("Feature normalization statistics are not fitted")
        return ((X - self.feature_mean_) / self.feature_scale_).astype(np.float32, copy=False)

    def _features_to_numpy(self, features: pd.DataFrame, *, expected_columns: tuple[str, ...] | None) -> np.ndarray:
        self._validate_feature_frame(features, expected_columns=expected_columns)
        X = features.to_numpy(dtype=np.float32, copy=True)
        if not np.isfinite(X).all():
            raise ValueError("Features contain non-finite values")
        return X

    def _validate_feature_frame(self, features: pd.DataFrame, *, expected_columns: tuple[str, ...] | None) -> None:
        if not isinstance(features, pd.DataFrame):
            raise TypeError(f"features must be a pandas DataFrame, got {type(features)!r}")
        leaked = sorted(FORBIDDEN_FEATURE_COLUMNS.intersection(features.columns))
        if leaked:
            raise ValueError(f"Leakage-sensitive columns were passed as features: {leaked}")
        if expected_columns is not None and tuple(features.columns) != expected_columns:
            raise ValueError("Prediction feature columns do not match columns seen during fit")
        non_numeric = [col for col in features.columns if not pd.api.types.is_numeric_dtype(features[col])]
        if non_numeric:
            raise TypeError(f"All features must be numeric; non-numeric columns: {non_numeric[:20]}")
        missing_counts = features.isna().sum()
        missing_counts = missing_counts[missing_counts.gt(0)]
        if not missing_counts.empty:
            raise ValueError(f"Features contain missing values: {missing_counts.head(20).to_dict()}")

    def _encode_herd_types(self, y_type: pd.Series) -> np.ndarray:
        label_to_code = {label: code for code, label in enumerate(self.type_classes_)}
        codes = y_type.astype("string").astype(object).map(label_to_code).fillna(0)
        return codes.to_numpy(dtype=np.int64)

    def _build_feature_family_indices(self, columns: tuple[str, ...]) -> dict[str, list[int]]:
        assigned: set[int] = set()
        family_indices: dict[str, list[int]] = {}
        for family_name, rule in FEATURE_FAMILY_RULES.items():
            indices = [idx for idx, column in enumerate(columns) if idx not in assigned and rule(column)]
            if indices:
                family_indices[family_name] = indices
                assigned.update(indices)
        leftover = [idx for idx in range(len(columns)) if idx not in assigned]
        if leftover:
            family_indices["other"] = leftover
        return family_indices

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

    @staticmethod
    def _majority_label(labels: pd.Series, default: str) -> str:
        labels = labels.dropna().astype(str)
        labels = labels[labels.ne(NEGATIVE_LABEL)]
        if labels.empty:
            return default
        return str(labels.value_counts().idxmax())

    def _labels_from_type_proba(self, proba: pd.DataFrame, n_rows: int) -> np.ndarray:
        if proba.empty:
            return np.full(n_rows, self.fallback_herd_type_, dtype=object)
        labels = proba.columns.to_numpy(dtype=object)
        return labels[np.asarray(proba.to_numpy().argmax(axis=1), dtype=int)]

    @staticmethod
    def _sanitize_probability_array(proba: np.ndarray) -> np.ndarray:
        proba = np.nan_to_num(proba, nan=0.0, posinf=0.0, neginf=0.0)
        proba = np.clip(proba, 0.0, None)
        row_sums = proba.sum(axis=1, keepdims=True)
        bad_rows = (~np.isfinite(row_sums)) | (row_sums <= 0.0)
        if bad_rows.any():
            proba[bad_rows.reshape(-1), :] = 1.0 / max(1, proba.shape[1])
            row_sums = proba.sum(axis=1, keepdims=True)
        return proba / row_sums

    @staticmethod
    def _row_slices(n_rows: int, chunk_rows: int):
        chunk_rows = max(1, int(chunk_rows))
        for start in range(0, n_rows, chunk_rows):
            yield start, min(start + chunk_rows, n_rows)
