"""Configuration dataclasses, YAML loader, and strict validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from food_spoilage.constants import STAGE_NAMES
from food_spoilage.exceptions import ConfigurationError

SUPPORTED_BACKBONES = ("efficientnet_b0", "mobilenet_v2", "densenet121")


@dataclass
class ProjectConfig:
    name: str = "food_spoilage_ensemble"
    seed: int = 42
    deterministic: bool = True
    device: str = "auto"
    output_dir: str = "outputs"


@dataclass
class AugmentationConfig:
    random_resized_crop_scale: list[float] = field(default_factory=lambda: [0.8, 1.0])
    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.2
    rotation_degrees: float = 15.0
    brightness_jitter: float = 0.1
    contrast_jitter: float = 0.1
    saturation_jitter: float = 0.0
    hue_jitter: float = 0.0


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    manifest_path: str = "data/manifests/master_manifest.csv"
    splits_path: str = "data/manifests/splits.csv"
    split_summary_path: str = "data/manifests/split_summary.json"
    dataset_metadata_path: str = "data/manifests/dataset_metadata.json"
    image_size: int = 224
    resize_strategy: str = "direct_bilinear"
    imagenet_mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    imagenet_std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])
    num_classes: int = 4
    class_names: dict[int, str] = field(default_factory=lambda: dict(STAGE_NAMES))
    split_ratios: dict[str, float] = field(
        default_factory=lambda: {"train": 0.70, "val": 0.15, "test": 0.15}
    )
    phash_hamming_threshold: int = 6
    num_workers: int = 0
    pin_memory: bool = True
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)


@dataclass
class ModelConfig:
    backbones: list[str] = field(default_factory=lambda: list(SUPPORTED_BACKBONES))
    pretrained: bool = True
    dropout: float = 0.35
    num_classes: int = 4
    freeze_backbone_epochs: int = 0


@dataclass
class TrainingConfig:
    optimizer: str = "adamw"
    lr: float = 1e-4
    weight_decay: float = 1e-2
    exclude_norm_and_bias_from_decay: bool = False
    scheduler: str = "cosine_annealing"
    t_max: int = 50
    eta_min: float = 1e-6
    batch_size: int = 32
    micro_batch_size: int = 16
    epochs: int = 50
    early_stopping_patience: int | None = 12
    loss: str = "cross_entropy"
    class_weighting: str = "none"
    label_smoothing: float = 0.0
    use_weighted_sampler: bool = False
    use_amp: bool = True
    grad_clip_norm: float | None = None
    checkpoint_metric: str = "val_macro_f1"


@dataclass
class EnsembleConfig:
    eps: float = 1e-6
    log_base: int = 2
    use_calibration: bool = True
    entropy_clip_min: float = 0.05
    abstention_entropy_threshold: float | None = 1.25
    abstention_min_confidence: float | None = 0.45


@dataclass
class ExplainabilityConfig:
    method: str = "gradcam_plus_plus"
    target_mode: str = "ensemble_predicted"
    compute_ensemble_heatmap: bool = True
    eps: float = 1e-7
    colormap: str = "jet"
    overlay_alpha: float = 0.45


@dataclass
class ShelfLifeConfig:
    rsl_base_hours: list[float] = field(default_factory=lambda: [168.0, 72.0, 24.0, 0.0])
    q10: float = 2.1
    t_ref_celsius: float = 4.0
    default_t_amb_celsius: float | None = None
    biological_warning_min_c: float = 0.0
    biological_warning_max_c: float = 50.0
    validation_status: str = "heuristic_unvalidated"


@dataclass
class EvaluationConfig:
    ece_bins: int = 15
    latency_warmup_runs: int = 10
    latency_timed_runs: int = 50


@dataclass
class FoodValidationConfig:
    enabled: bool = True
    checkpoint_path: str = "outputs/food_validator/best_food_validator.pt"
    food_accept_threshold: float = 0.72
    food_reject_threshold: float = 0.38
    uncertain_entropy_threshold: float = 0.78
    ood_uncertain_distance: float | None = None
    ood_reject_distance: float | None = None
    dropout: float = 0.25


@dataclass
class AppConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    explainability: ExplainabilityConfig = field(default_factory=ExplainabilityConfig)
    shelf_life: ShelfLifeConfig = field(default_factory=ShelfLifeConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    food_validation: FoodValidationConfig = field(default_factory=FoodValidationConfig)


def _merge_dataclass(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Expected mapping for {cls.__name__}, got {type(raw).__name__}.")
    kwargs: dict[str, Any] = {}
    for field_name in cls.__dataclass_fields__:
        if field_name in raw:
            val = raw[field_name]
            if field_name == "augmentation" and isinstance(val, dict):
                kwargs[field_name] = _merge_dataclass(AugmentationConfig, val)
            elif field_name == "class_names" and isinstance(val, dict):
                kwargs[field_name] = {int(k): str(v) for k, v in val.items()}
            else:
                kwargs[field_name] = val
    unknown = set(raw.keys()) - set(cls.__dataclass_fields__.keys())
    if unknown:
        raise ConfigurationError(f"Unknown configuration keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**kwargs)


def validate_config(cfg: AppConfig) -> None:
    """Validate scientific and engineering invariants across configuration sections."""
    if cfg.project.device not in ("auto", "cuda", "cpu"):
        raise ConfigurationError(f"Unsupported project.device: {cfg.project.device}")
    if cfg.data.image_size <= 0:
        raise ConfigurationError("data.image_size must be positive.")
    if cfg.data.resize_strategy not in ("direct_bilinear", "resize_256_center_crop"):
        raise ConfigurationError(f"Invalid data.resize_strategy: {cfg.data.resize_strategy}")
    if len(cfg.data.imagenet_mean) != 3 or len(cfg.data.imagenet_std) != 3:
        raise ConfigurationError("ImageNet mean and std must each have 3 channel values.")
    if any(s <= 0 for s in cfg.data.imagenet_std):
        raise ConfigurationError("data.imagenet_std values must be strictly positive.")
    if cfg.data.num_classes != 4 or cfg.models.num_classes != 4:
        raise ConfigurationError("Four freshness stages required (num_classes must equal 4).")
    if cfg.data.class_names != STAGE_NAMES:
        raise ConfigurationError(
            "data.class_names must match canonical STAGE_NAMES ordering across codebase, API, and UI."
        )

    ratios = cfg.data.split_ratios
    if set(ratios.keys()) != {"train", "val", "test"}:
        raise ConfigurationError("data.split_ratios must contain exact keys: train, val, test.")
    if any(v <= 0.0 for v in ratios.values()):
        raise ConfigurationError("All split ratios must be > 0.")
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ConfigurationError(f"data.split_ratios must sum to 1.0, got {sum(ratios.values())}.")

    for name in cfg.models.backbones:
        if name not in SUPPORTED_BACKBONES:
            raise ConfigurationError(
                f"Unsupported backbone '{name}'. Allowed: {SUPPORTED_BACKBONES}."
            )
    if not (0.0 <= cfg.models.dropout < 1.0):
        raise ConfigurationError(f"models.dropout must be in [0, 1), got {cfg.models.dropout}.")

    if cfg.training.batch_size <= 0 or cfg.training.micro_batch_size <= 0:
        raise ConfigurationError("batch_size and micro_batch_size must be positive.")
    if cfg.training.micro_batch_size > cfg.training.batch_size:
        raise ConfigurationError("micro_batch_size cannot exceed batch_size.")
    if cfg.training.batch_size % cfg.training.micro_batch_size != 0:
        raise ConfigurationError(
            "training.batch_size must be divisible by training.micro_batch_size."
        )
    if cfg.training.epochs <= 0 or cfg.training.t_max <= 0:
        raise ConfigurationError("training.epochs and training.t_max must be positive.")
    if cfg.training.scheduler == "cosine_annealing" and cfg.training.t_max != cfg.training.epochs:
        raise ConfigurationError(
            f"CosineAnnealingLR t_max ({cfg.training.t_max}) must equal epochs ({cfg.training.epochs}) "
            "to avoid unintended learning-rate rebound."
        )
    if cfg.training.lr <= 0 or cfg.training.eta_min < 0 or cfg.training.weight_decay < 0:
        raise ConfigurationError("Invalid learning rate, eta_min, or weight_decay.")
    if cfg.training.checkpoint_metric not in ("val_macro_f1", "val_loss"):
        raise ConfigurationError(
            f"Invalid training.checkpoint_metric: {cfg.training.checkpoint_metric}"
        )
    if cfg.training.class_weighting not in ("none", "inverse_frequency", "sqrt_inverse"):
        raise ConfigurationError(
            f"Invalid training.class_weighting: {cfg.training.class_weighting}. "
            "Allowed: 'none', 'inverse_frequency', or 'sqrt_inverse'."
        )
    if not (0.0 <= cfg.training.label_smoothing < 1.0):
        raise ConfigurationError(
            f"training.label_smoothing must lie in [0, 1), got {cfg.training.label_smoothing}."
        )

    if cfg.ensemble.eps <= 0.0 or cfg.ensemble.entropy_clip_min <= 0.0:
        raise ConfigurationError("ensemble.eps and ensemble.entropy_clip_min must be > 0.")
    if cfg.ensemble.log_base != 2:
        raise ConfigurationError("Shannon entropy requires base-2 logarithm (log_base=2).")

    if cfg.explainability.target_mode not in ("ensemble_predicted", "individual_predicted"):
        raise ConfigurationError(
            f"Invalid explainability.target_mode: {cfg.explainability.target_mode}"
        )
    if not (0.0 <= cfg.explainability.overlay_alpha <= 1.0):
        raise ConfigurationError("explainability.overlay_alpha must be in [0, 1].")

    if len(cfg.shelf_life.rsl_base_hours) != 4:
        raise ConfigurationError("shelf_life.rsl_base_hours must specify 4 stage baselines.")
    if any(h < 0.0 for h in cfg.shelf_life.rsl_base_hours):
        raise ConfigurationError("shelf_life.rsl_base_hours entries cannot be negative.")
    if cfg.shelf_life.q10 <= 0.0:
        raise ConfigurationError("shelf_life.q10 must be strictly positive.")
    if cfg.shelf_life.validation_status not in ("heuristic_unvalidated", "empirically_validated"):
        raise ConfigurationError(
            f"Invalid shelf_life.validation_status: {cfg.shelf_life.validation_status}"
        )
    if not (0.0 < cfg.food_validation.food_reject_threshold <= cfg.food_validation.food_accept_threshold < 1.0):
        raise ConfigurationError(
            "food_validation thresholds must satisfy 0 < food_reject_threshold <= food_accept_threshold < 1."
        )
    if not (0.0 < cfg.food_validation.uncertain_entropy_threshold <= 1.0):
        raise ConfigurationError("food_validation.uncertain_entropy_threshold must lie in (0, 1].")
    if not (0.0 <= cfg.food_validation.dropout < 1.0):
        raise ConfigurationError("food_validation.dropout must lie in [0, 1).")


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load and validate an AppConfig from YAML, falling back to defaults if path is None."""
    if path is None:
        cfg = AppConfig()
        validate_config(cfg)
        return cfg

    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigurationError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, dict):
        raise ConfigurationError("Root YAML configuration must be a mapping.")

    known_sections = set(AppConfig.__dataclass_fields__.keys())
    unknown_sections = set(raw.keys()) - known_sections
    if unknown_sections:
        raise ConfigurationError(f"Unknown top-level config sections: {sorted(unknown_sections)}")

    cfg = AppConfig(
        project=_merge_dataclass(ProjectConfig, raw.get("project")),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        models=_merge_dataclass(ModelConfig, raw.get("models")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
        ensemble=_merge_dataclass(EnsembleConfig, raw.get("ensemble")),
        explainability=_merge_dataclass(ExplainabilityConfig, raw.get("explainability")),
        shelf_life=_merge_dataclass(ShelfLifeConfig, raw.get("shelf_life")),
        evaluation=_merge_dataclass(EvaluationConfig, raw.get("evaluation")),
        food_validation=_merge_dataclass(FoodValidationConfig, raw.get("food_validation")),
    )
    validate_config(cfg)
    return cfg
