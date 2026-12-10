"""CNN backbone definitions and checkpoint registry."""

from food_spoilage.models.backbones import (
    BACKBONE_FEATURE_DIMS,
    SpoilageBackbone,
    count_parameters,
)
from food_spoilage.models.registry import (
    build_all_backbones,
    build_backbone,
    load_checkpoint,
    save_checkpoint,
)

__all__ = [
    "BACKBONE_FEATURE_DIMS",
    "SpoilageBackbone",
    "build_all_backbones",
    "build_backbone",
    "count_parameters",
    "load_checkpoint",
    "save_checkpoint",
]

