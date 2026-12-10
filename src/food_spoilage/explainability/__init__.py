"""Explainable AI (Grad-CAM++ and attribution faithfulness verification)."""

from food_spoilage.explainability.faithfulness import (
    compute_deletion_insertion_auc,
)
from food_spoilage.explainability.gradcam_pp import (
    EnsembleGradCAMResult,
    GradCAMPlusPlus,
    generate_ensemble_gradcam_pp,
    normalize_heatmap_batch,
    overlay_heatmap,
)

__all__ = [
    "EnsembleGradCAMResult",
    "GradCAMPlusPlus",
    "compute_deletion_insertion_auc",
    "generate_ensemble_gradcam_pp",
    "normalize_heatmap_batch",
    "overlay_heatmap",
]

