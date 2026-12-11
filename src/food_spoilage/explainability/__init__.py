"""Explainable AI (Grad-CAM++, faithfulness verification, and box/mask localization)."""

from food_spoilage.explainability.faithfulness import (
    compute_deletion_insertion_auc,
    compute_ensemble_deletion_insertion,
)
from food_spoilage.explainability.gradcam_pp import (
    EnsembleGradCAMResult,
    GradCAMPlusPlus,
    generate_ensemble_gradcam_pp,
    normalize_heatmap_batch,
    overlay_heatmap,
)
from food_spoilage.explainability.localization import (
    boxes_to_binary_mask,
    compute_heatmap_localization_metrics,
    evaluate_gradcam_localization_on_sample,
    load_binary_mask,
    load_defect_annotations,
    save_defect_annotation,
)

__all__ = [
    "EnsembleGradCAMResult",
    "GradCAMPlusPlus",
    "boxes_to_binary_mask",
    "compute_deletion_insertion_auc",
    "compute_ensemble_deletion_insertion",
    "compute_heatmap_localization_metrics",
    "evaluate_gradcam_localization_on_sample",
    "generate_ensemble_gradcam_pp",
    "load_binary_mask",
    "load_defect_annotations",
    "normalize_heatmap_batch",
    "overlay_heatmap",
    "save_defect_annotation",
]

