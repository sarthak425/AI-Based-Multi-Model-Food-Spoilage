"""Grad-CAM++ faithfulness diagnostics (Deletion and Insertion AUC metrics & curves)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from food_spoilage.ensemble.calibration import apply_temperature_scaling
from food_spoilage.ensemble.fusion import UncertaintyAwareEnsemble
from food_spoilage.exceptions import InvalidInputError


def _evaluate_masked_progression(
    heatmap: torch.Tensor,
    image_tensor: torch.Tensor,
    steps: int,
    score_fn: Any,
) -> dict[str, Any]:
    """Progressively mask/insert highest-attributed pixels and return AUC + full curve points."""
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1:
        raise InvalidInputError("Expected single image tensor (1, 3, H, W).")
    if heatmap.ndim != 2 or heatmap.shape != image_tensor.shape[2:]:
        raise InvalidInputError(
            f"heatmap shape {tuple(heatmap.shape)} must match image spatial shape {tuple(image_tensor.shape[2:])}."
        )
    if steps < 2:
        raise InvalidInputError("steps must be >= 2.")

    flat_order = torch.argsort(heatmap.to(image_tensor.device).flatten(), descending=True)
    total_pixels = flat_order.numel()
    fractions = np.linspace(0.0, 1.0, steps + 1)

    del_probs: list[float] = []
    ins_probs: list[float] = []
    baseline = torch.zeros_like(image_tensor)

    with torch.no_grad():
        for frac in fractions:
            k = int(round(frac * total_pixels))
            mask = torch.zeros(total_pixels, dtype=torch.bool, device=image_tensor.device)
            if k > 0:
                mask[flat_order[:k]] = True
            mask_2d = mask.view(1, 1, *heatmap.shape)

            del_img = torch.where(mask_2d, baseline, image_tensor)
            ins_img = torch.where(mask_2d, image_tensor, baseline)

            del_probs.append(float(score_fn(del_img)))
            ins_probs.append(float(score_fn(ins_img)))

    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    del_auc = float(trapz_fn(del_probs, fractions))
    ins_auc = float(trapz_fn(ins_probs, fractions))
    return {
        "deletion_auc": del_auc,
        "insertion_auc": ins_auc,
        "fractions": [round(float(f), 4) for f in fractions],
        "deletion_curve": [round(float(p), 6) for p in del_probs],
        "insertion_curve": [round(float(p), 6) for p in ins_probs],
    }


def compute_deletion_insertion_auc(
    model: nn.Module,
    image_tensor: torch.Tensor,
    heatmap: torch.Tensor,
    target_class: int,
    steps: int = 10,
) -> dict[str, Any]:
    """Measure single-model explanation faithfulness via progressive Deletion and Insertion AUC."""
    was_training = model.training
    model.eval()
    try:
        return _evaluate_masked_progression(
            heatmap=heatmap,
            image_tensor=image_tensor,
            steps=steps,
            score_fn=lambda img: F.softmax(model(img).float(), dim=-1)[0, target_class].item(),
        )
    finally:
        if was_training:
            model.train()


def compute_ensemble_deletion_insertion(
    models: Mapping[str, nn.Module],
    image_tensor: torch.Tensor,
    heatmap: torch.Tensor,
    target_class: int,
    eps: float = 1e-6,
    temperatures: Mapping[str, float] | None = None,
    steps: int = 8,
) -> dict[str, Any]:
    """Evaluate Deletion and Insertion curves against composite dynamic-ensemble target probabilities."""
    ensemble = UncertaintyAwareEnsemble(models, eps=eps).to(image_tensor.device).eval()
    prev_modes = {n: m.training for n, m in models.items()}
    for m in models.values():
        m.eval()
    try:
        def _ens_score(img: torch.Tensor) -> float:
            raw_logits = {n: models[n](img) for n in models}
            eval_logits = (
                apply_temperature_scaling(raw_logits, temperatures)
                if temperatures is not None
                else raw_logits
            )
            pred = ensemble.fuse_from_logits(eval_logits)
            return float(pred.fused_probs[0, target_class].item())

        result = _evaluate_masked_progression(
            heatmap=heatmap,
            image_tensor=image_tensor,
            steps=steps,
            score_fn=_ens_score,
        )
        result["note"] = (
            "Faithfulness evaluates how sensitive target probability is to perturbing "
            "Grad-CAM++ regions; it does not prove biological spoilage boundaries."
        )
        return result
    finally:
        for n, m in models.items():
            if prev_modes[n]:
                m.train()
