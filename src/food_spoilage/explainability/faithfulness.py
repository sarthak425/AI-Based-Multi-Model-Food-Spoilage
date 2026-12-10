"""Grad-CAM++ faithfulness diagnostics (Deletion and Insertion AUC metrics)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from food_spoilage.exceptions import InvalidInputError


def compute_deletion_insertion_auc(
    model: nn.Module,
    image_tensor: torch.Tensor,
    heatmap: torch.Tensor,
    target_class: int,
    steps: int = 10,
) -> dict[str, float]:
    """Measure explanation faithfulness via progressive Deletion and Insertion AUC.

    - Deletion: Iteratively zeros out the highest-attributed pixels; faithful maps yield lower AUC.
    - Insertion: Iteratively reveals highest-attributed pixels onto a zero baseline; faithful maps yield higher AUC.
    """
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1:
        raise InvalidInputError("compute_deletion_insertion_auc expects single image tensor (1, 3, H, W).")
    if heatmap.ndim != 2 or heatmap.shape != image_tensor.shape[2:]:
        raise InvalidInputError(
            f"heatmap shape {tuple(heatmap.shape)} must match image spatial shape {tuple(image_tensor.shape[2:])}."
        )
    if steps < 2:
        raise InvalidInputError("steps must be >= 2.")

    was_training = model.training
    model.eval()
    try:
        flat_order = torch.argsort(heatmap.flatten(), descending=True)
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

                del_p = F.softmax(model(del_img).float(), dim=-1)[0, target_class].item()
                ins_p = F.softmax(model(ins_img).float(), dim=-1)[0, target_class].item()
                del_probs.append(float(del_p))
                ins_probs.append(float(ins_p))

        trapz_fn = getattr(np, "trapezoid", None) or np.trapz
        del_auc = float(trapz_fn(del_probs, fractions))
        ins_auc = float(trapz_fn(ins_probs, fractions))
        return {"deletion_auc": del_auc, "insertion_auc": ins_auc}
    finally:
        if was_training:
            model.train()
