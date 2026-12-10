"""Grad-CAM++ visual localization for individual CNNs and dynamic ensemble explanations.

Implements Grad-CAM++ (Chattopadhay et al., WACV 2018) on the final convolutional
feature maps of EfficientNetB0, MobileNetV2, and DenseNet121:

    g = d(S^c) / d(A^k)
    alpha_{ij}^{kc} = g^2 / (2 * g^2 + sum_{a,b}(A_{ab}^k) * g^3 + eps)
    w_k^c = sum_{i,j} alpha_{ij}^{kc} * ReLU(g_{ij}^k)
    L^c = ReLU(sum_k w_k^c * A^k)

For the ensemble explanation (Prompt Section 1.D), individual normalized heatmaps
are combined using the exact dynamic entropy weights W_i:
    L_ens^c = normalize(sum_i W_i * L_i^c)
while preserving all three per-backbone heatmaps for diagnostic inspection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from food_spoilage.exceptions import InvalidInputError
from food_spoilage.models.backbones import SpoilageBackbone


HEATMAP_LEGEND_INFO: dict[str, Any] = {
    "min_value": 0.0,
    "max_value": 1.0,
    "min_label": "0.0 (Low attribution)",
    "max_label": "1.0 (Peak region contribution)",
    "colormap": "jet",
    "explanation_disclaimer": (
        "Grad-CAM++ upsamples coarse 7x7 spatial gradients to visualize regions influencing CNN "
        "predictions. Highlighted regions are model explanations — NOT verified biological "
        "spoilage boundaries or pathogen detection."
    ),
}


@dataclass
class EnsembleGradCAMResult:
    """Grad-CAM++ outputs for all individual backbones and the weighted ensemble."""

    target_classes_by_model: dict[str, torch.Tensor]        # (B,)
    heatmaps_by_model: dict[str, torch.Tensor]              # (B, H, W) in [0, 1]
    ensemble_heatmap: torch.Tensor                        # (B, H, W) in [0, 1]
    overlays_by_model: dict[str, list[np.ndarray]]          # list of uint8 (H, W, 3) RGB
    ensemble_overlays: list[np.ndarray]                     # list of uint8 (H, W, 3) RGB
    raw_heatmaps_rgb_by_model: dict[str, list[np.ndarray]] = None  # type: ignore[assignment]
    ensemble_raw_heatmaps_rgb: list[np.ndarray] = None             # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.raw_heatmaps_rgb_by_model is None:
            self.raw_heatmaps_rgb_by_model = {}
        if self.ensemble_raw_heatmaps_rgb is None:
            self.ensemble_raw_heatmaps_rgb = []


def normalize_heatmap_batch(heatmaps: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Min-max normalize `(B, H, W)` heatmaps independently per sample into `[0, 1]`."""
    if heatmaps.ndim != 3:
        raise InvalidInputError(f"Expected heatmaps shape (B, H, W), got {tuple(heatmaps.shape)}.")
    b = heatmaps.shape[0]
    flat = heatmaps.float().view(b, -1)
    mins = flat.min(dim=1, keepdim=True).values.view(b, 1, 1)
    maxs = flat.max(dim=1, keepdim=True).values.view(b, 1, 1)
    span = maxs - mins
    normalized = torch.where(
        span > eps,
        (heatmaps.float() - mins) / span.clamp(min=eps),
        torch.zeros_like(heatmaps, dtype=torch.float32),
    )
    return normalized.clamp(0.0, 1.0)


def render_heatmap_rgb(
    heatmap: np.ndarray | torch.Tensor,
    output_size: tuple[int, int] | None = None,
    colormap: str = "jet",
) -> np.ndarray:
    """Colorize a normalized `[0, 1]` 2D heatmap into a pure `uint8` RGB image `(H, W, 3)`."""
    if isinstance(heatmap, torch.Tensor):
        hm = heatmap.detach().cpu().float().numpy()
    else:
        hm = np.asarray(heatmap, dtype=np.float32)

    if hm.ndim != 2:
        raise InvalidInputError(f"Expected 2D heatmap (H, W), got {hm.shape}.")

    if output_size is not None and hm.shape != output_size:
        out_h, out_w = output_size
        hm = cv2.resize(hm, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    hm = np.clip(hm, 0.0, 1.0)
    cmap = matplotlib.colormaps[colormap] if hasattr(matplotlib, "colormaps") else matplotlib.cm.get_cmap(colormap)
    colored_rgb = (cmap(hm)[..., :3] * 255.0).astype(np.float32)
    return np.clip(np.round(colored_rgb), 0, 255).astype(np.uint8)


def overlay_heatmap(
    rgb_image: np.ndarray,
    heatmap: np.ndarray | torch.Tensor,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> np.ndarray:
    """Blend a normalized `[0, 1]` heatmap onto a `uint8` RGB image `(H, W, 3)`."""
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise InvalidInputError(f"Expected RGB image (H, W, 3), got {rgb_image.shape}.")
    if not (0.0 <= alpha <= 1.0):
        raise InvalidInputError(f"overlay alpha must be in [0, 1], got {alpha}.")

    h, w = rgb_image.shape[:2]
    colored_rgb = render_heatmap_rgb(heatmap, output_size=(h, w), colormap=colormap).astype(np.float32)
    base_rgb = rgb_image.astype(np.float32)
    blended = (1.0 - alpha) * base_rgb + alpha * colored_rgb
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


class GradCAMPlusPlus:
    """Grad-CAM++ explainer supporting SpoilageBackbone and generic ConvNet modules."""

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module | None = None,
        eps: float = 1e-7,
    ) -> None:
        self.model = model
        self.eps = float(eps)
        if target_layer is not None:
            self.target_layer = target_layer
        elif isinstance(model, SpoilageBackbone):
            self.target_layer = model.gradcam_target_layer
        else:
            raise InvalidInputError(
                "target_layer must be provided when model is not a SpoilageBackbone."
            )

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_classes: torch.Tensor | int | None = None,
        output_size: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute normalized Grad-CAM++ heatmaps `(B, H_out, W_out)` and raw logits `(B, C)`.

        Returns:
            heatmaps: Normalized `(B, H_out, W_out)` tensor in `[0, 1]`.
            logits: Detached `(B, C)` float32 logits from the forward pass.
        """
        if input_tensor.ndim != 4 or input_tensor.shape[1] != 3:
            raise InvalidInputError(
                f"Expected input_tensor (B, 3, H, W), got {tuple(input_tensor.shape)}."
            )
        if not torch.isfinite(input_tensor).all():
            raise InvalidInputError("Input tensor contains NaN or Inf values.")

        batch_size, _, in_h, in_w = input_tensor.shape
        out_h, out_w = output_size or (in_h, in_w)

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.enable_grad():
                x = input_tensor.detach()
                if isinstance(self.model, SpoilageBackbone):
                    activations = self.model.forward_features(x)
                    logits = self.model.forward_from_features(activations)
                else:
                    captured: dict[str, torch.Tensor] = {}

                    def _fwd_hook(_mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
                        captured["activations"] = out

                    handle = self.target_layer.register_forward_hook(_fwd_hook)
                    try:
                        logits = self.model(x)
                    finally:
                        handle.remove()
                    if "activations" not in captured:
                        raise InvalidInputError("Grad-CAM++ target_layer did not execute during forward pass.")
                    activations = captured["activations"]

                if target_classes is None:
                    cls_idx = torch.argmax(logits.detach(), dim=-1)
                elif isinstance(target_classes, int):
                    cls_idx = torch.full(
                        (batch_size,),
                        target_classes,
                        dtype=torch.long,
                        device=logits.device,
                    )
                else:
                    cls_idx = target_classes.to(device=logits.device, dtype=torch.long)
                    if cls_idx.shape != (batch_size,):
                        raise InvalidInputError(
                            f"target_classes shape must be ({batch_size},), got {tuple(cls_idx.shape)}."
                        )

                if (cls_idx < 0).any() or (cls_idx >= logits.shape[1]).any():
                    raise InvalidInputError("target_classes index out of bounds.")

                selected_scores = logits.gather(1, cls_idx.unsqueeze(1)).squeeze(1)
                grads = torch.autograd.grad(
                    outputs=selected_scores.sum(),
                    inputs=activations,
                    create_graph=False,
                    retain_graph=False,
                )[0]

            # Perform Grad-CAM++ combination strictly in float32 for stability
            act = activations.detach().float()
            grad = grads.detach().float()

            grad_sq = grad.pow(2)
            grad_cu = grad.pow(3)
            act_sum = act.sum(dim=(2, 3), keepdim=True)

            denom = 2.0 * grad_sq + act_sum * grad_cu
            positive_grad_mask = grad > 0.0
            # Guard denominator at positive-gradient sites against zero or negative SiLU drift
            safe_denom = denom.clamp(min=self.eps)
            alpha = torch.where(
                positive_grad_mask,
                grad_sq / safe_denom,
                torch.zeros_like(grad_sq),
            )

            weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)  # (B, K, 1, 1)
            raw_cam = F.relu((weights * act).sum(dim=1))                    # (B, H_f, W_f)

            upsampled = F.interpolate(
                raw_cam.unsqueeze(1),
                size=(out_h, out_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
            normalized = normalize_heatmap_batch(upsampled)
            return normalized, logits.detach().float()
        finally:
            if was_training:
                self.model.train()


def generate_ensemble_gradcam_pp(
    models: Mapping[str, nn.Module],
    input_tensor: torch.Tensor,
    ensemble_weights: torch.Tensor,
    ensemble_predicted_stages: torch.Tensor,
    rgb_images: list[np.ndarray] | None = None,
    target_mode: str = "ensemble_predicted",
    eps: float = 1e-7,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> EnsembleGradCAMResult:
    """Generate Grad-CAM++ maps for all backbones plus the entropy-weighted ensemble map.

    Args:
        models: Ordered mapping of backbone name -> model.
        input_tensor: Preprocessed `(B, 3, 224, 224)` tensor.
        ensemble_weights: Dynamic inverse-entropy weights `(B, M)`.
        ensemble_predicted_stages: Ensemble argmax stages `(B,)`.
        rgb_images: Optional list of `B` uint8 RGB images aligned to `input_tensor` for overlays.
        target_mode: `'ensemble_predicted'` (explains ensemble `S_pred` across all models)
            or `'individual_predicted'` (each model explains its own argmax class).
    """
    if target_mode not in ("ensemble_predicted", "individual_predicted"):
        raise InvalidInputError(f"Unsupported Grad-CAM++ target_mode: {target_mode}")

    model_names = list(models.keys())
    batch_size = input_tensor.shape[0]
    if ensemble_weights.shape != (batch_size, len(model_names)):
        raise InvalidInputError(
            f"Expected ensemble_weights shape {(batch_size, len(model_names))}, "
            f"got {tuple(ensemble_weights.shape)}."
        )

    heatmaps_by_model: dict[str, torch.Tensor] = {}
    target_classes_by_model: dict[str, torch.Tensor] = {}
    heatmap_list: list[torch.Tensor] = []

    for name in model_names:
        explainer = GradCAMPlusPlus(models[name], eps=eps)
        target_cls = ensemble_predicted_stages if target_mode == "ensemble_predicted" else None
        hm, logits = explainer.generate(input_tensor, target_classes=target_cls)
        if target_cls is None:
            resolved_cls = torch.argmax(logits, dim=-1)
        else:
            resolved_cls = ensemble_predicted_stages.to(dtype=torch.long)
        heatmaps_by_model[name] = hm
        target_classes_by_model[name] = resolved_cls
        heatmap_list.append(hm)

    stacked = torch.stack(heatmap_list, dim=1)  # (B, M, H, W)
    w_view = ensemble_weights.detach().float().to(stacked.device).view(batch_size, len(model_names), 1, 1)
    weighted_sum = (w_view * stacked).sum(dim=1)  # (B, H, W)
    ensemble_heatmap = normalize_heatmap_batch(weighted_sum)

    overlays_by_model: dict[str, list[np.ndarray]] = {name: [] for name in model_names}
    raw_heatmaps_rgb_by_model: dict[str, list[np.ndarray]] = {name: [] for name in model_names}
    ensemble_overlays: list[np.ndarray] = []
    ensemble_raw_heatmaps_rgb: list[np.ndarray] = []

    if rgb_images is not None:
        if len(rgb_images) != batch_size:
            raise InvalidInputError(
                f"Expected {batch_size} rgb_images for overlay generation, got {len(rgb_images)}."
            )
        for b_idx, rgb in enumerate(rgb_images):
            h, w = rgb.shape[:2]
            for name in model_names:
                overlays_by_model[name].append(
                    overlay_heatmap(rgb, heatmaps_by_model[name][b_idx], alpha=alpha, colormap=colormap)
                )
                raw_heatmaps_rgb_by_model[name].append(
                    render_heatmap_rgb(heatmaps_by_model[name][b_idx], output_size=(h, w), colormap=colormap)
                )
            ensemble_overlays.append(
                overlay_heatmap(rgb, ensemble_heatmap[b_idx], alpha=alpha, colormap=colormap)
            )
            ensemble_raw_heatmaps_rgb.append(
                render_heatmap_rgb(ensemble_heatmap[b_idx], output_size=(h, w), colormap=colormap)
            )

    return EnsembleGradCAMResult(
        target_classes_by_model=target_classes_by_model,
        heatmaps_by_model=heatmaps_by_model,
        ensemble_heatmap=ensemble_heatmap,
        overlays_by_model=overlays_by_model,
        ensemble_overlays=ensemble_overlays,
        raw_heatmaps_rgb_by_model=raw_heatmaps_rgb_by_model,
        ensemble_raw_heatmaps_rgb=ensemble_raw_heatmaps_rgb,
    )
