"""Ground-truth defect bounding-box / mask localization evaluation for Grad-CAM++.

Implements Section 5 of the improvement specification:
- Supports manually annotated defect bounding boxes ([x1, y1, x2, y2]) and
  binary pixel segmentation masks (PIL/numpy/PNG bytes/path).
- Evaluates Grad-CAM++ attribution maps using IoU (Jaccard Index), Dice Coefficient,
  Pointing Game hit rate, and Attribution Energy-Inside-Mask Ratio across thresholds.
- Enforces the scientific rule: Grad-CAM++ provides coarse 7x7 attribution maps
  for interpretability and is NEVER a substitute for pixel-level defect segmentation.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image

from food_spoilage.exceptions import InvalidInputError
from food_spoilage.explainability.gradcam_pp import generate_ensemble_gradcam_pp
from food_spoilage.preprocessing.transforms import preprocess_batch

DEFAULT_DEFECT_ANNOTATIONS_JSON = Path("data/manifests/defect_annotations.json")

LOCALIZATION_DISCLAIMER = (
    "Grad-CAM++ IoU and Dice evaluate gradient attribution overlap against manual defect regions ONLY. "
    "Because CNN final convolutional maps are 7x7 spatial resolution, Grad-CAM++ is NOT pixel-accurate "
    "defect segmentation or proof of microbiological contamination."
)


def boxes_to_binary_mask(
    boxes: Sequence[Sequence[float] | Mapping[str, float]],
    height: int = 224,
    width: int = 224,
    normalized: bool | None = None,
) -> np.ndarray:
    """Rasterize manual bounding boxes into a `(H, W)` boolean defect mask.

    Accepts `[x1, y1, x2, y2]` or `{"x1": ..., "y1": ..., "x2": ..., "y2": ...}`
    in either normalized `[0, 1]` coordinates or pixel coordinates.
    """
    if height <= 0 or width <= 0:
        raise InvalidInputError(f"Mask height and width must be positive, got {(height, width)}.")
    if not boxes:
        raise InvalidInputError("At least one defect bounding box is required.")

    parsed: list[tuple[float, float, float, float]] = []
    for box in boxes:
        if isinstance(box, Mapping):
            coords = (box["x1"], box["y1"], box["x2"], box["y2"])
        elif isinstance(box, (list, tuple)) and len(box) == 4:
            coords = (box[0], box[1], box[2], box[3])
        else:
            raise InvalidInputError(f"Malformed bounding box entry: {box!r}. Expected 4 coordinates.")
        x1, y1, x2, y2 = (float(c) for c in coords)
        if not all(np.isfinite([x1, y1, x2, y2])):
            raise InvalidInputError("Bounding box coordinates must be finite numbers.")
        if x2 <= x1 or y2 <= y1:
            raise InvalidInputError(f"Invalid bounding box {(x1, y1, x2, y2)}: expected x2 > x1 and y2 > y1.")
        parsed.append((x1, y1, x2, y2))

    # Infer normalized [0, 1] coordinates automatically if all values <= 1.0 unless explicit
    if normalized is None:
        max_coord = max(max(b) for b in parsed)
        min_coord = min(min(b) for b in parsed)
        normalized = (0.0 <= min_coord) and (max_coord <= 1.0)

    mask = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in parsed:
        if normalized:
            ix1 = int(np.floor(np.clip(x1, 0.0, 1.0) * width))
            iy1 = int(np.floor(np.clip(y1, 0.0, 1.0) * height))
            ix2 = int(np.ceil(np.clip(x2, 0.0, 1.0) * width))
            iy2 = int(np.ceil(np.clip(y2, 0.0, 1.0) * height))
        else:
            ix1 = int(np.floor(np.clip(x1, 0.0, float(width))))
            iy1 = int(np.floor(np.clip(y1, 0.0, float(height))))
            ix2 = int(np.ceil(np.clip(x2, 0.0, float(width))))
            iy2 = int(np.ceil(np.clip(y2, 0.0, float(height))))

        ix2 = max(ix1 + 1, min(ix2, width)) if ix1 < width else width
        iy2 = max(iy1 + 1, min(iy2, height)) if iy1 < height else height
        if ix1 >= width or iy1 >= height or ix2 <= 0 or iy2 <= 0:
            raise InvalidInputError("Bounding box lies completely outside the image frame.")
        mask[iy1:iy2, ix1:ix2] = True

    if not np.any(mask):
        raise InvalidInputError("Rasterized bounding box mask is empty.")
    return mask


def load_binary_mask(
    source: np.ndarray | Image.Image | bytes | str | Path,
    target_size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Load and resize a manual defect segmentation mask cleanly into boolean `(H, W)`."""
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 3:
            arr = arr[..., 0] if arr.shape[2] == 1 else np.max(arr, axis=2)
        if arr.ndim != 2:
            raise InvalidInputError(f"Expected 2D or 3D mask array, got shape {arr.shape}.")
        pil_mask = Image.fromarray(((arr > 0).astype(np.uint8) * 255), mode="L")
    elif isinstance(source, Image.Image):
        pil_mask = source.convert("L")
    elif isinstance(source, bytes):
        with Image.open(io.BytesIO(source)) as im:
            pil_mask = im.convert("L")
    elif isinstance(source, (str, Path)):
        p = Path(source)
        if not p.is_file():
            raise InvalidInputError(f"Segmentation mask file not found: {p}")
        with Image.open(p) as im:
            pil_mask = im.convert("L")
    else:
        raise InvalidInputError(f"Unsupported mask source type: {type(source).__name__}.")

    resized = pil_mask.resize((target_w, target_h), resample=Image.Resampling.NEAREST)
    binary = np.asarray(resized, dtype=np.uint8) > 0
    if not np.any(binary):
        raise InvalidInputError("Ground-truth segmentation mask contains zero foreground defect pixels.")
    return binary


def compute_mask_overlap(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> dict[str, float | int]:
    """Compute exact IoU (Jaccard Index) and Dice Coefficient between two boolean masks."""
    pred_b = np.asarray(pred_mask, dtype=bool)
    gt_b = np.asarray(gt_mask, dtype=bool)
    if pred_b.shape != gt_b.shape or pred_b.ndim != 2:
        raise InvalidInputError(f"Mask shape mismatch: pred {pred_b.shape} vs gt {gt_b.shape}.")

    inter = int(np.sum(pred_b & gt_b))
    union = int(np.sum(pred_b | gt_b))
    pred_area = int(np.sum(pred_b))
    gt_area = int(np.sum(gt_b))

    iou = (inter / union) if union > 0 else (1.0 if gt_area == 0 and pred_area == 0 else 0.0)
    denom = pred_area + gt_area
    dice = ((2.0 * inter) / denom) if denom > 0 else (1.0 if gt_area == 0 and pred_area == 0 else 0.0)
    return {
        "intersection_pixels": inter,
        "union_pixels": union,
        "pred_area_pixels": pred_area,
        "gt_area_pixels": gt_area,
        "iou": float(iou),
        "dice": float(dice),
    }


def compute_heatmap_localization_metrics(
    heatmap: np.ndarray | torch.Tensor,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
    sweep_thresholds: Sequence[float] = (0.3, 0.4, 0.5, 0.6, 0.7),
) -> dict[str, Any]:
    """Evaluate a continuous [0, 1] Grad-CAM++ heatmap against a manual defect mask."""
    if not (0.0 < threshold < 1.0):
        raise InvalidInputError(f"Heatmap binarization threshold must be in (0, 1), got {threshold}.")

    hm = heatmap.detach().cpu().numpy() if isinstance(heatmap, torch.Tensor) else np.asarray(heatmap, dtype=np.float32)
    gt = np.asarray(gt_mask, dtype=bool)
    if hm.shape != gt.shape or hm.ndim != 2:
        raise InvalidInputError(f"Heatmap shape {hm.shape} must match ground-truth mask shape {gt.shape}.")
    if not np.any(gt):
        raise InvalidInputError("Ground-truth defect mask must contain at least one foreground pixel.")

    hm = np.clip(hm.astype(np.float32), 0.0, 1.0)
    base_overlap = compute_mask_overlap(hm >= float(threshold), gt)

    # Pointing game: does highest attribution location fall inside annotated defect mask?
    max_val = float(np.max(hm))
    peak_coords = np.argwhere(hm >= max_val - 1e-7)
    pointing_hit = bool(any(bool(gt[int(y), int(x)]) for y, x in peak_coords))
    peak_yx = [int(peak_coords[0, 0]), int(peak_coords[0, 1])] if len(peak_coords) > 0 else [0, 0]

    total_energy = float(np.sum(hm))
    energy_inside = (float(np.sum(hm[gt])) / total_energy) if total_energy > 1e-12 else 0.0

    sweep: list[dict[str, float]] = []
    best_iou = -1.0
    best_dice = -1.0
    best_th = float(threshold)
    for th in sweep_thresholds:
        ov = compute_mask_overlap(hm >= float(th), gt)
        sweep.append(
            {
                "threshold": float(th),
                "iou": float(ov["iou"]),
                "dice": float(ov["dice"]),
            }
        )
        if float(ov["iou"]) > best_iou:
            best_iou = float(ov["iou"])
            best_dice = float(ov["dice"])
            best_th = float(th)

    return {
        "threshold": float(threshold),
        "iou": float(base_overlap["iou"]),
        "dice": float(base_overlap["dice"]),
        "pointing_game_hit": pointing_hit,
        "peak_yx": peak_yx,
        "energy_inside_mask_ratio": float(energy_inside),
        "gt_defect_area_ratio": float(np.mean(gt)),
        "best_sweep_threshold": best_th,
        "best_iou": float(best_iou),
        "best_dice": float(best_dice),
        "threshold_sweep": sweep,
        "disclaimer": LOCALIZATION_DISCLAIMER,
    }


def load_defect_annotations(path: str | Path = DEFAULT_DEFECT_ANNOTATIONS_JSON) -> dict[str, dict[str, Any]]:
    """Load manually annotated defect bounding boxes / mask entries cleanly."""
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        with p.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def save_defect_annotation(
    sample_id: str,
    boxes: Sequence[Sequence[float] | Mapping[str, float]],
    normalized: bool = True,
    food_category: str = "generic",
    annotator_id: str = "authorized_annotator",
    notes: str = "",
    image_path: str | None = None,
    annotations_path: str | Path = DEFAULT_DEFECT_ANNOTATIONS_JSON,
) -> dict[str, Any]:
    """Persist a manual defect bounding-box annotation without overwriting image manifests."""
    clean_id = str(sample_id).strip()
    if not clean_id:
        raise InvalidInputError("sample_id cannot be empty.")

    # Validate geometry before writing
    mask = boxes_to_binary_mask(boxes, height=224, width=224, normalized=normalized)
    norm_boxes = []
    for box in boxes:
        if isinstance(box, Mapping):
            norm_boxes.append([float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])])
        else:
            norm_boxes.append([float(c) for c in box])

    store = load_defect_annotations(annotations_path)
    record = {
        "sample_id": clean_id,
        "boxes": norm_boxes,
        "normalized": bool(normalized),
        "food_category": str(food_category).strip() or "generic",
        "annotator_id": str(annotator_id).strip() or "authorized_annotator",
        "notes": str(notes).strip(),
        "image_path": str(image_path) if image_path else None,
        "defect_area_ratio_224": float(np.mean(mask)),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    store[clean_id] = record
    p = Path(annotations_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as handle:
        json.dump(store, handle, indent=2)
    return record


def evaluate_gradcam_localization_on_sample(
    models: Mapping[str, torch.nn.Module],
    ensemble: Any,
    cfg: Any,
    rgb_image: Image.Image,
    gt_mask: np.ndarray,
    temperatures: Mapping[str, float] | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute per-backbone and ensemble Grad-CAM++ localization IoU, Dice, and Pointing Game."""
    from food_spoilage.ensemble.calibration import apply_temperature_scaling

    device = next(iter(models.values())).parameters().__next__().device
    tensor, aligned_pils = preprocess_batch([rgb_image], cfg=cfg.data)
    tensor = tensor.to(device)
    aligned_rgbs = [np.asarray(im, dtype=np.uint8) for im in aligned_pils]

    with torch.no_grad():
        raw_logits = {n: models[n](tensor) for n in cfg.models.backbones}
        eval_logits = apply_temperature_scaling(raw_logits, temperatures) if temperatures else raw_logits
        ens_pred = ensemble.fuse_from_logits(eval_logits)

    cam_res = generate_ensemble_gradcam_pp(
        models=models,
        input_tensor=tensor,
        ensemble_weights=ens_pred.weights,
        ensemble_predicted_stages=ens_pred.predicted_stages,
        rgb_images=aligned_rgbs,
        target_mode=cfg.explainability.target_mode,
        eps=cfg.explainability.eps,
        alpha=cfg.explainability.overlay_alpha,
        colormap=cfg.explainability.colormap,
    )

    per_model_loc = {
        name: compute_heatmap_localization_metrics(
            cam_res.heatmaps_by_model[name][0],
            gt_mask=gt_mask,
            threshold=threshold,
        )
        for name in cfg.models.backbones
    }
    ens_loc = compute_heatmap_localization_metrics(
        cam_res.ensemble_heatmap[0],
        gt_mask=gt_mask,
        threshold=threshold,
    )

    return {
        "predicted_stage": int(ens_pred.predicted_stages[0].item()),
        "threshold": float(threshold),
        "ensemble_localization": ens_loc,
        "per_model_localization": per_model_loc,
        "disclaimer": LOCALIZATION_DISCLAIMER,
    }
