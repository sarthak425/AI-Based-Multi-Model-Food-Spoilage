"""Robustness stress-testing, per-category evaluation, and OOD uncertainty checks.

Addresses Priority 2 (Items 6 & 7):
- Tests models and ensemble under controlled perturbations: lighting shifts,
  Gaussian blur, partial occlusion, rotation, and camera distance (scale crop).
- Evaluates out-of-distribution (OOD) rejection via predictive entropy and
  abstention / manual-review flags rather than forced confident predictions.
- Computes per-food-category accuracy and Macro-F1 when metadata is available.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from food_spoilage.config import AppConfig
from food_spoilage.datasets.dataset import FoodSpoilageDataset
from food_spoilage.ensemble.calibration import (
    apply_temperature_scaling,
    classify_review_decision,
)
from food_spoilage.math_utils.information_theory import (
    compute_inverse_entropy_weights,
    compute_shannon_entropy,
    compute_softmax_probabilities,
    equal_weight_fusion,
    fuse_probabilities,
)
from food_spoilage.preprocessing.transforms import build_eval_transform, load_rgb_image
from food_spoilage.utils.device import resolve_device


def _apply_partial_occlusion(img: Image.Image, frac: float = 0.25) -> Image.Image:
    """Occlude a central square occupying `frac` of image area."""
    w, h = img.size
    side_w = max(1, int(round(w * np.sqrt(frac))))
    side_h = max(1, int(round(h * np.sqrt(frac))))
    arr = np.asarray(img, dtype=np.uint8).copy()
    x0 = (w - side_w) // 2
    y0 = (h - side_h) // 2
    arr[y0 : y0 + side_h, x0 : x0 + side_w] = 127
    return Image.fromarray(arr, mode="RGB")


def _apply_scale_crop(img: Image.Image, crop_frac: float = 0.70) -> Image.Image:
    w, h = img.size
    cw, ch = max(1, int(round(w * crop_frac))), max(1, int(round(h * crop_frac)))
    return TF.center_crop(img, [ch, cw])


PERTURBATION_FNS: dict[str, Callable[[Image.Image], Image.Image]] = {
    "clean": lambda im: im,
    "low_light": lambda im: TF.adjust_brightness(im, 0.55),
    "bright_glare": lambda im: TF.adjust_brightness(im, 1.45),
    "gaussian_blur": lambda im: im.filter(ImageFilter.GaussianBlur(radius=1.5)),
    "partial_occlusion_25pct": lambda im: _apply_partial_occlusion(im, frac=0.25),
    "rotation_25deg": lambda im: TF.rotate(im, angle=25.0),
    "distance_crop_70pct": lambda im: _apply_scale_crop(im, crop_frac=0.70),
}


class _PerturbedDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        perturbation: Callable[[Image.Image], Image.Image],
        eval_tf: Callable[[Image.Image], torch.Tensor],
    ) -> None:
        self.paths = df["image_path"].tolist()
        self.labels = [int(x) for x in df["stage_label"].tolist()]
        self.perturbation = perturbation
        self.eval_tf = eval_tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = load_rgb_image(self.paths[idx])
        perturbed = self.perturbation(img)
        return self.eval_tf(perturbed), self.labels[idx]


def _predict_loader_logits(
    models: Mapping[str, nn.Module],
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    logits_buf: dict[str, list[torch.Tensor]] = {n: [] for n in models}
    targets_buf: list[torch.Tensor] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            for name, m in models.items():
                logits_buf[name].append(m(images).detach().cpu())
            targets_buf.append(targets.cpu())

    return (
        {name: torch.cat(chunks, dim=0) for name, chunks in logits_buf.items()},
        torch.cat(targets_buf, dim=0),
    )


def evaluate_perturbation_robustness(
    models: Mapping[str, nn.Module],
    test_df: pd.DataFrame,
    cfg: AppConfig,
    temperatures: Mapping[str, float] | None = None,
    perturbations: Mapping[str, Callable[[Image.Image], Image.Image]] | None = None,
) -> dict[str, Any]:
    """Benchmark standalone models and ensembles under visual acquisition perturbations."""
    device = resolve_device(cfg.project.device)
    ordered = {name: models[name].to(device).eval() for name in cfg.models.backbones}
    eval_tf = build_eval_transform(cfg.data)
    pert_map = perturbations or PERTURBATION_FNS
    model_names = list(ordered.keys())

    report: dict[str, Any] = {}
    for p_name, p_fn in pert_map.items():
        ds = _PerturbedDataset(test_df, p_fn, eval_tf)
        loader = DataLoader(
            ds,
            batch_size=cfg.training.micro_batch_size,
            shuffle=False,
            num_workers=cfg.data.num_workers,
        )
        logits_dict, targets = _predict_loader_logits(ordered, loader, device)
        if temperatures is not None:
            eval_logits = apply_temperature_scaling(logits_dict, temperatures)
        else:
            eval_logits = logits_dict

        probs_dict = {n: compute_softmax_probabilities(eval_logits[n]) for n in model_names}
        stack = torch.stack([probs_dict[n] for n in model_names], dim=1)
        ent = torch.stack([compute_shannon_entropy(probs_dict[n]) for n in model_names], dim=1)
        w = compute_inverse_entropy_weights(ent, eps=cfg.ensemble.eps)
        fused = fuse_probabilities(stack, w)
        equal = equal_weight_fusion(stack)

        fused_ent, review_flags, _ = classify_review_decision(
            fused,
            entropy_threshold=cfg.ensemble.abstention_entropy_threshold,
            min_confidence=cfg.ensemble.abstention_min_confidence,
        )

        y_true = targets.numpy()
        y_pred_dyn = torch.argmax(fused, dim=-1).numpy()
        y_pred_eq = torch.argmax(equal, dim=-1).numpy()

        report[p_name] = {
            "num_samples": int(len(y_true)),
            "dynamic_ensemble_accuracy": float(accuracy_score(y_true, y_pred_dyn)),
            "dynamic_ensemble_macro_f1": float(
                f1_score(y_true, y_pred_dyn, average="macro", zero_division=0)
            ),
            "equal_ensemble_accuracy": float(accuracy_score(y_true, y_pred_eq)),
            "mean_fused_entropy_bits": float(fused_ent.mean().item()),
            "manual_review_rate": float(np.mean(review_flags)),
            "per_backbone_accuracy": {
                n: float(accuracy_score(y_true, torch.argmax(probs_dict[n], dim=-1).numpy()))
                for n in model_names
            },
        }

    return report


def evaluate_ood_uncertainty(
    models: Mapping[str, nn.Module],
    cfg: AppConfig,
    temperatures: Mapping[str, float] | None = None,
    num_samples: int = 32,
) -> dict[str, Any]:
    """Probe whether non-food OOD textures trigger higher predictive entropy and manual review."""
    device = resolve_device(cfg.project.device)
    ordered = {name: models[name].to(device).eval() for name in cfg.models.backbones}
    eval_tf = build_eval_transform(cfg.data)
    rng = np.random.default_rng(cfg.project.seed)

    ood_tensors: list[torch.Tensor] = []
    for idx in range(num_samples):
        mode = idx % 3
        if mode == 0:
            arr = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
        elif mode == 1:
            xs = np.linspace(0, 12 * np.pi, 224, dtype=np.float32)
            grid = ((np.sin(xs)[None, :] + 1.0) * 127.5).astype(np.uint8)
            arr = np.repeat(grid[..., None], 3, axis=2)
            arr = np.broadcast_to(arr, (224, 224, 3)).copy()
        else:
            checker = np.indices((224, 224)).sum(axis=0) // 16 % 2
            arr = np.stack([checker * 240, (1 - checker) * 240, checker * 120], axis=-1).astype(np.uint8)
        ood_tensors.append(eval_tf(Image.fromarray(arr, mode="RGB")))

    batch = torch.stack(ood_tensors, dim=0).to(device)
    model_names = list(ordered.keys())
    with torch.no_grad():
        raw_logits = {n: ordered[n](batch).detach().cpu() for n in model_names}

    eval_logits = apply_temperature_scaling(raw_logits, temperatures) if temperatures else raw_logits
    probs_dict = {n: compute_softmax_probabilities(eval_logits[n]) for n in model_names}
    stack = torch.stack([probs_dict[n] for n in model_names], dim=1)
    ent = torch.stack([compute_shannon_entropy(probs_dict[n]) for n in model_names], dim=1)
    w = compute_inverse_entropy_weights(ent, eps=cfg.ensemble.eps)
    fused = fuse_probabilities(stack, w)

    fused_ent, review_flags, _ = classify_review_decision(
        fused,
        entropy_threshold=cfg.ensemble.abstention_entropy_threshold,
        min_confidence=cfg.ensemble.abstention_min_confidence,
    )
    top_conf = fused.max(dim=-1).values

    return {
        "num_ood_probes": int(num_samples),
        "probe_note": "Synthetic non-food textures (noise, stripes, checkerboards) to test OOD confidence.",
        "mean_fused_entropy_bits": float(fused_ent.mean().item()),
        "mean_top_confidence": float(top_conf.mean().item()),
        "manual_review_rejection_rate": float(np.mean(review_flags)),
    }


def evaluate_per_category_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    category_col: str = "food_category",
) -> dict[str, dict[str, float | int]]:
    """Compute per-food-category sample count, accuracy, and macro-F1."""
    if category_col not in df.columns:
        return {}
    out: dict[str, dict[str, float | int]] = {}
    cats = df[category_col].astype(str).tolist()
    for cat in sorted(set(cats)):
        mask = np.array([c == cat for c in cats], dtype=bool)
        if not np.any(mask):
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        out[cat] = {
            "count": int(mask.sum()),
            "accuracy": float(accuracy_score(yt, yp)),
            "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        }
    return out
