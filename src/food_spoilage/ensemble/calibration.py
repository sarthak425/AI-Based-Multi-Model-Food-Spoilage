"""Probability calibration, entropy validation, alternative fusion, and abstention analysis.

Addresses Priority 2 (Items 6 & 7):
- Validation temperature scaling per backbone (minimizing validation NLL).
- Calibration comparisons (ECE, Brier score, NLL) before vs. after calibration.
- Entropy-vs-accuracy validation to test whether low entropy correlates with correctness.
- Justified alternative fusion: confidence-clipped inverse-entropy weighting (bounds max
  dominance ratio when a model becomes overconfident with H -> 0).
- Defensible "uncertain / needs manual review" abstention threshold evaluation.
- Structured multi-backbone disagreement reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from food_spoilage.exceptions import InvalidInputError
from food_spoilage.math_utils.calibration_metrics import compute_calibration_metrics
from food_spoilage.math_utils.information_theory import (
    compute_inverse_entropy_weights,
    compute_shannon_entropy,
    compute_softmax_probabilities,
    equal_weight_fusion,
    fuse_probabilities,
)


class TemperatureScaler(nn.Module):
    """Post-hoc scalar temperature scaling module fitted on validation logits."""

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        if init_temp <= 0.0:
            raise InvalidInputError("init_temp must be > 0.")
        self.log_temperature = nn.Parameter(torch.tensor([float(np.log(init_temp))], dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).clamp(0.05, 20.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        t = torch.exp(self.log_temperature).clamp(0.05, 20.0).to(logits.device)
        return logits.float() / t


def fit_temperature_scaler(
    val_logits: torch.Tensor,
    val_targets: torch.Tensor,
    max_iter: int = 100,
) -> float:
    """Fit scalar temperature T > 0 by minimizing NLL on validation logits."""
    if val_logits.ndim != 2 or val_logits.shape[0] < 2:
        raise InvalidInputError("val_logits must have shape (N, C) with N >= 2.")
    if val_targets.shape != (val_logits.shape[0],):
        raise InvalidInputError("val_targets shape mismatch.")

    logits_f = val_logits.detach().float().cpu()
    targets_l = val_targets.detach().long().cpu()

    scaler = TemperatureScaler(init_temp=1.0)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([scaler.log_temperature], lr=0.05, max_iter=max_iter)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = criterion(scaler(logits_f), targets_l)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return scaler.temperature


def fit_backbone_temperatures(
    val_logits_by_model: Mapping[str, torch.Tensor],
    val_targets: torch.Tensor,
) -> dict[str, float]:
    """Fit independent validation temperature scalers for each ensemble backbone."""
    return {
        name: fit_temperature_scaler(logits, val_targets)
        for name, logits in val_logits_by_model.items()
    }


def apply_temperature_scaling(
    logits_by_model: Mapping[str, torch.Tensor],
    temperatures: Mapping[str, float],
) -> dict[str, torch.Tensor]:
    """Scale each model's logits by its calibrated scalar temperature."""
    scaled: dict[str, torch.Tensor] = {}
    for name, logits in logits_by_model.items():
        t = float(temperatures.get(name, 1.0))
        if t <= 0.0:
            raise InvalidInputError(f"Temperature for '{name}' must be > 0, got {t}.")
        scaled[name] = logits.float() / t
    return scaled


def compute_confidence_clipped_weights(
    entropies: torch.Tensor,
    eps: float = 1e-6,
    entropy_clip_min: float = 0.05,
) -> torch.Tensor:
    """Justified alternative fusion weighting that bounds zero-entropy dominance.

    With unclipped H -> 0 and eps = 1e-6, a single overconfident misprediction attains
    weight ~ 1 / 1e-6 = 1e6, overriding cautious sibling models by > 1,000,000x.
    Clipping H from below at `entropy_clip_min` (e.g., 0.05 bits) limits maximum
    dominance ratio relative to uniform 2.0-bit uncertainty to 40x while preserving
    monotonic inverse-entropy ordering.
    """
    if entropy_clip_min <= 0.0:
        raise InvalidInputError("entropy_clip_min must be > 0.")
    clipped = entropies.float().clamp(min=float(entropy_clip_min))
    return compute_inverse_entropy_weights(clipped, eps=eps)


def evaluate_entropy_accuracy_relationship(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 5,
) -> dict[str, Any]:
    """Verify empirically whether lower predictive entropy corresponds to higher accuracy."""
    p_t = torch.tensor(probs, dtype=torch.float32)
    entropies = compute_shannon_entropy(p_t).numpy()
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)

    corr_val: float | None = None
    p_val: float | None = None
    if len(entropies) >= 3 and np.std(entropies) > 1e-12 and np.std(correct) > 1e-12:
        res = spearmanr(entropies, correct)
        corr_val = float(res.statistic)
        p_val = float(res.pvalue)

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(entropies, quantiles)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (entropies >= lo) & (entropies <= hi)
        else:
            mask = (entropies >= lo) & (entropies < hi)
        if np.any(mask):
            bins.append(
                {
                    "bin_index": i,
                    "entropy_range": [lo, hi],
                    "count": int(mask.sum()),
                    "accuracy": float(correct[mask].mean()),
                    "mean_entropy": float(entropies[mask].mean()),
                }
            )

    correct_mask = correct == 1.0
    incorrect_mask = ~correct_mask
    return {
        "spearman_entropy_vs_correctness": corr_val,
        "spearman_p_value": p_val,
        "mean_entropy_correct": float(entropies[correct_mask].mean()) if np.any(correct_mask) else None,
        "mean_entropy_incorrect": float(entropies[incorrect_mask].mean()) if np.any(incorrect_mask) else None,
        "quantile_bins": bins,
    }


def classify_review_decision(
    fused_probs: torch.Tensor,
    entropy_threshold: float | None = 1.25,
    min_confidence: float | None = 0.45,
) -> tuple[torch.Tensor, list[bool], list[str]]:
    """Flag uncertain / borderline samples as needing manual review instead of forced confidence."""
    entropies = compute_shannon_entropy(fused_probs)
    top_conf = fused_probs.max(dim=-1).values
    needs_review: list[bool] = []
    reasons: list[str] = []

    for i in range(fused_probs.shape[0]):
        h_val = float(entropies[i].item())
        c_val = float(top_conf[i].item())
        triggered: list[str] = []
        if entropy_threshold is not None and h_val > entropy_threshold:
            triggered.append(f"fused entropy {h_val:.3f} > {entropy_threshold:.3f} bits")
        if min_confidence is not None and c_val < min_confidence:
            triggered.append(f"top probability {c_val:.3f} < {min_confidence:.3f}")
        needs_review.append(bool(triggered))
        reasons.append("; ".join(triggered) if triggered else "within confidence bounds")

    return entropies, needs_review, reasons


def tune_abstention_curve(
    val_fused_probs: np.ndarray,
    val_targets: np.ndarray,
) -> list[dict[str, float]]:
    """Compute selective-prediction coverage vs. accuracy across entropy thresholds."""
    ent = compute_shannon_entropy(torch.tensor(val_fused_probs, dtype=torch.float32)).numpy()
    preds = np.argmax(val_fused_probs, axis=1)
    correct = (preds == val_targets).astype(np.float64)

    curve: list[dict[str, float]] = []
    for thr in [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00]:
        accepted = ent <= thr
        cov = float(np.mean(accepted))
        acc = float(np.mean(correct[accepted])) if np.any(accepted) else 0.0
        curve.append(
            {
                "entropy_threshold_bits": float(thr),
                "coverage": cov,
                "accepted_count": int(np.sum(accepted)),
                "selective_accuracy": acc,
            }
        )
    return curve


def compare_fusion_and_calibration(
    val_logits_by_model: Mapping[str, torch.Tensor],
    val_targets: torch.Tensor,
    test_logits_by_model: Mapping[str, torch.Tensor],
    test_targets: torch.Tensor,
    eps: float = 1e-6,
    entropy_clip_min: float = 0.05,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Fit temperature scaling on validation set and compare all fusion strategies on test set."""
    model_names = list(val_logits_by_model.keys())
    temperatures = fit_backbone_temperatures(val_logits_by_model, val_targets)

    test_y = test_targets.detach().cpu().numpy()
    cal_test_logits = apply_temperature_scaling(test_logits_by_model, temperatures)

    raw_probs_dict = {n: compute_softmax_probabilities(test_logits_by_model[n]) for n in model_names}
    cal_probs_dict = {n: compute_softmax_probabilities(cal_test_logits[n]) for n in model_names}

    raw_stack = torch.stack([raw_probs_dict[n] for n in model_names], dim=1)
    cal_stack = torch.stack([cal_probs_dict[n] for n in model_names], dim=1)

    raw_ent = torch.stack([compute_shannon_entropy(raw_probs_dict[n]) for n in model_names], dim=1)
    cal_ent = torch.stack([compute_shannon_entropy(cal_probs_dict[n]) for n in model_names], dim=1)

    raw_inv_w = compute_inverse_entropy_weights(raw_ent, eps=eps)
    cal_inv_w = compute_inverse_entropy_weights(cal_ent, eps=eps)
    cal_clipped_w = compute_confidence_clipped_weights(
        cal_ent, eps=eps, entropy_clip_min=entropy_clip_min
    )

    strategies: dict[str, torch.Tensor] = {
        "equal_weight_uncalibrated": equal_weight_fusion(raw_stack),
        "inverse_entropy_uncalibrated": fuse_probabilities(raw_stack, raw_inv_w),
        "equal_weight_calibrated": equal_weight_fusion(cal_stack),
        "inverse_entropy_calibrated": fuse_probabilities(cal_stack, cal_inv_w),
        "confidence_clipped_inverse_entropy_calibrated": fuse_probabilities(cal_stack, cal_clipped_w),
    }

    per_backbone_calibration: dict[str, Any] = {}
    for name in model_names:
        rp = raw_probs_dict[name].cpu().numpy()
        cp = cal_probs_dict[name].cpu().numpy()
        per_backbone_calibration[name] = {
            "fitted_temperature": temperatures[name],
            "before_calibration": {
                **compute_calibration_metrics(test_y, rp, n_bins=n_bins),
                "accuracy": float(np.mean(np.argmax(rp, axis=1) == test_y)),
                "entropy_accuracy": evaluate_entropy_accuracy_relationship(rp, test_y),
            },
            "after_calibration": {
                **compute_calibration_metrics(test_y, cp, n_bins=n_bins),
                "accuracy": float(np.mean(np.argmax(cp, axis=1) == test_y)),
                "entropy_accuracy": evaluate_entropy_accuracy_relationship(cp, test_y),
            },
        }

    strategy_comparison: dict[str, Any] = {}
    for s_name, s_probs_t in strategies.items():
        s_probs = s_probs_t.cpu().numpy()
        preds = np.argmax(s_probs, axis=1)
        strategy_comparison[s_name] = {
            "accuracy": float(np.mean(preds == test_y)),
            **compute_calibration_metrics(test_y, s_probs, n_bins=n_bins),
            "entropy_accuracy": evaluate_entropy_accuracy_relationship(s_probs, test_y),
        }

    # Validation abstention curve using calibrated inverse-entropy ensemble
    cal_val_logits = apply_temperature_scaling(val_logits_by_model, temperatures)
    cal_val_probs = [compute_softmax_probabilities(cal_val_logits[n]) for n in model_names]
    cal_val_stack = torch.stack(cal_val_probs, dim=1)
    cal_val_ent = torch.stack([compute_shannon_entropy(p) for p in cal_val_probs], dim=1)
    cal_val_w = compute_inverse_entropy_weights(cal_val_ent, eps=eps)
    val_fused = fuse_probabilities(cal_val_stack, cal_val_w).cpu().numpy()

    return {
        "temperatures": temperatures,
        "entropy_clip_min": entropy_clip_min,
        "per_backbone": per_backbone_calibration,
        "fusion_comparison": strategy_comparison,
        "validation_abstention_curve": tune_abstention_curve(
            val_fused, val_targets.detach().cpu().numpy()
        ),
    }


def build_disagreement_report(
    model_names: list[str],
    probs_by_model: Mapping[str, np.ndarray],
    fused_probs: np.ndarray,
    equal_probs: np.ndarray,
    entropies: np.ndarray,
    weights: np.ndarray,
    y_true: np.ndarray,
    image_paths: list[str] | None = None,
    max_examples: int = 100,
) -> dict[str, Any]:
    """Extract and summarize test samples where backbones disagree on predicted stage."""
    indiv_preds = np.stack([np.argmax(probs_by_model[n], axis=1) for n in model_names], axis=1)
    fused_preds = np.argmax(fused_probs, axis=1)
    equal_preds = np.argmax(equal_probs, axis=1)

    unanimous = np.all(indiv_preds == indiv_preds[:, [0]], axis=1)
    disagree_indices = np.where(~unanimous)[0]

    lowest_ent_idx = np.argmin(entropies, axis=1)
    dom_preds = indiv_preds[np.arange(len(y_true)), lowest_ent_idx]

    cases: list[dict[str, Any]] = []
    for idx in disagree_indices[:max_examples]:
        row = {
            "sample_index": int(idx),
            "image_name": str(image_paths[idx]).split("\\")[-1].split("/")[-1] if image_paths else f"sample_{idx}",
            "true_stage": int(y_true[idx]),
            "fused_pred_stage": int(fused_preds[idx]),
            "equal_pred_stage": int(equal_preds[idx]),
            "lowest_entropy_model": model_names[int(lowest_ent_idx[idx])],
            "per_model": {
                n: {
                    "pred_stage": int(indiv_preds[idx, m_i]),
                    "entropy_bits": float(entropies[idx, m_i]),
                    "weight": float(weights[idx, m_i]),
                    "top_prob": float(np.max(probs_by_model[n][idx])),
                }
                for m_i, n in enumerate(model_names)
            },
        }
        cases.append(row)

    n_dis = int(len(disagree_indices))
    return {
        "total_samples": int(len(y_true)),
        "disagreement_count": n_dis,
        "disagreement_rate": float(n_dis / max(len(y_true), 1)),
        "unanimous_accuracy": float(np.mean(fused_preds[unanimous] == y_true[unanimous]))
        if np.any(unanimous)
        else None,
        "disagreement_fused_accuracy": float(np.mean(fused_preds[disagree_indices] == y_true[disagree_indices]))
        if n_dis > 0
        else None,
        "disagreement_equal_accuracy": float(np.mean(equal_preds[disagree_indices] == y_true[disagree_indices]))
        if n_dis > 0
        else None,
        "dominant_lowest_entropy_wrong_rate_on_disagreement": float(
            np.mean(dom_preds[disagree_indices] != y_true[disagree_indices])
        )
        if n_dis > 0
        else 0.0,
        "cases": cases,
    }
