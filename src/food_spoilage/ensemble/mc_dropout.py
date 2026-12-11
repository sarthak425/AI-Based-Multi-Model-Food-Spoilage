"""Monte Carlo Dropout epistemic uncertainty, OOD separation, and statistical comparison.

Implements Section 3 & Section 4 of the improvement specification:
- Stochastic MC Dropout forward passes keeping BatchNorm layers frozen in eval() mode
  while enabling only Dropout layers (`nn.Dropout` / `Dropout2d` / `Dropout3d`).
- Decomposes predictive uncertainty into:
    * Predictive Entropy: H(E_t[P^(t)])
    * Aleatoric Expected Entropy: E_t[H(P^(t))]
    * Epistemic Mutual Information (BALD): H(E_t[P^(t)]) - E_t[H(P^(t))]
- Provides exact McNemar paired significance testing comparing equal-weight vs.
  dynamic entropy fusion on the same held-out test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from food_spoilage.exceptions import InvalidInputError
from food_spoilage.math_utils.calibration_metrics import compute_calibration_metrics
from food_spoilage.math_utils.information_theory import (
    compute_inverse_entropy_weights,
    compute_shannon_entropy,
    compute_softmax_probabilities,
    fuse_probabilities,
)
from food_spoilage.models.backbones import SpoilageBackbone


@dataclass
class MCDropoutEnsembleResult:
    """Structured MC Dropout uncertainty decomposition across all ensemble backbones."""

    mc_samples: int
    model_names: list[str]
    mean_probs_by_model: dict[str, torch.Tensor]          # (B, 4)
    prob_std_by_model: dict[str, torch.Tensor]            # (B, 4)
    predictive_entropy_by_model: dict[str, torch.Tensor]  # (B,)
    expected_entropy_by_model: dict[str, torch.Tensor]    # (B,)
    mutual_information_by_model: dict[str, torch.Tensor]  # (B,)
    weights: torch.Tensor                                 # (B, M)
    fused_mean_probs: torch.Tensor                        # (B, 4)
    fused_prob_std: torch.Tensor                          # (B, 4)
    fused_predictive_entropy: torch.Tensor                # (B,)
    fused_expected_entropy: torch.Tensor                  # (B,)
    fused_mutual_information: torch.Tensor                # (B,)
    predicted_stages: torch.Tensor                        # (B,)


def _has_dropout_in_module(module: nn.Module) -> bool:
    return any(isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)) for m in module.modules())


def enable_mc_dropout(model: nn.Module) -> tuple[bool, list[tuple[nn.Module, bool]]]:
    """Set model to eval() and enable ONLY Dropout modules while keeping BatchNorm frozen."""
    was_training = model.training
    saved_modes: list[tuple[nn.Module, bool]] = []
    model.eval()
    for sub in model.modules():
        if isinstance(sub, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            saved_modes.append((sub, sub.training))
            sub.train(True)
    return was_training, saved_modes


def restore_mc_dropout(
    model: nn.Module,
    was_training: bool,
    saved_modes: list[tuple[nn.Module, bool]],
) -> None:
    """Restore original training state on model and its Dropout layers."""
    for sub, mode in saved_modes:
        sub.train(mode)
    model.train(was_training)


def mc_dropout_predict_single(
    model: nn.Module,
    x: torch.Tensor,
    mc_samples: int = 10,
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Run `mc_samples` stochastic Dropout passes for one model returning uncertainty decomposition."""
    if mc_samples < 2:
        raise InvalidInputError(f"mc_samples must be >= 2 for Monte Carlo Dropout, got {mc_samples}.")
    if temperature <= 0.0:
        raise InvalidInputError(f"temperature must be > 0, got {temperature}.")
    if x.ndim != 4 or x.shape[1] != 3:
        raise InvalidInputError(f"Expected input tensor (B, 3, H, W), got {tuple(x.shape)}.")
    if not torch.isfinite(x).all():
        raise InvalidInputError("Input tensor contains NaN or Inf.")

    # Extract convolutional features first when dropout lives strictly in the classification head
    use_cached_features = (
        isinstance(model, SpoilageBackbone)
        and not _has_dropout_in_module(model.backbone.features)
    )

    was_training, saved_modes = enable_mc_dropout(model)
    pass_probs: list[torch.Tensor] = []
    try:
        with torch.no_grad():
            if use_cached_features:
                assert isinstance(model, SpoilageBackbone)
                feats = model.forward_features(x)
                for _ in range(mc_samples):
                    logits = model.forward_from_features(feats).float() / float(temperature)
                    pass_probs.append(compute_softmax_probabilities(logits))
            else:
                for _ in range(mc_samples):
                    logits = model(x).float() / float(temperature)
                    pass_probs.append(compute_softmax_probabilities(logits))
    finally:
        restore_mc_dropout(model, was_training, saved_modes)

    probs_mc = torch.stack(pass_probs, dim=0)  # (T, B, 4)
    mean_probs = probs_mc.mean(dim=0)          # (B, 4)
    mean_probs = mean_probs / mean_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    prob_std = probs_mc.std(dim=0, unbiased=True)

    predictive_entropy = compute_shannon_entropy(mean_probs)
    per_pass_entropies = torch.stack(
        [compute_shannon_entropy(probs_mc[t]) for t in range(mc_samples)],
        dim=0,
    )
    expected_entropy = per_pass_entropies.mean(dim=0)
    mutual_information = torch.clamp(predictive_entropy - expected_entropy, min=0.0)

    return {
        "pass_probs": probs_mc,
        "mean_probs": mean_probs,
        "prob_std": prob_std,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_information,
    }


def mc_dropout_predict_ensemble(
    models: Mapping[str, nn.Module],
    x: torch.Tensor,
    mc_samples: int = 10,
    eps: float = 1e-6,
    temperatures: Mapping[str, float] | None = None,
) -> MCDropoutEnsembleResult:
    """Run MC Dropout across all backbones and compute ensemble epistemic & aleatoric uncertainty."""
    if not models:
        raise InvalidInputError("mc_dropout_predict_ensemble requires at least one model.")

    model_names = list(models.keys())
    per_model_passes: list[torch.Tensor] = []
    mean_probs_by_model: dict[str, torch.Tensor] = {}
    prob_std_by_model: dict[str, torch.Tensor] = {}
    pred_ent_by_model: dict[str, torch.Tensor] = {}
    exp_ent_by_model: dict[str, torch.Tensor] = {}
    mi_by_model: dict[str, torch.Tensor] = {}
    mean_ent_list: list[torch.Tensor] = []

    for name in model_names:
        temp = float(temperatures.get(name, 1.0)) if temperatures is not None else 1.0
        res = mc_dropout_predict_single(
            models[name],
            x,
            mc_samples=mc_samples,
            temperature=temp,
        )
        per_model_passes.append(res["pass_probs"])  # (T, B, 4)
        mean_probs_by_model[name] = res["mean_probs"]
        prob_std_by_model[name] = res["prob_std"]
        pred_ent_by_model[name] = res["predictive_entropy"]
        exp_ent_by_model[name] = res["expected_entropy"]
        mi_by_model[name] = res["mutual_information"]
        mean_ent_list.append(res["predictive_entropy"])

    ent_mat = torch.stack(mean_ent_list, dim=1)  # (B, M)
    weights = compute_inverse_entropy_weights(ent_mat, eps=eps)  # (B, M)

    passes_stacked = torch.stack(per_model_passes, dim=2)  # (T, B, M, 4)
    fused_draws: list[torch.Tensor] = []
    draw_entropies: list[torch.Tensor] = []
    for t_idx in range(mc_samples):
        fused_t = fuse_probabilities(passes_stacked[t_idx], weights)
        fused_draws.append(fused_t)
        draw_entropies.append(compute_shannon_entropy(fused_t))

    fused_mc = torch.stack(fused_draws, dim=0)  # (T, B, 4)
    fused_mean = fused_mc.mean(dim=0)
    fused_mean = fused_mean / fused_mean.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    fused_std = fused_mc.std(dim=0, unbiased=True)

    fused_pred_ent = compute_shannon_entropy(fused_mean)
    fused_exp_ent = torch.stack(draw_entropies, dim=0).mean(dim=0)
    fused_mi = torch.clamp(fused_pred_ent - fused_exp_ent, min=0.0)
    predicted_stages = torch.argmax(fused_mean, dim=-1)

    return MCDropoutEnsembleResult(
        mc_samples=mc_samples,
        model_names=model_names,
        mean_probs_by_model=mean_probs_by_model,
        prob_std_by_model=prob_std_by_model,
        predictive_entropy_by_model=pred_ent_by_model,
        expected_entropy_by_model=exp_ent_by_model,
        mutual_information_by_model=mi_by_model,
        weights=weights,
        fused_mean_probs=fused_mean,
        fused_prob_std=fused_std,
        fused_predictive_entropy=fused_pred_ent,
        fused_expected_entropy=fused_exp_ent,
        fused_mutual_information=fused_mi,
        predicted_stages=predicted_stages,
    )


def mcnemar_exact_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> dict[str, Any]:
    """Perform paired exact binomial & continuity-corrected McNemar's test comparing two models."""
    yt = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(y_pred_a, dtype=np.int64)
    pb = np.asarray(y_pred_b, dtype=np.int64)
    if yt.shape != pa.shape or yt.shape != pb.shape or yt.ndim != 1 or len(yt) == 0:
        raise InvalidInputError("y_true, y_pred_a, and y_pred_b must be non-empty 1D arrays of equal length.")

    corr_a = pa == yt
    corr_b = pb == yt
    both_correct = int(np.sum(corr_a & corr_b))
    only_a_correct = int(np.sum(corr_a & (~corr_b)))
    only_b_correct = int(np.sum((~corr_a) & corr_b))
    both_wrong = int(np.sum((~corr_a) & (~corr_b)))

    discordant = only_a_correct + only_b_correct
    if discordant == 0:
        exact_p = 1.0
        chi2_cc = 0.0
    else:
        exact_p = float(binomtest(min(only_a_correct, only_b_correct), n=discordant, p=0.5).pvalue)
        chi2_cc = float(((abs(only_a_correct - only_b_correct) - 1.0) ** 2) / discordant)

    return {
        "n_samples": int(len(yt)),
        "both_correct": both_correct,
        "only_a_correct": only_a_correct,
        "only_b_correct": only_b_correct,
        "both_wrong": both_wrong,
        "discordant_pairs": discordant,
        "chi2_continuity_corrected": chi2_cc,
        "exact_p_value": exact_p,
        "significant_at_0_05": bool(exact_p < 0.05),
    }


def _compute_fpr_at_95_tpr(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    valid = np.where(tpr >= 0.95)[0]
    if len(valid) == 0:
        return 1.0
    return float(fpr[valid[0]])


def compute_ood_separation_metrics(
    id_entropy: np.ndarray,
    ood_entropy: np.ndarray,
    id_neg_msp: np.ndarray,
    ood_neg_msp: np.ndarray,
    id_energy: np.ndarray,
    ood_energy: np.ndarray,
    id_mc_mi: np.ndarray | None = None,
    ood_mc_mi: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute AUROC & FPR@95TPR distinguishing in-distribution test frames from OOD samples."""
    labels = np.concatenate(
        [np.zeros(len(id_entropy), dtype=np.int64), np.ones(len(ood_entropy), dtype=np.int64)]
    )
    scores_ent = np.concatenate([id_entropy, ood_entropy])
    scores_msp = np.concatenate([id_neg_msp, ood_neg_msp])
    scores_eng = np.concatenate([id_energy, ood_energy])

    out: dict[str, Any] = {
        "num_id_samples": int(len(id_entropy)),
        "num_ood_samples": int(len(ood_entropy)),
        "auroc_fused_entropy": float(roc_auc_score(labels, scores_ent)),
        "fpr95_fused_entropy": _compute_fpr_at_95_tpr(labels, scores_ent),
        "auroc_neg_max_softmax_prob": float(roc_auc_score(labels, scores_msp)),
        "fpr95_neg_max_softmax_prob": _compute_fpr_at_95_tpr(labels, scores_msp),
        "auroc_free_energy": float(roc_auc_score(labels, scores_eng)),
        "fpr95_free_energy": _compute_fpr_at_95_tpr(labels, scores_eng),
    }
    if id_mc_mi is not None and ood_mc_mi is not None:
        scores_mi = np.concatenate([id_mc_mi, ood_mc_mi])
        out["auroc_mc_mutual_information"] = float(roc_auc_score(labels, scores_mi))
        out["fpr95_mc_mutual_information"] = _compute_fpr_at_95_tpr(labels, scores_mi)
    return out


def evaluate_mc_dropout_on_loader(
    models: Mapping[str, nn.Module],
    loader: DataLoader,
    device: torch.device,
    mc_samples: int = 10,
    eps: float = 1e-6,
    temperatures: Mapping[str, float] | None = None,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Benchmark MC Dropout calibration, correctness vs. epistemic MI, and fused uncertainty."""
    ordered = {name: model.to(device) for name, model in models.items()}
    probs_buf: list[np.ndarray] = []
    targets_buf: list[np.ndarray] = []
    pred_ent_buf: list[np.ndarray] = []
    exp_ent_buf: list[np.ndarray] = []
    mi_buf: list[np.ndarray] = []

    seen = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        mc_res = mc_dropout_predict_ensemble(
            ordered,
            images,
            mc_samples=mc_samples,
            eps=eps,
            temperatures=temperatures,
        )
        probs_buf.append(mc_res.fused_mean_probs.cpu().numpy())
        targets_buf.append(targets.cpu().numpy())
        pred_ent_buf.append(mc_res.fused_predictive_entropy.cpu().numpy())
        exp_ent_buf.append(mc_res.fused_expected_entropy.cpu().numpy())
        mi_buf.append(mc_res.fused_mutual_information.cpu().numpy())
        seen += int(images.shape[0])
        if max_samples is not None and seen >= max_samples:
            break

    probs_all = np.concatenate(probs_buf, axis=0)
    y_true = np.concatenate(targets_buf, axis=0)
    pred_ent = np.concatenate(pred_ent_buf, axis=0)
    exp_ent = np.concatenate(exp_ent_buf, axis=0)
    mi_all = np.concatenate(mi_buf, axis=0)

    if max_samples is not None:
        probs_all = probs_all[:max_samples]
        y_true = y_true[:max_samples]
        pred_ent = pred_ent[:max_samples]
        exp_ent = exp_ent[:max_samples]
        mi_all = mi_all[:max_samples]

    y_pred = np.argmax(probs_all, axis=1)
    correct_mask = y_pred == y_true
    cal = compute_calibration_metrics(y_true=y_true, y_prob=probs_all, n_bins=15)

    return {
        "mc_samples": int(mc_samples),
        "num_samples": int(len(y_true)),
        "accuracy": float(np.mean(correct_mask)),
        "calibration": cal,
        "mean_predictive_entropy_bits": float(np.mean(pred_ent)),
        "mean_expected_entropy_bits": float(np.mean(exp_ent)),
        "mean_mutual_information_bits": float(np.mean(mi_all)),
        "mean_mi_correct": float(np.mean(mi_all[correct_mask])) if np.any(correct_mask) else None,
        "mean_mi_incorrect": float(np.mean(mi_all[~correct_mask])) if np.any(~correct_mask) else None,
        "raw_arrays": {
            "predictive_entropy": pred_ent,
            "mutual_information": mi_all,
            "neg_max_prob": 1.0 - np.max(probs_all, axis=1),
        },
    }
