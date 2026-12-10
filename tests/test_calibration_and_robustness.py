"""Tests for probability calibration, confidence clipping, disagreement, RSL regression, and robustness."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from PIL import Image

from food_spoilage.config import AppConfig, SUPPORTED_BACKBONES
from food_spoilage.ensemble.calibration import (
    apply_temperature_scaling,
    build_disagreement_report,
    classify_review_decision,
    compare_fusion_and_calibration,
    compute_confidence_clipped_weights,
    evaluate_entropy_accuracy_relationship,
    fit_temperature_scaler,
)
from food_spoilage.evaluation.robustness import evaluate_ood_uncertainty, evaluate_perturbation_robustness
from food_spoilage.models.registry import build_backbone
from food_spoilage.shelf_life.rsl import evaluate_rsl_predictions


def test_temperature_scaling_reduces_overconfident_nll() -> None:
    torch.manual_seed(0)
    # Overconfident logits (multiplied by 6.0) where ~20% of labels flip
    targets = torch.tensor([0, 1, 2, 3] * 15, dtype=torch.long)
    logits = torch.zeros(60, 4, dtype=torch.float32)
    for i, t in enumerate(targets.tolist()):
        wrong = (t + 1) % 4
        cls = wrong if i % 5 == 0 else t
        logits[i, cls] = 6.0

    raw_nll = torch.nn.functional.cross_entropy(logits, targets).item()
    temp = fit_temperature_scaler(logits, targets)
    assert temp > 1.0
    cal_nll = torch.nn.functional.cross_entropy(logits / temp, targets).item()
    assert cal_nll < raw_nll


def test_confidence_clipped_weights_bounds_dominance() -> None:
    ent = torch.tensor([[0.0, 2.0, 2.0]], dtype=torch.float32)
    w = compute_confidence_clipped_weights(ent, eps=1e-6, entropy_clip_min=0.05)
    assert torch.allclose(w.sum(dim=-1), torch.ones(1), atol=1e-6)
    ratio = float(w[0, 0].item() / w[0, 1].item())
    # Max ratio bounded near 2.0 / 0.05 = 40.0 instead of ~2,000,000x
    assert 39.0 < ratio < 41.0


def test_compare_fusion_calibration_and_disagreement_and_review() -> None:
    torch.manual_seed(42)
    val_targets = torch.tensor([0, 1, 2, 3] * 10, dtype=torch.long)
    test_targets = torch.tensor([0, 1, 2, 3] * 6, dtype=torch.long)

    def _mk_logits(targets: torch.Tensor, scale: float) -> dict[str, torch.Tensor]:
        out = {}
        for offset, name in enumerate(SUPPORTED_BACKBONES):
            lg = torch.randn(len(targets), 4) * 0.6
            for i, y in enumerate(targets.tolist()):
                lg[i, (y + (1 if (i + offset) % 7 == 0 else 0)) % 4] += scale
            out[name] = lg
        return out

    val_logits = _mk_logits(val_targets, 4.0)
    test_logits = _mk_logits(test_targets, 4.0)
    res = compare_fusion_and_calibration(val_logits, val_targets, test_logits, test_targets)
    assert set(res["temperatures"].keys()) == set(SUPPORTED_BACKBONES)
    assert "inverse_entropy_calibrated" in res["fusion_comparison"]
    assert "confidence_clipped_inverse_entropy_calibrated" in res["fusion_comparison"]
    assert len(res["validation_abstention_curve"]) == 8

    # Review decision test
    probs = torch.tensor([[0.95, 0.02, 0.02, 0.01], [0.28, 0.25, 0.24, 0.23]], dtype=torch.float32)
    ent, flags, reasons = classify_review_decision(probs, entropy_threshold=1.25, min_confidence=0.45)
    assert flags == [False, True]
    assert "exceed" in reasons[1] or "entropy" in reasons[1]
    assert ent[1] > 1.9

    # Entropy-accuracy check
    rel = evaluate_entropy_accuracy_relationship(
        np.array([[0.95, 0.02, 0.02, 0.01], [0.90, 0.04, 0.03, 0.03], [0.3, 0.3, 0.2, 0.2], [0.25, 0.25, 0.25, 0.25]]),
        np.array([0, 0, 2, 3]),
        n_bins=2,
    )
    assert len(rel["quantile_bins"]) >= 1

    # Disagreement report
    pm = {
        "efficientnet_b0": np.array([[0.9, 0.1, 0.0, 0.0], [0.8, 0.2, 0.0, 0.0]]),
        "mobilenet_v2": np.array([[0.9, 0.1, 0.0, 0.0], [0.1, 0.8, 0.1, 0.0]]),
        "densenet121": np.array([[0.9, 0.1, 0.0, 0.0], [0.1, 0.1, 0.8, 0.0]]),
    }
    rep = build_disagreement_report(
        model_names=list(SUPPORTED_BACKBONES),
        probs_by_model=pm,
        fused_probs=np.array([[0.9, 0.1, 0.0, 0.0], [0.5, 0.3, 0.2, 0.0]]),
        equal_probs=np.array([[0.9, 0.1, 0.0, 0.0], [0.33, 0.33, 0.34, 0.0]]),
        entropies=np.array([[0.47, 0.47, 0.47], [0.72, 0.92, 0.92]]),
        weights=np.array([[0.33, 0.33, 0.34], [0.4, 0.3, 0.3]]),
        y_true=np.array([0, 1]),
    )
    assert rep["disagreement_count"] == 1
    assert rep["dominant_lowest_entropy_wrong_rate_on_disagreement"] == 1.0


def test_rsl_regression_and_perturbation_and_ood(tmp_path) -> None:
    metrics = evaluate_rsl_predictions([100.0, 50.0, 10.0], [90.0, 50.0, 20.0])
    assert metrics["n_samples"] == 3
    assert math.isclose(metrics["mae_hours"], 20.0 / 3.0, rel_tol=1e-6)
    assert math.isclose(metrics["mean_bias_hours"], 0.0, abs_tol=1e-6)

    img_path = tmp_path / "img.png"
    Image.new("RGB", (64, 64), color=(120, 200, 80)).save(img_path)
    df = pd.DataFrame({"image_path": [str(img_path)], "stage_label": [0]})
    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.models.pretrained = False
    cfg.training.micro_batch_size = 1

    models = {n: build_backbone(n, pretrained=False) for n in SUPPORTED_BACKBONES}
    rob = evaluate_perturbation_robustness(
        models=models,
        test_df=df,
        cfg=cfg,
        perturbations={"clean": lambda im: im, "low_light": lambda im: im},
    )
    assert set(rob.keys()) == {"clean", "low_light"}

    ood = evaluate_ood_uncertainty(models=models, cfg=cfg, num_samples=6)
    assert ood["num_ood_probes"] == 6
    assert 0.0 <= ood["manual_review_rejection_rate"] <= 1.0
