"""Tests for Grad-CAM++ dimensions, non-inplace hook safety, and ensemble overlays."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from food_spoilage.config import SUPPORTED_BACKBONES
from food_spoilage.explainability.faithfulness import (
    compute_deletion_insertion_auc,
    compute_ensemble_deletion_insertion,
)
from food_spoilage.explainability.gradcam_pp import (
    GradCAMPlusPlus,
    generate_ensemble_gradcam_pp,
)
from food_spoilage.models.registry import build_backbone


@pytest.mark.parametrize("backbone_name", SUPPORTED_BACKBONES)
def test_gradcam_pp_single_backbone_and_training_mode_preserved(backbone_name: str) -> None:
    model = build_backbone(backbone_name, pretrained=False, dropout=0.35, num_classes=4)
    model.train()  # Verify mode is restored after generation

    explainer = GradCAMPlusPlus(model)
    x = torch.randn(2, 3, 224, 224)
    heatmaps, logits = explainer.generate(x, target_classes=torch.tensor([0, 2]))

    assert model.training is True
    assert heatmaps.shape == (2, 224, 224)
    assert logits.shape == (2, 4)
    assert torch.isfinite(heatmaps).all()
    assert ((heatmaps >= 0.0) & (heatmaps <= 1.0)).all()


def test_ensemble_gradcam_pp_and_faithfulness() -> None:
    models = {
        name: build_backbone(name, pretrained=False, dropout=0.35, num_classes=4).eval()
        for name in SUPPORTED_BACKBONES
    }
    x = torch.randn(2, 3, 224, 224)
    weights = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]], dtype=torch.float32)
    stages = torch.tensor([0, 3], dtype=torch.long)
    rgbs = [np.full((224, 224, 3), 120, dtype=np.uint8) for _ in range(2)]

    res = generate_ensemble_gradcam_pp(
        models=models,
        input_tensor=x,
        ensemble_weights=weights,
        ensemble_predicted_stages=stages,
        rgb_images=rgbs,
        target_mode="ensemble_predicted",
    )

    assert set(res.heatmaps_by_model.keys()) == set(SUPPORTED_BACKBONES)
    for name in SUPPORTED_BACKBONES:
        assert res.heatmaps_by_model[name].shape == (2, 224, 224)
        assert len(res.overlays_by_model[name]) == 2
        assert res.overlays_by_model[name][0].shape == (224, 224, 3)
        assert res.overlays_by_model[name][0].dtype == np.uint8

    assert res.ensemble_heatmap.shape == (2, 224, 224)
    assert ((res.ensemble_heatmap >= 0.0) & (res.ensemble_heatmap <= 1.0)).all()
    assert len(res.ensemble_overlays) == 2
    assert len(res.ensemble_raw_heatmaps_rgb) == 2
    assert set(res.raw_heatmaps_rgb_by_model.keys()) == set(SUPPORTED_BACKBONES)

    auc = compute_deletion_insertion_auc(
        models["mobilenet_v2"],
        x[:1],
        res.heatmaps_by_model["mobilenet_v2"][0],
        target_class=0,
        steps=4,
    )
    assert 0.0 <= auc["deletion_auc"] <= 1.0
    assert 0.0 <= auc["insertion_auc"] <= 1.0
    assert len(auc["fractions"]) == 5
    assert len(auc["deletion_curve"]) == 5
    assert len(auc["insertion_curve"]) == 5

    ens_auc = compute_ensemble_deletion_insertion(
        models=models,
        image_tensor=x[:1],
        heatmap=res.ensemble_heatmap[0],
        target_class=0,
        steps=4,
    )
    assert 0.0 <= ens_auc["deletion_auc"] <= 1.0
    assert 0.0 <= ens_auc["insertion_auc"] <= 1.0
    assert len(ens_auc["deletion_curve"]) == 5

