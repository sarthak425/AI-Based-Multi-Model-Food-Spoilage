"""Tests for CNN backbone architectures, dimensions, gradients, and checkpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from food_spoilage.config import SUPPORTED_BACKBONES
from food_spoilage.exceptions import CheckpointError, ConfigurationError, InvalidInputError
from food_spoilage.models.backbones import BACKBONE_FEATURE_DIMS, SpoilageBackbone, count_parameters
from food_spoilage.models.registry import build_backbone, load_checkpoint, save_checkpoint

EXPECTED_4CLASS_PARAMS = {
    "efficientnet_b0": 4_012_672,
    "mobilenet_v2": 2_228_996,
    "densenet121": 6_957_956,
}


@pytest.mark.parametrize("backbone_name", SUPPORTED_BACKBONES)
def test_backbone_dimensions_params_and_gradients(backbone_name: str) -> None:
    model = build_backbone(backbone_name, pretrained=False, dropout=0.35, num_classes=4)
    model.train()

    params = count_parameters(model)
    assert params["total"] == EXPECTED_4CLASS_PARAMS[backbone_name]
    assert params["trainable"] == EXPECTED_4CLASS_PARAMS[backbone_name]

    x = torch.randn(2, 3, 224, 224)
    feats = model.forward_features(x)
    assert feats.shape == (2, BACKBONE_FEATURE_DIMS[backbone_name], 7, 7)

    logits = model(x)
    assert logits.shape == (2, 4)

    loss = logits.sum()
    loss.backward()
    grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert any(g > 0.0 for g in grad_norms)


@pytest.mark.parametrize("backbone_name", SUPPORTED_BACKBONES)
def test_checkpoint_save_and_load_roundtrip(tmp_path: Path, backbone_name: str) -> None:
    model = build_backbone(backbone_name, pretrained=False, dropout=0.35, num_classes=4)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        expected_logits = model(x)

    ckpt_path = save_checkpoint(
        path=tmp_path / f"{backbone_name}.pt",
        model=model,
        epoch=5,
        metrics={"val_macro_f1": 0.85},
    )
    loaded, payload = load_checkpoint(ckpt_path, device="cpu", expected_backbone=backbone_name)
    assert payload["epoch"] == 5
    with torch.no_grad():
        actual_logits = loaded(x)
    assert torch.allclose(expected_logits, actual_logits, atol=1e-6)


def test_backbone_and_checkpoint_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        SpoilageBackbone("resnet50", pretrained=False)
    with pytest.raises(ConfigurationError):
        SpoilageBackbone("mobilenet_v2", num_classes=3, pretrained=False)
    with pytest.raises(InvalidInputError):
        m = SpoilageBackbone("mobilenet_v2", pretrained=False)
        m(torch.randn(1, 4, 224, 224))
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path / "does_not_exist.pt")

    m = SpoilageBackbone("mobilenet_v2", pretrained=False)
    ckpt = save_checkpoint(tmp_path / "mv2.pt", m, epoch=1)
    with pytest.raises(CheckpointError):
        load_checkpoint(ckpt, expected_backbone="densenet121")

