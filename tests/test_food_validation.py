"""Unit and integration tests for Food Image Validation, Non-Food Rejection, and OOD Gating."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch

from food_spoilage.config import AppConfig, FoodValidationConfig
from food_spoilage.exceptions import CheckpointError
from food_spoilage.inference.predictor import FoodSpoilagePredictor
from food_spoilage.models.registry import build_backbone
from food_spoilage.preprocessing.transforms import preprocess_batch
from food_spoilage.validation.food_gate import (
    FOOD_GATE_CLASSES,
    REJECTION_USER_MESSAGE,
    UNCERTAIN_USER_MESSAGE,
    FoodImageValidator,
    FoodValidatorNet,
    compute_binary_classification_metrics,
    fit_food_gate_calibration,
    load_food_validator_checkpoint,
    save_food_validator_checkpoint,
)


def _solid_rgb_image(color: tuple[int, int, int], size: tuple[int, int] = (224, 224)) -> Image.Image:
    return Image.new("RGB", size, color=color)


def test_food_validator_net_dimensions_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = FoodValidatorNet(pretrained=False, dropout=0.25)
    model.eval()
    x = torch.randn(3, 3, 224, 224)
    logits, emb_norm = model.forward_with_features(x)
    assert logits.shape == (3, 2)
    assert emb_norm.shape == (3, model.embedding_dim)
    norms = torch.norm(emb_norm, p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    cal = fit_food_gate_calibration(
        val_logits=torch.tensor([[2.0, -2.0], [-2.0, 2.0], [-1.5, 2.5], [3.0, -2.5]]),
        val_embeddings=torch.cat([torch.randn(2, model.embedding_dim), torch.ones(2, model.embedding_dim)], dim=0),
        val_labels=torch.tensor([0, 1, 1, 0]),
        train_food_embeddings=torch.ones(6, model.embedding_dim) + 0.01 * torch.randn(6, model.embedding_dim),
        num_prototypes=2,
    )
    ckpt = tmp_path / "best_food_validator.pt"
    save_food_validator_checkpoint(
        model,
        ckpt,
        calibration={k: v for k, v in cal.items() if k != "prototypes"},
        food_prototypes=cal["prototypes"],
    )
    loaded, payload = load_food_validator_checkpoint(ckpt, device="cpu")
    assert tuple(payload["classes"]) == FOOD_GATE_CLASSES
    loaded_logits = loaded(x)
    assert torch.allclose(logits, loaded_logits, atol=1e-5)

    # Corrupted class mapping raises CheckpointError
    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"classes": ["wrong"], "state_dict": model.state_dict()}, bad_ckpt)
    with pytest.raises(CheckpointError):
        load_food_validator_checkpoint(bad_ckpt, device="cpu")


class _ControlledFoodGateModel(FoodValidatorNet):
    """Deterministic linear gate mapping green-channel intensity to food vs non-food logits/embeddings."""

    def __init__(self) -> None:
        super().__init__(pretrained=False, dropout=0.0)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Channel 1 mean: green/bright food > 0.2 -> food, negative -> non_food, ~0 -> uncertain, ch2 extreme -> OOD
        ch1 = x[:, 1].mean(dim=(1, 2))
        ch0 = x[:, 0].mean(dim=(1, 2))
        ch2 = x[:, 2].mean(dim=(1, 2))

        logits = torch.zeros((x.shape[0], 2), dtype=torch.float32, device=x.device)
        emb = torch.zeros((x.shape[0], self.embedding_dim), dtype=torch.float32, device=x.device)
        for i in range(x.shape[0]):
            if float(ch2[i]) > 1.2 and float(ch1[i]) > 0.5:
                # High p_food BUT unfamiliar embedding direction -> tests OOD protection beyond softmax!
                logits[i, 0], logits[i, 1] = -1.5, 2.0
                emb[i, 5] = 1.0
            elif float(ch1[i]) > 0.4 and float(ch0[i]) < 0.5:
                logits[i, 0], logits[i, 1] = -3.0, 3.0
                emb[i, 0] = 1.0
            elif abs(float(ch1[i]) - float(ch0[i])) < 0.2 and float(ch0[i]) < 0.2:
                logits[i, 0], logits[i, 1] = -0.1, 0.2  # Borderline p_food ~0.57 -> uncertain
                emb[i, 0] = 1.0
            else:
                logits[i, 0], logits[i, 1] = 3.2, -3.0  # Strong non-food -> rejected
                emb[i, 1] = 1.0
        return logits, emb


def test_food_gate_reject_uncertain_ood_and_predictor_short_circuit() -> None:
    proto = torch.zeros((1, 1024), dtype=torch.float32)
    proto[0, 0] = 1.0
    gate_cfg = FoodValidationConfig(
        food_accept_threshold=0.72,
        food_reject_threshold=0.38,
        uncertain_entropy_threshold=0.78,
        ood_uncertain_distance=0.35,
        ood_reject_distance=1.20,
    )
    validator = FoodImageValidator(
        model=_ControlledFoodGateModel(),
        cfg=gate_cfg,
        device="cpu",
        temperature=1.0,
        food_prototypes=proto,
    )

    cfg = AppConfig()
    cfg.project.device = "cpu"
    backbones = {n: build_backbone(n, pretrained=False, num_classes=4) for n in cfg.models.backbones}
    call_counts = {n: 0 for n in cfg.models.backbones}
    for name, mod in backbones.items():
        def _hook(_module: torch.nn.Module, _inp: tuple, _out: torch.Tensor, n: str = name) -> None:
            call_counts[n] += 1
        mod.register_forward_hook(_hook)

    predictor = FoodSpoilagePredictor(models=backbones, cfg=cfg, food_validator=validator)

    # 1) Pure non-food upload -> REJECTED immediately without ANY 3-CNN forward calls!
    non_food_img = _solid_rgb_image((240, 20, 20))
    rej_preds, _ = predictor.predict_batch([non_food_img], t_amb_celsius=20.0, explain=True)
    rej = rej_preds[0]
    assert rej.food_accepted is False
    assert rej.validation_status == "rejected"
    assert rej.predicted_stage is None
    assert rej.predicted_label is None
    assert rej.rsl_hours is None
    assert rej.gradcam_status == "skipped_food_gate"
    assert rej.food_validation is not None
    assert rej.food_validation["user_message"] == REJECTION_USER_MESSAGE
    assert all(v == 0 for v in call_counts.values())

    # 2) Uncertain & Unfamiliar OOD images -> HELD as UNCERTAIN without running freshness CNNs!
    uncertain_img = _solid_rgb_image((125, 118, 120))
    ood_edge_img = _solid_rgb_image((100, 220, 245))
    unc_preds, _ = predictor.predict_batch([uncertain_img, ood_edge_img], explain=False)
    for u in unc_preds:
        assert u.food_accepted is False
        assert u.validation_status == "uncertain"
        assert u.predicted_stage is None
        assert u.review_required is True
        assert u.food_validation is not None
        assert u.food_validation["user_message"] == UNCERTAIN_USER_MESSAGE
    assert unc_preds[1].food_validation["is_ood"] is True
    assert all(v == 0 for v in call_counts.values())

    # 3) Mixed batch [food, non_food] -> ONLY the accepted food image reaches the 3 freshness CNNs!
    food_img = _solid_rgb_image((40, 220, 40))
    mixed_preds, _ = predictor.predict_batch([food_img, non_food_img], t_amb_celsius=12.0, explain=False)
    assert mixed_preds[0].food_accepted is True
    assert mixed_preds[0].validation_status == "accepted"
    assert mixed_preds[0].predicted_stage in (0, 1, 2, 3)
    assert mixed_preds[0].rsl_hours is not None
    assert mixed_preds[1].food_accepted is False
    assert mixed_preds[1].predicted_stage is None
    assert all(v == 1 for v in call_counts.values())

    # 4) Binary classification + FAR metric verification
    eval_tensor, _ = preprocess_batch([food_img, non_food_img, uncertain_img], cfg=cfg.data)
    eval_outcomes = validator.evaluate_batch(eval_tensor)
    metrics = compute_binary_classification_metrics([1, 0, 0], eval_outcomes)
    assert metrics["false_acceptance_rate_non_food"] == 0.0
    assert metrics["food_metrics"]["precision"] == 1.0
    assert metrics["food_metrics"]["recall"] == 1.0
    assert metrics["non_food_metrics"]["accepted_false_accept"] == 0
