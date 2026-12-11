"""Tests for Monte Carlo Dropout epistemic uncertainty, McNemar test, and OOD separation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from food_spoilage.config import AppConfig
from food_spoilage.ensemble.mc_dropout import (
    compute_ood_separation_metrics,
    evaluate_mc_dropout_on_loader,
    mc_dropout_predict_ensemble,
    mc_dropout_predict_single,
    mcnemar_exact_test,
)
from food_spoilage.evaluation.robustness import evaluate_ood_uncertainty
from food_spoilage.exceptions import InvalidInputError
from food_spoilage.inference.predictor import FoodSpoilagePredictor
from food_spoilage.models.registry import build_backbone


def test_mc_dropout_decomposes_uncertainty_and_preserves_batchnorm_eval() -> None:
    torch.manual_seed(7)
    # DenseNet121 maintains non-collapsed untrained features, while MobileNetV2 verifies BN freeze
    dense = build_backbone("densenet121", num_classes=4, dropout=0.35, pretrained=False)
    mobile = build_backbone("mobilenet_v2", num_classes=4, dropout=0.35, pretrained=False)
    dense.eval()
    mobile.eval()
    x = torch.randn(2, 3, 224, 224)

    out = mc_dropout_predict_single(dense, x, mc_samples=8, temperature=1.0)
    assert out["mean_probs"].shape == (2, 4)
    assert out["prob_std"].shape == (2, 4)
    assert torch.allclose(out["mean_probs"].sum(dim=-1), torch.ones(2), atol=1e-5)
    # Epistemic MI = H(mean P) - mean(H(P_t)) >= 0
    assert torch.all(out["mutual_information"] >= 0.0)
    assert torch.any(out["prob_std"] > 0.0)

    out_mob = mc_dropout_predict_single(mobile, x, mc_samples=5, temperature=1.0)
    assert torch.all(out_mob["mutual_information"] >= 0.0)
    # Verify BatchNorm layers remained in eval mode after MC Dropout run
    for mod in (*dense.modules(), *mobile.modules()):
        if isinstance(mod, torch.nn.BatchNorm2d):
            assert mod.training is False
    assert dense.training is False
    assert mobile.training is False

    with pytest.raises(InvalidInputError):
        mc_dropout_predict_single(dense, x, mc_samples=1)


def test_mc_dropout_ensemble_and_predictor_integration(tmp_path) -> None:
    torch.manual_seed(11)
    cfg = AppConfig()
    cfg.project.device = "cpu"
    models = {
        "efficientnet_b0": build_backbone("efficientnet_b0", pretrained=False, dropout=0.35),
        "mobilenet_v2": build_backbone("mobilenet_v2", pretrained=False, dropout=0.35),
        "densenet121": build_backbone("densenet121", pretrained=False, dropout=0.35),
    }
    x = torch.randn(2, 3, 224, 224)
    mc_ens = mc_dropout_predict_ensemble(models, x, mc_samples=5, eps=1e-6)
    assert mc_ens.fused_mean_probs.shape == (2, 4)
    assert torch.allclose(mc_ens.weights.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.all(mc_ens.fused_mutual_information >= 0.0)

    # Also test FoodSpoilagePredictor with mc_samples=4
    img_path = tmp_path / "probe.png"
    from PIL import Image
    Image.new("RGB", (128, 128), color=(90, 140, 60)).save(img_path)

    predictor = FoodSpoilagePredictor(models=models, cfg=cfg)
    preds, _ = predictor.predict_batch([img_path], explain=False, mc_samples=4)
    assert len(preds) == 1
    assert preds[0].mc_dropout is not None
    assert preds[0].mc_dropout["mc_samples"] == 4
    assert preds[0].mc_dropout["epistemic_mutual_information_bits"] >= 0.0
    assert set(preds[0].mc_dropout["per_model_mutual_information_bits"].keys()) == set(models.keys())


def test_mcnemar_exact_and_ood_separation_metrics() -> None:
    yt = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    pa = np.array([0, 1, 1, 0, 2, 2, 3, 0])
    pb = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    mc_res = mcnemar_exact_test(yt, pa, pb)
    assert mc_res["only_a_correct"] == 0
    assert mc_res["only_b_correct"] == 3
    assert mc_res["discordant_pairs"] == 3
    assert 0.0 <= mc_res["exact_p_value"] <= 1.0

    # Perfect separation between ID (low entropy) and OOD (high entropy)
    sep = compute_ood_separation_metrics(
        id_entropy=np.array([0.1, 0.2, 0.15, 0.3]),
        ood_entropy=np.array([1.7, 1.8, 1.9, 1.6]),
        id_neg_msp=np.array([0.05, 0.1, 0.08, 0.12]),
        ood_neg_msp=np.array([0.65, 0.70, 0.72, 0.68]),
        id_energy=np.array([-5.0, -4.5, -4.8, -4.2]),
        ood_energy=np.array([-1.0, -0.5, -0.8, -1.2]),
        id_mc_mi=np.array([0.01, 0.02, 0.01, 0.03]),
        ood_mc_mi=np.array([0.25, 0.30, 0.28, 0.35]),
    )
    assert sep["auroc_fused_entropy"] == pytest.approx(1.0)
    assert sep["auroc_free_energy"] == pytest.approx(1.0)
    assert sep["auroc_mc_mutual_information"] == pytest.approx(1.0)
    assert sep["fpr95_fused_entropy"] == pytest.approx(0.0)


def test_ood_uncertainty_with_id_logits_and_loader_mc() -> None:
    cfg = AppConfig()
    cfg.project.device = "cpu"
    models = {
        name: build_backbone(name, pretrained=False, dropout=0.35)
        for name in cfg.models.backbones
    }
    id_logits = {name: torch.randn(6, 4) for name in models}
    res = evaluate_ood_uncertainty(
        models=models,
        cfg=cfg,
        num_samples=8,
        id_logits_dict=id_logits,
        id_mc_mi=np.full(6, 0.02),
        mc_samples=3,
    )
    assert "ood_mc_dropout" in res
    assert "ood_separation" in res
    assert 0.0 <= res["ood_separation"]["auroc_fused_entropy"] <= 1.0

    # Quick loader evaluation smoke check
    ds = torch.utils.data.TensorDataset(torch.randn(4, 3, 224, 224), torch.tensor([0, 1, 2, 3]))
    loader = torch.utils.data.DataLoader(ds, batch_size=2)
    mc_eval = evaluate_mc_dropout_on_loader(
        models=models, loader=loader, device=torch.device("cpu"), mc_samples=3
    )
    assert mc_eval["num_samples"] == 4
    assert mc_eval["mean_mutual_information_bits"] >= 0.0
