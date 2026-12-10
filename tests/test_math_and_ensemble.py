"""Mathematical verification tests for entropy, dynamic weighting, and ensemble fusion."""

from __future__ import annotations

import math

import pytest
import torch

from food_spoilage.ensemble.fusion import UncertaintyAwareEnsemble
from food_spoilage.exceptions import InvalidInputError
from food_spoilage.math_utils.information_theory import (
    compute_inverse_entropy_weights,
    compute_normalized_entropy,
    compute_shannon_entropy,
    compute_softmax_probabilities,
    equal_weight_fusion,
    fuse_probabilities,
)
from food_spoilage.models.registry import build_backbone


def test_softmax_validity_and_shift_invariance() -> None:
    logits = torch.tensor([[2.0, 0.5, -1.0, 3.5], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    probs = compute_softmax_probabilities(logits)
    assert probs.shape == (2, 4)
    assert ((probs >= 0.0) & (probs <= 1.0)).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-6)

    shifted = compute_softmax_probabilities(logits + 1000.0)
    assert torch.allclose(probs, shifted, atol=1e-6)


def test_shannon_entropy_hand_calculated_distributions() -> None:
    probs = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],       # 0.0 bits
            [0.5, 0.5, 0.0, 0.0],       # 1.0 bit
            [0.25, 0.25, 0.25, 0.25],   # 2.0 bits
        ],
        dtype=torch.float32,
    )
    h = compute_shannon_entropy(probs)
    expected = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32)
    assert torch.allclose(h, expected, atol=1e-6)
    assert torch.isfinite(h).all()

    u = compute_normalized_entropy(probs)
    assert torch.allclose(u, torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32), atol=1e-6)


def test_dynamic_weights_and_fused_probs_exact_manual_case() -> None:
    # Hand-calculated example from Phase 1 Section 3.3:
    # H = [0.0, 1.0, 2.0], eps = 1e-6
    h = torch.tensor([[0.0, 1.0, 2.0]], dtype=torch.float32)
    eps = 1e-6
    weights = compute_inverse_entropy_weights(h, eps=eps)

    raw = [1.0 / (0.0 + eps), 1.0 / (1.0 + eps), 1.0 / (2.0 + eps)]
    total = sum(raw)
    expected_w = torch.tensor([[r / total for r in raw]], dtype=torch.float32)

    assert torch.allclose(weights, expected_w, atol=1e-6)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1), atol=1e-6)

    probs_stack = torch.tensor(
        [
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0, 0.0],
                [0.25, 0.25, 0.25, 0.25],
            ]
        ],
        dtype=torch.float32,
    )
    fused = fuse_probabilities(probs_stack, weights)
    assert fused.shape == (1, 4)
    assert ((fused >= 0.0) & (fused <= 1.0)).all()
    assert torch.allclose(fused.sum(dim=-1), torch.ones(1), atol=1e-6)
    assert int(torch.argmax(fused, dim=-1).item()) == 0

    # Equal entropies must produce exact equal weights [1/3, 1/3, 1/3]
    equal_h = torch.tensor([[1.2, 1.2, 1.2]], dtype=torch.float32)
    eq_w = compute_inverse_entropy_weights(equal_h, eps=eps)
    assert torch.allclose(eq_w, torch.full((1, 3), 1.0 / 3.0), atol=1e-6)
    assert torch.allclose(
        fuse_probabilities(probs_stack, eq_w),
        equal_weight_fusion(probs_stack),
        atol=1e-6,
    )


def test_ensemble_from_logits_batch_and_float16_stability() -> None:
    models = {
        "efficientnet_b0": build_backbone("efficientnet_b0", pretrained=False),
        "mobilenet_v2": build_backbone("mobilenet_v2", pretrained=False),
        "densenet121": build_backbone("densenet121", pretrained=False),
    }
    ensemble = UncertaintyAwareEnsemble(models, eps=1e-6)

    # Very peaked logits in float16 would overflow 1/eps in float16 if not upcast to float32
    logits = {
        "efficientnet_b0": torch.tensor([[50.0, -20.0, -20.0, -20.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float16),
        "mobilenet_v2": torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 4.0, 0.0, 0.0]], dtype=torch.float16),
        "densenet121": torch.tensor([[0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0]], dtype=torch.float16),
    }
    pred = ensemble.fuse_from_logits(logits)
    assert pred.fused_probs.dtype == torch.float32
    assert pred.fused_probs.shape == (2, 4)
    assert torch.isfinite(pred.fused_probs).all()
    assert torch.allclose(pred.weights.sum(dim=-1), torch.ones(2), atol=1e-6)
    assert torch.allclose(pred.fused_probs.sum(dim=-1), torch.ones(2), atol=1e-6)
    assert set(pred.predicted_stages.tolist()).issubset({0, 1, 2, 3})


def test_information_theory_invalid_inputs() -> None:
    with pytest.raises(InvalidInputError):
        compute_softmax_probabilities(torch.tensor([[math.nan, 0.0, 0.0, 0.0]]))
    with pytest.raises(InvalidInputError):
        compute_shannon_entropy(torch.tensor([[0.5, 0.5, 0.5, 0.0]]))
    with pytest.raises(InvalidInputError):
        compute_inverse_entropy_weights(torch.tensor([[-0.1, 0.5, 0.5]]))
    with pytest.raises(InvalidInputError):
        compute_inverse_entropy_weights(torch.tensor([[0.5, 0.5, 0.5]]), eps=0.0)

