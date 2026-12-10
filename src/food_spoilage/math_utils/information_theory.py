"""Information-theoretic equations for uncertainty-aware ensemble fusion.

Implements the exact equations from Prompt Section 1.B:
1. Softmax probability distribution P_i
2. Shannon predictive entropy: H(P_i) = -sum_k p_ik * log2(p_ik)
3. Dynamic weight: W_i = [1 / (H(P_i) + eps)] / sum_j [1 / (H(P_j) + eps)], eps = 1e-6
4. Fused probability: P_fused = sum_i (W_i * P_i)

All operations execute in float32 to prevent float16 overflow on 1 / eps = 1e6.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from food_spoilage.exceptions import InvalidInputError


def _validate_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise InvalidInputError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}.")
    if tensor.numel() == 0:
        raise InvalidInputError(f"{name} cannot be empty.")
    if not torch.isfinite(tensor).all():
        raise InvalidInputError(f"{name} contains NaN or Inf values.")


def compute_softmax_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """Compute numerically stable float32 softmax probabilities along the last axis."""
    _validate_finite_tensor(logits, "logits")
    if logits.ndim < 1:
        raise InvalidInputError("logits must have at least 1 dimension.")
    return F.softmax(logits.float(), dim=-1)


def compute_shannon_entropy(probs: torch.Tensor) -> torch.Tensor:
    """Compute base-2 Shannon predictive entropy H(P) = -sum(p * log2(p)) in bits.

    Uses `torch.xlogy(p, p)` so exact zeros contribute 0.0 without NaN propagation.
    Output shape equals `probs.shape[:-1]`.
    """
    _validate_finite_tensor(probs, "probs")
    if probs.ndim < 1:
        raise InvalidInputError("probs must have at least 1 dimension.")

    p = probs.float()
    if (p < -1e-6).any() or (p > 1.0 + 1e-6).any():
        raise InvalidInputError("Probabilities must lie within [0, 1].")

    p_clipped = p.clamp(min=0.0, max=1.0)
    row_sums = p_clipped.sum(dim=-1)
    if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4):
        raise InvalidInputError("Probability distributions must sum to 1 along the last axis.")

    # -p * log2(p) = -xlogy(p, p) / ln(2)
    entropy = -(torch.xlogy(p_clipped, p_clipped) / math.log(2.0)).sum(dim=-1)
    # Guard against tiny negative zero artifacts from float arithmetic
    return entropy.clamp(min=0.0)


def compute_inverse_entropy_weights(
    entropies: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute dynamic weights W_i = [1 / (H(P_i) + eps)] / sum_j [1 / (H(P_j) + eps)].

    Args:
        entropies: Tensor of shape `(..., M)` where M is the number of ensemble models.
        eps: Numerical stabilization constant (paper specifies `1e-6`).
    """
    _validate_finite_tensor(entropies, "entropies")
    if eps <= 0.0:
        raise InvalidInputError(f"Stabilization constant eps must be > 0, got {eps}.")
    if entropies.ndim < 1 or entropies.shape[-1] < 1:
        raise InvalidInputError("entropies must have shape (..., M) with M >= 1.")

    h = entropies.float()
    if (h < 0.0).any():
        raise InvalidInputError("Shannon entropies cannot be negative.")

    inv_entropy = 1.0 / (h + float(eps))
    denom = inv_entropy.sum(dim=-1, keepdim=True)
    return inv_entropy / denom


def fuse_probabilities(
    probs_stack: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Compute weighted probability distribution P_fused = sum_i W_i * P_i.

    Args:
        probs_stack: Tensor of shape `(B, M, C)` (or `(M, C)` for single sample).
        weights: Tensor of shape `(B, M)` (or `(M,)`).
    """
    _validate_finite_tensor(probs_stack, "probs_stack")
    _validate_finite_tensor(weights, "weights")

    if probs_stack.ndim == 2 and weights.ndim == 1:
        if probs_stack.shape[0] != weights.shape[0]:
            raise InvalidInputError("Model count mismatch between probs_stack and weights.")
        fused = (weights.float().unsqueeze(-1) * probs_stack.float()).sum(dim=0)
        return fused

    if probs_stack.ndim == 3 and weights.ndim == 2:
        if probs_stack.shape[:2] != weights.shape:
            raise InvalidInputError(
                f"Shape mismatch: probs_stack={tuple(probs_stack.shape)}, weights={tuple(weights.shape)}."
            )
        fused = (weights.float().unsqueeze(-1) * probs_stack.float()).sum(dim=1)
        return fused

    raise InvalidInputError(
        f"Unsupported shapes for probs_stack {tuple(probs_stack.shape)} and weights {tuple(weights.shape)}."
    )


def equal_weight_fusion(probs_stack: torch.Tensor) -> torch.Tensor:
    """Baseline equal-weight ensemble probability average P_equal = (1/M) * sum_i P_i."""
    _validate_finite_tensor(probs_stack, "probs_stack")
    if probs_stack.ndim == 2:
        return probs_stack.float().mean(dim=0)
    if probs_stack.ndim == 3:
        return probs_stack.float().mean(dim=1)
    raise InvalidInputError(
        f"Expected probs_stack shape (M, C) or (B, M, C), got {tuple(probs_stack.shape)}."
    )


def compute_normalized_entropy(probs: torch.Tensor) -> torch.Tensor:
    """Normalize base-2 Shannon entropy by maximum entropy log2(C) into [0, 1]."""
    entropy = compute_shannon_entropy(probs)
    num_classes = probs.shape[-1]
    if num_classes < 2:
        return torch.zeros_like(entropy)
    max_entropy = math.log2(float(num_classes))
    return (entropy / max_entropy).clamp(0.0, 1.0)


