"""Uncertainty-Aware Dynamic Entropy Ensemble for multi-CNN freshness classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn as nn

from food_spoilage.exceptions import InvalidInputError
from food_spoilage.math_utils.information_theory import (
    compute_inverse_entropy_weights,
    compute_shannon_entropy,
    compute_softmax_probabilities,
    equal_weight_fusion,
    fuse_probabilities,
)


@dataclass
class EnsemblePrediction:
    """Structured batch output produced by UncertaintyAwareEnsemble."""

    model_names: list[str]
    logits_by_model: dict[str, torch.Tensor]
    probs_by_model: dict[str, torch.Tensor]
    entropies: torch.Tensor          # (B, M)
    weights: torch.Tensor            # (B, M)
    fused_probs: torch.Tensor        # (B, 4)
    equal_probs: torch.Tensor        # (B, 4)
    predicted_stages: torch.Tensor   # (B,)
    equal_predicted_stages: torch.Tensor  # (B,)


class UncertaintyAwareEnsemble(nn.Module):
    """Dynamic entropy-weighted multi-backbone ensemble (Prompt Section 1.B)."""

    def __init__(
        self,
        models: Mapping[str, nn.Module],
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not models:
            raise InvalidInputError("UncertaintyAwareEnsemble requires at least one model.")
        if eps <= 0.0:
            raise InvalidInputError(f"Ensemble eps must be > 0, got {eps}.")

        self.model_names = list(models.keys())
        self.models = nn.ModuleDict(models)
        self.eps = float(eps)

    def fuse_from_logits(
        self,
        logits_by_model: Mapping[str, torch.Tensor],
    ) -> EnsemblePrediction:
        """Execute softmax, Shannon entropy, inverse-entropy weighting, and argmax from logits."""
        if set(logits_by_model.keys()) != set(self.model_names):
            raise InvalidInputError(
                f"Expected logits for {self.model_names}, got {list(logits_by_model.keys())}."
            )

        probs_by_model: dict[str, torch.Tensor] = {}
        probs_list: list[torch.Tensor] = []
        entropies_list: list[torch.Tensor] = []

        for name in self.model_names:
            logits = logits_by_model[name]
            if logits.ndim != 2 or logits.shape[1] != 4:
                raise InvalidInputError(
                    f"Model '{name}' logits must have shape (B, 4), got {tuple(logits.shape)}."
                )
            probs = compute_softmax_probabilities(logits)
            entropy = compute_shannon_entropy(probs)
            probs_by_model[name] = probs
            probs_list.append(probs)
            entropies_list.append(entropy)

        probs_stack = torch.stack(probs_list, dim=1)       # (B, M, 4)
        entropies = torch.stack(entropies_list, dim=1)     # (B, M)
        weights = compute_inverse_entropy_weights(entropies, eps=self.eps)  # (B, M)
        fused_probs = fuse_probabilities(probs_stack, weights)              # (B, 4)
        equal_probs = equal_weight_fusion(probs_stack)                      # (B, 4)

        predicted_stages = torch.argmax(fused_probs, dim=-1)
        equal_predicted_stages = torch.argmax(equal_probs, dim=-1)

        return EnsemblePrediction(
            model_names=self.model_names,
            logits_by_model={k: logits_by_model[k].float() for k in self.model_names},
            probs_by_model=probs_by_model,
            entropies=entropies,
            weights=weights,
            fused_probs=fused_probs,
            equal_probs=equal_probs,
            predicted_stages=predicted_stages,
            equal_predicted_stages=equal_predicted_stages,
        )

    def forward(self, x: torch.Tensor) -> EnsemblePrediction:
        """Run all backbone forward passes on `(B, 3, 224, 224)` and fuse predictions."""
        if x.ndim != 4 or x.shape[1] != 3:
            raise InvalidInputError(f"Expected image tensor (B, 3, H, W), got {tuple(x.shape)}.")

        logits_by_model: dict[str, torch.Tensor] = {}
        for name in self.model_names:
            logits_by_model[name] = self.models[name](x)
        return self.fuse_from_logits(logits_by_model)

