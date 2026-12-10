"""Mathematical and information-theoretic operations for uncertainty-aware fusion."""

from food_spoilage.math_utils.information_theory import (
    compute_inverse_entropy_weights,
    compute_shannon_entropy,
    compute_softmax_probabilities,
    equal_weight_fusion,
    fuse_probabilities,
)

__all__ = [
    "compute_inverse_entropy_weights",
    "compute_shannon_entropy",
    "compute_softmax_probabilities",
    "equal_weight_fusion",
    "fuse_probabilities",
]

