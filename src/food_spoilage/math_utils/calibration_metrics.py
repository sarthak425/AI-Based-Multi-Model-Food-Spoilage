"""Probability calibration scoring helpers (ECE, multi-class Brier score, NLL)."""

from __future__ import annotations

import numpy as np


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute Expected Calibration Error (ECE), multi-class Brier score, and NLL."""
    yt = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    n, num_classes = probs.shape

    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == yt).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b_idx in range(n_bins):
        lo, hi = bin_edges[b_idx], bin_edges[b_idx + 1]
        if b_idx == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = float(accuracies[mask].mean())
            bin_conf = float(confidences[mask].mean())
            ece += (float(mask.sum()) / n) * abs(bin_acc - bin_conf)

    one_hot = np.zeros((n, num_classes), dtype=np.float64)
    one_hot[np.arange(n), yt] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    true_probs = np.clip(probs[np.arange(n), yt], 1e-12, 1.0)
    nll = float(-np.mean(np.log(true_probs)))

    return {"ece": float(ece), "brier_score": brier, "nll": nll}
