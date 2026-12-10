"""Classification, probability calibration, and diagnostic visualization metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from food_spoilage.utils.plotting import configure_matplotlib

configure_matplotlib()
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from food_spoilage.datasets.labeling import STAGE_NAMES
from food_spoilage.exceptions import InvalidInputError


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = 4,
    class_names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compute Accuracy, Macro/Weighted Precision/Recall/F1, Per-Class metrics, CM, and ROC-AUC."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)

    if yt.ndim != 1 or yp.ndim != 1 or yt.shape != yp.shape:
        raise InvalidInputError("y_true and y_pred must be 1D arrays of equal length.")
    if probs.shape != (len(yt), num_classes):
        raise InvalidInputError(f"Expected y_prob shape {(len(yt), num_classes)}, got {probs.shape}.")

    names = class_names or STAGE_NAMES
    labels = list(range(num_classes))

    acc = float(accuracy_score(yt, yp))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        yt, yp, labels=labels, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        yt, yp, labels=labels, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, supp_cls = precision_recall_fscore_support(
        yt, yp, labels=labels, average=None, zero_division=0
    )

    per_class: dict[str, dict[str, float | int]] = {}
    for c_idx in labels:
        label_str = names.get(c_idx, f"Stage {c_idx}")
        per_class[label_str] = {
            "precision": float(p_cls[c_idx]),
            "recall": float(r_cls[c_idx]),
            "f1_score": float(f1_cls[c_idx]),
            "support": int(supp_cls[c_idx]),
        }

    cm = confusion_matrix(yt, yp, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums > 0,
    )

    # Multi-class One-vs-Rest ROC-AUC (only defined when all classes appear in y_true)
    roc_auc_macro: float | None = None
    roc_auc_per_class: dict[str, float | None] = {}
    yt_bin = label_binarize(yt, classes=labels)
    valid_aucs: list[float] = []
    for c_idx in labels:
        label_str = names.get(c_idx, f"Stage {c_idx}")
        col = yt_bin[:, c_idx]
        if len(np.unique(col)) < 2:
            roc_auc_per_class[label_str] = None
        else:
            val = float(roc_auc_score(col, probs[:, c_idx]))
            roc_auc_per_class[label_str] = val
            valid_aucs.append(val)
    if len(valid_aucs) == num_classes:
        roc_auc_macro = float(np.mean(valid_aucs))

    return {
        "accuracy": acc,
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f1_macro),
        "weighted_precision": float(p_weighted),
        "weighted_recall": float(r_weighted),
        "weighted_f1": float(f1_weighted),
        "roc_auc_macro_ovr": roc_auc_macro,
        "roc_auc_per_class": roc_auc_per_class,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
    }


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


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    save_path: str | Path,
    title: str = "Confusion Matrix",
    class_names: dict[int, str] | None = None,
) -> Path:
    """Save a 4x4 confusion matrix figure."""
    arr = np.asarray(cm, dtype=np.int64)
    names = class_names or STAGE_NAMES
    tick_labels = [names.get(i, f"Stage {i}") for i in range(arr.shape[0])]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(arr, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(arr.shape[1]),
        yticks=np.arange(arr.shape[0]),
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        title=title,
        ylabel="True Stage",
        xlabel="Predicted Stage",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    thresh = arr.max() / 2.0 if arr.size > 0 else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                format(arr[i, j], "d"),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
            )

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str | Path,
    title: str = "One-vs-Rest ROC Curves",
    class_names: dict[int, str] | None = None,
) -> Path:
    """Plot per-class OvR ROC curves when each class is present in y_true."""
    names = class_names or STAGE_NAMES
    num_classes = y_prob.shape[1]
    labels = list(range(num_classes))
    yt_bin = label_binarize(y_true, classes=labels)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for c_idx in labels:
        col = yt_bin[:, c_idx]
        if len(np.unique(col)) < 2:
            continue
        fpr, tpr, _ = roc_curve(col, y_prob[:, c_idx])
        auc_val = roc_auc_score(col, y_prob[:, c_idx])
        ax.plot(fpr, tpr, label=f"{names.get(c_idx, f'Stage {c_idx}')} (AUC={auc_val:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize="small")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
