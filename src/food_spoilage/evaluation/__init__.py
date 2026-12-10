"""Evaluation metrics, probability calibration, benchmarking, and ensemble comparison."""

from food_spoilage.evaluation.benchmark import benchmark_inference_suite, measure_latency
from food_spoilage.evaluation.evaluator import evaluate_ensemble_on_loader
from food_spoilage.evaluation.metrics import (
    compute_calibration_metrics,
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_roc_curves,
)

__all__ = [
    "benchmark_inference_suite",
    "compute_calibration_metrics",
    "compute_classification_metrics",
    "evaluate_ensemble_on_loader",
    "measure_latency",
    "plot_confusion_matrix",
    "plot_roc_curves",
]

