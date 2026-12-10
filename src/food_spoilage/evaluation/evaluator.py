"""Full comparative evaluation across individual backbones, equal baseline, and dynamic ensemble."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from food_spoilage.config import AppConfig
from food_spoilage.ensemble.fusion import UncertaintyAwareEnsemble
from food_spoilage.evaluation.benchmark import benchmark_inference_suite
from food_spoilage.evaluation.metrics import (
    compute_calibration_metrics,
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_roc_curves,
)
from food_spoilage.utils.device import get_environment_metadata, resolve_device


def evaluate_ensemble_on_loader(
    models: Mapping[str, nn.Module],
    loader: DataLoader,
    cfg: AppConfig,
    output_dir: str | Path | None = None,
    run_benchmarks: bool = True,
) -> dict[str, Any]:
    """Run Task 7 comparative evaluation on a labeled DataLoader (e.g. held-out test split)."""
    device = resolve_device(cfg.project.device)
    ordered_models = {name: models[name].to(device).eval() for name in cfg.models.backbones}
    ensemble = UncertaintyAwareEnsemble(ordered_models, eps=cfg.ensemble.eps).to(device).eval()

    y_true_list: list[int] = []
    model_probs: dict[str, list[np.ndarray]] = {name: [] for name in ordered_models}
    fused_probs_list: list[np.ndarray] = []
    equal_probs_list: list[np.ndarray] = []
    entropies_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            pred = ensemble(images)

            y_true_list.extend(targets.cpu().tolist())
            for name in ordered_models:
                model_probs[name].append(pred.probs_by_model[name].cpu().numpy())
            fused_probs_list.append(pred.fused_probs.cpu().numpy())
            equal_probs_list.append(pred.equal_probs.cpu().numpy())
            entropies_list.append(pred.entropies.cpu().numpy())
            weights_list.append(pred.weights.cpu().numpy())

    y_true = np.asarray(y_true_list, dtype=np.int64)
    entropies_arr = np.concatenate(entropies_list, axis=0)
    weights_arr = np.concatenate(weights_list, axis=0)

    candidates: dict[str, np.ndarray] = {
        name: np.concatenate(chunks, axis=0) for name, chunks in model_probs.items()
    }
    candidates["equal_weight_ensemble"] = np.concatenate(equal_probs_list, axis=0)
    candidates["dynamic_entropy_ensemble"] = np.concatenate(fused_probs_list, axis=0)

    results_by_system: dict[str, Any] = {}
    out_path = Path(output_dir) if output_dir is not None else Path(cfg.project.output_dir) / "evaluation"
    out_path.mkdir(parents=True, exist_ok=True)

    for sys_name, probs in candidates.items():
        y_pred = np.argmax(probs, axis=1)
        cls_metrics = compute_classification_metrics(
            y_true=y_true,
            y_pred=y_pred,
            y_prob=probs,
            num_classes=cfg.data.num_classes,
            class_names=cfg.data.class_names,
        )
        cal_metrics = compute_calibration_metrics(
            y_true=y_true,
            y_prob=probs,
            n_bins=cfg.evaluation.ece_bins,
        )
        results_by_system[sys_name] = {
            **cls_metrics,
            "calibration": cal_metrics,
        }
        plot_confusion_matrix(
            cls_metrics["confusion_matrix"],
            save_path=out_path / f"{sys_name}_confusion_matrix.png",
            title=f"{sys_name} Confusion Matrix",
            class_names=cfg.data.class_names,
        )
        plot_roc_curves(
            y_true=y_true,
            y_prob=probs,
            save_path=out_path / f"{sys_name}_roc.png",
            title=f"{sys_name} ROC Curves",
            class_names=cfg.data.class_names,
        )

    # Disagreement & confidence-dominance diagnostics (Task 6 Risk #2)
    indiv_preds = np.stack(
        [np.argmax(candidates[name], axis=1) for name in cfg.models.backbones],
        axis=1,
    )
    unanimous = np.all(indiv_preds == indiv_preds[:, [0]], axis=1)
    disagreement_mask = ~unanimous
    lowest_entropy_model = np.argmin(entropies_arr, axis=1)
    dominant_model_preds = indiv_preds[np.arange(len(y_true)), lowest_entropy_model]
    dominant_wrong_on_disagree = (
        float(np.mean(dominant_model_preds[disagreement_mask] != y_true[disagreement_mask]))
        if np.any(disagreement_mask)
        else 0.0
    )

    diagnostics = {
        "num_samples": int(len(y_true)),
        "disagreement_rate": float(np.mean(disagreement_mask)),
        "dominant_lowest_entropy_wrong_rate_on_disagreement": dominant_wrong_on_disagree,
        "mean_entropy_per_model": {
            name: float(entropies_arr[:, idx].mean())
            for idx, name in enumerate(cfg.models.backbones)
        },
        "mean_dynamic_weight_per_model": {
            name: float(weights_arr[:, idx].mean())
            for idx, name in enumerate(cfg.models.backbones)
        },
    }

    report: dict[str, Any] = {
        "environment": get_environment_metadata(device),
        "systems": results_by_system,
        "uncertainty_diagnostics": diagnostics,
    }

    if run_benchmarks:
        report["benchmarks_batch1"] = benchmark_inference_suite(
            models=ordered_models,
            ensemble=ensemble,
            device=device,
            batch_size=1,
            warmup_runs=cfg.evaluation.latency_warmup_runs,
            timed_runs=cfg.evaluation.latency_timed_runs,
            include_gradcam=True,
        )

    report_path = out_path / "evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return report

