"""Full comparative evaluation, calibration, disagreement, Grad-CAM++, robustness, and benchmarking."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from food_spoilage.config import AppConfig
from food_spoilage.ensemble.calibration import (
    apply_temperature_scaling,
    build_disagreement_report,
    compare_fusion_and_calibration,
    compute_confidence_clipped_weights,
)
from food_spoilage.ensemble.fusion import UncertaintyAwareEnsemble
from food_spoilage.ensemble.mc_dropout import (
    evaluate_mc_dropout_on_loader,
    mcnemar_exact_test,
)
from food_spoilage.evaluation.benchmark import benchmark_inference_suite
from food_spoilage.evaluation.metrics import (
    compute_calibration_metrics,
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_roc_curves,
)
from food_spoilage.evaluation.robustness import (
    evaluate_ood_uncertainty,
    evaluate_per_category_metrics,
    evaluate_perturbation_robustness,
)
from food_spoilage.explainability.faithfulness import (
    compute_deletion_insertion_auc,
    compute_ensemble_deletion_insertion,
)
from food_spoilage.explainability.gradcam_pp import generate_ensemble_gradcam_pp
from food_spoilage.inference.predictor import save_explanation_panel
from food_spoilage.math_utils.information_theory import (
    compute_inverse_entropy_weights,
    compute_shannon_entropy,
    compute_softmax_probabilities,
    equal_weight_fusion,
    fuse_probabilities,
)
from food_spoilage.preprocessing.transforms import denormalize_tensor
from food_spoilage.utils.device import get_environment_metadata, resolve_device
from food_spoilage.utils.plotting import configure_matplotlib
from food_spoilage.utils.reproducibility import get_reproducibility_snapshot

configure_matplotlib()
import matplotlib.pyplot as plt  # noqa: E402


def _collect_logits(
    models: Mapping[str, nn.Module],
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    logits_buf: dict[str, list[torch.Tensor]] = {n: [] for n in models}
    targets_buf: list[torch.Tensor] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            for name, model in models.items():
                logits_buf[name].append(model(images).detach().cpu())
            targets_buf.append(targets.cpu())

    return (
        {name: torch.cat(chunks, dim=0) for name, chunks in logits_buf.items()},
        torch.cat(targets_buf, dim=0),
    )


def _plot_reliability_diagrams(
    systems_probs: Mapping[str, np.ndarray],
    y_true: np.ndarray,
    save_path: Path,
    n_bins: int = 10,
) -> Path:
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    for sys_name, probs in systems_probs.items():
        confs = probs.max(axis=1)
        preds = probs.argmax(axis=1)
        accs = (preds == y_true).astype(np.float64)
        xs: list[float] = []
        ys: list[float] = []
        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            mask = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
            if np.any(mask):
                xs.append(float(confs[mask].mean()))
                ys.append(float(accs[mask].mean()))
        if xs:
            ax.plot(xs, ys, marker="o", label=sys_name)

    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram (Confidence Calibration)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize="small")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def _save_evaluation_csvs(
    systems: Mapping[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    summary_path = out_dir / "evaluation_summary.csv"
    per_class_path = out_dir / "per_class_metrics.csv"

    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "system",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
                "roc_auc_macro_ovr",
                "ece",
                "brier_score",
                "nll",
            ],
        )
        writer.writeheader()
        for name, m in systems.items():
            writer.writerow(
                {
                    "system": name,
                    "accuracy": m["accuracy"],
                    "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"],
                    "macro_f1": m["macro_f1"],
                    "weighted_f1": m["weighted_f1"],
                    "roc_auc_macro_ovr": m["roc_auc_macro_ovr"],
                    "ece": m["calibration"]["ece"],
                    "brier_score": m["calibration"]["brier_score"],
                    "nll": m["calibration"]["nll"],
                }
            )

    with per_class_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["system", "class_name", "precision", "recall", "f1_score", "support"],
        )
        writer.writeheader()
        for name, m in systems.items():
            for cls_name, cm in m["per_class"].items():
                writer.writerow(
                    {
                        "system": name,
                        "class_name": cls_name,
                        "precision": cm["precision"],
                        "recall": cm["recall"],
                        "f1_score": cm["f1_score"],
                        "support": cm["support"],
                    }
                )

    return summary_path, per_class_path


def evaluate_ensemble_on_loader(
    models: Mapping[str, nn.Module],
    loader: DataLoader,
    cfg: AppConfig,
    output_dir: str | Path | None = None,
    run_benchmarks: bool = True,
    val_loader: DataLoader | None = None,
    test_df: pd.DataFrame | None = None,
    run_robustness: bool = False,
    run_gradcam_examples: bool = False,
    run_mc_dropout: bool = True,
    mc_samples: int = 10,
) -> dict[str, Any]:
    """Run complete Priority 1 & 2 evaluation on the held-out test DataLoader."""
    device = resolve_device(cfg.project.device)
    model_names = list(cfg.models.backbones)
    ordered_models = {name: models[name].to(device).eval() for name in model_names}
    ensemble = UncertaintyAwareEnsemble(ordered_models, eps=cfg.ensemble.eps).to(device).eval()

    out_path = Path(output_dir) if output_dir is not None else Path(cfg.project.output_dir) / "evaluation"
    out_path.mkdir(parents=True, exist_ok=True)

    test_logits, test_targets = _collect_logits(ordered_models, loader, device)
    y_true = test_targets.numpy()

    # Optional validation temperature-scaling calibration
    calibration_analysis: dict[str, Any] | None = None
    fitted_temperatures: dict[str, float] | None = None
    if val_loader is not None and cfg.ensemble.use_calibration:
        val_logits, val_targets = _collect_logits(ordered_models, val_loader, device)
        calibration_analysis = compare_fusion_and_calibration(
            val_logits_by_model=val_logits,
            val_targets=val_targets,
            test_logits_by_model=test_logits,
            test_targets=test_targets,
            eps=cfg.ensemble.eps,
            entropy_clip_min=cfg.ensemble.entropy_clip_min,
            n_bins=cfg.evaluation.ece_bins,
        )
        fitted_temperatures = calibration_analysis["temperatures"]
        with (out_path / "calibration_temperatures.json").open("w", encoding="utf-8") as handle:
            json.dump({"temperatures": fitted_temperatures}, handle, indent=2)

    raw_probs_dict = {n: compute_softmax_probabilities(test_logits[n]) for n in model_names}
    raw_stack = torch.stack([raw_probs_dict[n] for n in model_names], dim=1)
    raw_ent = torch.stack([compute_shannon_entropy(raw_probs_dict[n]) for n in model_names], dim=1)
    raw_w = compute_inverse_entropy_weights(raw_ent, eps=cfg.ensemble.eps)
    raw_fused = fuse_probabilities(raw_stack, raw_w)
    equal_probs = equal_weight_fusion(raw_stack)

    candidates: dict[str, np.ndarray] = {n: raw_probs_dict[n].numpy() for n in model_names}
    candidates["equal_weight_ensemble"] = equal_probs.numpy()
    candidates["dynamic_entropy_ensemble"] = raw_fused.numpy()

    # Include calibrated + confidence-clipped strategies when calibration is fitted
    cal_fused_np: np.ndarray | None = None
    if fitted_temperatures is not None:
        cal_logits = apply_temperature_scaling(test_logits, fitted_temperatures)
        cal_probs_dict = {n: compute_softmax_probabilities(cal_logits[n]) for n in model_names}
        cal_stack = torch.stack([cal_probs_dict[n] for n in model_names], dim=1)
        cal_ent = torch.stack([compute_shannon_entropy(cal_probs_dict[n]) for n in model_names], dim=1)
        cal_w = compute_inverse_entropy_weights(cal_ent, eps=cfg.ensemble.eps)
        cal_clipped_w = compute_confidence_clipped_weights(
            cal_ent, eps=cfg.ensemble.eps, entropy_clip_min=cfg.ensemble.entropy_clip_min
        )
        cal_fused = fuse_probabilities(cal_stack, cal_w)
        cal_clipped = fuse_probabilities(cal_stack, cal_clipped_w)
        cal_fused_np = cal_fused.numpy()
        candidates["calibrated_dynamic_ensemble"] = cal_fused_np
        candidates["calibrated_clipped_ensemble"] = cal_clipped.numpy()

    results_by_system: dict[str, Any] = {}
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
            title=f"{sys_name} OvR ROC Curves",
            class_names=cfg.data.class_names,
        )

    _plot_reliability_diagrams(
        {
            k: v
            for k, v in candidates.items()
            if k in (*model_names, "dynamic_entropy_ensemble", "calibrated_dynamic_ensemble")
        },
        y_true=y_true,
        save_path=out_path / "reliability_diagrams.png",
    )
    _save_evaluation_csvs(results_by_system, out_path)

    # Disagreement report
    entropies_arr = raw_ent.numpy()
    weights_arr = raw_w.numpy()
    img_paths = test_df["image_path"].tolist() if (test_df is not None and "image_path" in test_df.columns) else None
    disagreement = build_disagreement_report(
        model_names=model_names,
        probs_by_model={n: candidates[n] for n in model_names},
        fused_probs=candidates["dynamic_entropy_ensemble"],
        equal_probs=candidates["equal_weight_ensemble"],
        entropies=entropies_arr,
        weights=weights_arr,
        y_true=y_true,
        image_paths=img_paths,
    )
    with (out_path / "disagreement_report.json").open("w", encoding="utf-8") as handle:
        json.dump(disagreement, handle, indent=2)

    y_pred_dyn = np.argmax(candidates["dynamic_entropy_ensemble"], axis=1)
    y_pred_eq = np.argmax(candidates["equal_weight_ensemble"], axis=1)
    agree_rate = float(np.mean(y_pred_dyn == y_pred_eq))
    dyn_only_right = int(np.sum((y_pred_dyn == y_true) & (y_pred_eq != y_true)))
    eq_only_right = int(np.sum((y_pred_eq == y_true) & (y_pred_dyn != y_true)))

    diagnostics = {
        "num_samples": int(len(y_true)),
        "class_distribution": {
            cfg.data.class_names[int(c)]: int(np.sum(y_true == c))
            for c in sorted(cfg.data.class_names.keys())
        },
        "disagreement_rate": disagreement["disagreement_rate"],
        "dominant_lowest_entropy_wrong_rate_on_disagreement": disagreement[
            "dominant_lowest_entropy_wrong_rate_on_disagreement"
        ],
        "equal_vs_dynamic_comparison": {
            "agreement_rate": agree_rate,
            "dynamic_only_correct": dyn_only_right,
            "equal_only_correct": eq_only_right,
            "dynamic_accuracy": results_by_system["dynamic_entropy_ensemble"]["accuracy"],
            "equal_accuracy": results_by_system["equal_weight_ensemble"]["accuracy"],
            "dynamic_macro_f1": results_by_system["dynamic_entropy_ensemble"]["macro_f1"],
            "equal_macro_f1": results_by_system["equal_weight_ensemble"]["macro_f1"],
            "dynamic_weighted_f1": results_by_system["dynamic_entropy_ensemble"]["weighted_f1"],
            "equal_weighted_f1": results_by_system["equal_weight_ensemble"]["weighted_f1"],
            "mcnemar_equal_vs_dynamic": mcnemar_exact_test(y_true, y_pred_eq, y_pred_dyn),
            **(
                {
                    "mcnemar_equal_vs_calibrated_dynamic": mcnemar_exact_test(
                        y_true,
                        y_pred_eq,
                        np.argmax(cal_fused_np, axis=1),
                    )
                }
                if cal_fused_np is not None
                else {}
            ),
        },
        "mean_entropy_per_model": {
            name: float(entropies_arr[:, idx].mean()) for idx, name in enumerate(model_names)
        },
        "mean_dynamic_weight_per_model": {
            name: float(weights_arr[:, idx].mean()) for idx, name in enumerate(model_names)
        },
    }

    report: dict[str, Any] = {
        "scope": "software_only_rgb_vision",
        "reproducibility": get_reproducibility_snapshot(
            seed=cfg.project.seed,
            splits_path=cfg.data.splits_path,
        ),
        "environment": get_environment_metadata(device),
        "systems": results_by_system,
        "uncertainty_diagnostics": diagnostics,
    }

    meta_file = Path(cfg.data.dataset_metadata_path)
    if meta_file.is_file():
        with meta_file.open("r", encoding="utf-8") as handle:
            report["dataset_provenance"] = json.load(handle)

    if calibration_analysis is not None:
        report["calibration_analysis"] = calibration_analysis

    if test_df is not None:
        eval_probs = cal_fused_np if cal_fused_np is not None else candidates["dynamic_entropy_ensemble"]
        eval_preds = np.argmax(eval_probs, axis=1)
        if "food_category" in test_df.columns:
            report["per_category"] = evaluate_per_category_metrics(
                test_df, y_true=y_true, y_pred=eval_preds, category_col="food_category"
            )
        if "phash_cluster_id" in test_df.columns:
            report["per_visual_cluster"] = evaluate_per_category_metrics(
                test_df, y_true=y_true, y_pred=eval_preds, category_col="phash_cluster_id"
            )

    id_mc_mi: np.ndarray | None = None
    if run_mc_dropout and mc_samples >= 2:
        mc_eval = evaluate_mc_dropout_on_loader(
            models=ordered_models,
            loader=loader,
            device=device,
            mc_samples=mc_samples,
            eps=cfg.ensemble.eps,
            temperatures=fitted_temperatures,
        )
        raw_mc = mc_eval.pop("raw_arrays", {})
        id_mc_mi = raw_mc.get("mutual_information")
        report["mc_dropout_analysis"] = mc_eval

    if run_robustness and test_df is not None:
        report["robustness"] = evaluate_perturbation_robustness(
            models=ordered_models,
            test_df=test_df,
            cfg=cfg,
            temperatures=fitted_temperatures,
        )
        report["ood_uncertainty"] = evaluate_ood_uncertainty(
            models=ordered_models,
            cfg=cfg,
            temperatures=fitted_temperatures,
            id_logits_dict=test_logits,
            id_mc_mi=id_mc_mi,
            mc_samples=mc_samples if run_mc_dropout else 0,
        )

    if run_gradcam_examples:
        report["gradcam_verification"] = _generate_gradcam_verification_examples(
            models=ordered_models,
            loader=loader,
            cfg=cfg,
            fused_probs=cal_fused_np if cal_fused_np is not None else candidates["dynamic_entropy_ensemble"],
            weights_arr=weights_arr,
            y_true=y_true,
            out_dir=out_path / "gradcam_examples",
            device=device,
            temperatures=fitted_temperatures,
        )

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
        if device.type == "cuda":
            cpu_models = {n: ordered_models[n].to("cpu").eval() for n in model_names}
            cpu_ens = UncertaintyAwareEnsemble(cpu_models, eps=cfg.ensemble.eps).to("cpu").eval()
            report["benchmarks_batch1_cpu"] = benchmark_inference_suite(
                models=cpu_models,
                ensemble=cpu_ens,
                device=torch.device("cpu"),
                batch_size=1,
                warmup_runs=3,
                timed_runs=min(15, cfg.evaluation.latency_timed_runs),
                include_gradcam=True,
            )
            for n in model_names:
                ordered_models[n].to(device)

    report_path = out_path / "evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    return report


def _generate_gradcam_verification_examples(
    models: Mapping[str, nn.Module],
    loader: DataLoader,
    cfg: AppConfig,
    fused_probs: np.ndarray,
    weights_arr: np.ndarray,
    y_true: np.ndarray,
    out_dir: Path,
    device: torch.device,
    max_per_bucket: int = 3,
    temperatures: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Save Grad-CAM++ panels for correct and failure predictions plus Deletion/Insertion AUC."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y_pred = np.argmax(fused_probs, axis=1)
    correct_idxs = np.where(y_pred == y_true)[0][:max_per_bucket].tolist()
    error_idxs = np.where(y_pred != y_true)[0][:max_per_bucket].tolist()
    target_indices = set(correct_idxs + error_idxs)

    # Pull requested samples from loader sequentially
    ds = loader.dataset
    faithfulness_records: list[dict[str, Any]] = []
    saved_panels: dict[str, list[str]] = {"correct": [], "failures": []}

    from food_spoilage.inference.predictor import FoodSpoilagePredictor

    predictor = FoodSpoilagePredictor(models=models, cfg=cfg, temperatures=temperatures)

    for idx in sorted(target_indices):
        img_tensor, true_lbl = ds[idx]
        x = img_tensor.unsqueeze(0).to(device)
        rgb = denormalize_tensor(img_tensor, cfg.data)
        pred_stage = int(y_pred[idx])
        w_t = torch.tensor(weights_arr[idx : idx + 1], dtype=torch.float32, device=device)
        s_t = torch.tensor([pred_stage], dtype=torch.long, device=device)

        cam_res = generate_ensemble_gradcam_pp(
            models=models,
            input_tensor=x,
            ensemble_weights=w_t,
            ensemble_predicted_stages=s_t,
            rgb_images=[rgb],
            target_mode=cfg.explainability.target_mode,
            eps=cfg.explainability.eps,
            alpha=cfg.explainability.overlay_alpha,
            colormap=cfg.explainability.colormap,
        )

        # Deletion/Insertion AUC per backbone & ensemble (faithfulness, distinct from segmentation IoU)
        per_model_faith: dict[str, Any] = {}
        for name, m in models.items():
            per_model_faith[name] = compute_deletion_insertion_auc(
                model=m,
                image_tensor=x,
                heatmap=cam_res.heatmaps_by_model[name][0],
                target_class=pred_stage,
                steps=10,
            )
        ens_faith = compute_ensemble_deletion_insertion(
            models=models,
            image_tensor=x,
            heatmap=cam_res.ensemble_heatmap[0],
            target_class=pred_stage,
            eps=cfg.ensemble.eps,
            temperatures=temperatures,
            steps=8,
        )

        sample_pred = predictor.predict(rgb, t_amb_celsius=None, explain=True)
        bucket = "correct" if idx in correct_idxs else "failures"
        panel_path = out_dir / f"{bucket}_idx{idx}_true{true_lbl}_pred{pred_stage}.png"
        save_explanation_panel(rgb, sample_pred, panel_path)
        saved_panels[bucket].append(panel_path.name)

        faithfulness_records.append(
            {
                "sample_index": int(idx),
                "bucket": bucket,
                "true_stage": int(true_lbl),
                "predicted_stage": pred_stage,
                "faithfulness_by_model": per_model_faith,
                "ensemble_faithfulness": ens_faith,
            }
        )

    mean_ens_del = (
        float(np.mean([r["ensemble_faithfulness"]["deletion_auc"] for r in faithfulness_records]))
        if faithfulness_records
        else None
    )
    mean_ens_ins = (
        float(np.mean([r["ensemble_faithfulness"]["insertion_auc"] for r in faithfulness_records]))
        if faithfulness_records
        else None
    )

    return {
        "note": (
            "Deletion/Insertion AUCs evaluate model faithfulness under progressive pixel masking; "
            "Grad-CAM++ heatmaps are visual explanations, not confirmed biological spoilage boundaries."
        ),
        "summary": {
            "num_evaluated_examples": len(faithfulness_records),
            "mean_ensemble_deletion_auc": mean_ens_del,
            "mean_ensemble_insertion_auc": mean_ens_ins,
        },
        "saved_panels": saved_panels,
        "faithfulness_samples": faithfulness_records,
    }
