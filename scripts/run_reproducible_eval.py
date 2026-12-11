"""Single-command reproducibility runner regenerating evaluation metrics and markdown tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from food_spoilage.config import load_config
import pandas as pd

from food_spoilage.datasets.dataset import create_dataloaders
from food_spoilage.datasets.splitting import verify_no_leakage
from food_spoilage.evaluation.evaluator import evaluate_ensemble_on_loader
from food_spoilage.models.registry import load_checkpoint
from food_spoilage.utils.device import resolve_device
from food_spoilage.utils.logging import get_logger


def _render_markdown_summary(report: dict, out_md: Path) -> None:
    lines = [
        "# Reproducible Evaluation Report Summary",
        "",
        f"- **Git Commit:** `{report.get('reproducibility', {}).get('git_commit')}`",
        f"- **Seed:** `{report.get('reproducibility', {}).get('seed')}`",
        f"- **Splits SHA-256:** `{report.get('reproducibility', {}).get('splits_sha256')}`",
        f"- **Device:** `{report.get('environment', {}).get('selected_device')}`",
        f"- **Test Samples:** `{report['uncertainty_diagnostics']['num_samples']}`",
        "",
        "## Classification & Calibration Comparison (Held-Out Test Split)",
        "",
        "| System | Accuracy | Macro P | Macro Recall | Macro F1 | Weighted F1 | OvR ROC-AUC | ECE | Brier | NLL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["systems"].items():
        auc_str = f"{m['roc_auc_macro_ovr']:.4f}" if m["roc_auc_macro_ovr"] is not None else "N/A"
        lines.append(
            f"| `{name}` | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | "
            f"{m['macro_recall']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} | {auc_str} | "
            f"{m['calibration']['ece']:.4f} | {m['calibration']['brier_score']:.4f} | "
            f"{m['calibration']['nll']:.4f} |"
        )

    if "calibration_analysis" in report:
        lines.extend(["", "## Fitted Validation Temperatures", ""])
        for name, t in report["calibration_analysis"]["temperatures"].items():
            lines.append(f"- `{name}`: `T = {t:.4f}`")

    mcn = report.get("uncertainty_diagnostics", {}).get("equal_vs_dynamic_comparison", {}).get("mcnemar_equal_vs_dynamic")
    if mcn:
        lines.extend([
            "",
            "## McNemar Paired Test (Equal-Weight vs Dynamic Entropy)",
            "",
            f"- Agreement / Discordant Pairs: `{mcn['both_correct']}` both correct, `{mcn['only_a_correct']}` equal-only, `{mcn['only_b_correct']}` dynamic-only (`p = {mcn['exact_p_value']:.4f}`)",
        ])

    if "mc_dropout_analysis" in report:
        mc = report["mc_dropout_analysis"]
        lines.extend([
            "",
            f"## Monte Carlo Dropout Diagnostics (T = {mc['mc_samples']})",
            "",
            f"- Accuracy: `{mc['accuracy']:.4f}` | Mean Predictive Entropy: `{mc['mean_predictive_entropy_bits']:.4f} bits` | Epistemic Mutual Information: `{mc['mean_mutual_information_bits']:.4f} bits`",
        ])

    ood_sep = report.get("ood_uncertainty", {}).get("ood_separation")
    if ood_sep:
        lines.extend([
            "",
            "## In-Distribution vs OOD Separation",
            "",
            f"- AUROC (Fused Entropy): `{ood_sep['auroc_fused_entropy']:.4f}` | AUROC (Free Energy): `{ood_sep['auroc_free_energy']:.4f}`"
            + (f" | AUROC (MC MI): `{ood_sep['auroc_mc_mutual_information']:.4f}`" if "auroc_mc_mutual_information" in ood_sep else ""),
        ])

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce evaluation report and markdown tables.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("food_spoilage.reproduce_eval")
    device = resolve_device(cfg.project.device)
    base_out = Path(cfg.project.output_dir)

    splits_path = args.splits or Path(cfg.data.splits_path)
    splits_df = pd.read_csv(splits_path)
    verify_no_leakage(splits_df)
    loaders = create_dataloaders(splits_df, cfg)

    models = {}
    for name in cfg.models.backbones:
        ckpt = base_out / name / "checkpoints" / f"best_{name}.pt"
        model, _ = load_checkpoint(ckpt, device=device, expected_backbone=name)
        models[name] = model

    eval_dir = args.output_dir or (base_out / "evaluation")
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    report = evaluate_ensemble_on_loader(
        models=models,
        loader=loaders["test"],
        cfg=cfg,
        output_dir=eval_dir,
        run_benchmarks=True,
        val_loader=loaders["val"],
        test_df=test_df,
        run_robustness=True,
        run_gradcam_examples=True,
    )

    md_path = eval_dir / "evaluation_tables.md"
    _render_markdown_summary(report, md_path)
    logger.info("Generated reproducible artifacts in %s (tables: %s)", eval_dir, md_path)


if __name__ == "__main__":
    main()
