"""Compare unweighted baseline CrossEntropyLoss vs balanced class-weighted loss on identical splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from food_spoilage.config import load_config
import pandas as pd

from food_spoilage.datasets.dataset import create_dataloaders
from food_spoilage.datasets.splitting import verify_no_leakage
from food_spoilage.evaluation.evaluator import evaluate_ensemble_on_loader
from food_spoilage.models.registry import build_backbone, load_checkpoint
from food_spoilage.training.trainer import BackboneTrainer
from food_spoilage.utils.device import resolve_device
from food_spoilage.utils.logging import get_logger


def _render_comparison_md(payload: dict, out_path: Path) -> None:
    lines = [
        "# Phase 3 Loss Comparison: Unweighted vs Balanced Class-Weighted Cross-Entropy",
        "",
        f"- **Dataset Splits:** `{payload['splits_path']}` (`N_test={payload['test_samples']}`)",
        "",
        "| System | Loss Mode | Accuracy | Macro P | Macro R | Macro F1 | Stage 1 F1 | Stage 2 F1 | ECE | Brier | NLL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["comparison_rows"]:
        lines.append(
            f"| `{row['system']}` | `{row['loss_mode']}` | {row['accuracy']:.4f} | "
            f"{row['macro_precision']:.4f} | {row['macro_recall']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['stage_1_f1']:.4f} | {row['stage_2_f1']:.4f} | "
            f"{row['ece']:.4f} | {row['brier_score']:.4f} | {row['nll']:.4f} |"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train/evaluate inverse-frequency class-weighted models and compare vs unweighted baseline."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--skip-train", action="store_true", help="Reuse existing checkpoints under weighted output dir.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("food_spoilage.compare_class_weights")
    base_out = Path(cfg.project.output_dir)
    weighted_root = base_out / "weighted_loss"

    baseline_report_path = base_out / "evaluation" / "evaluation_report.json"
    if not baseline_report_path.is_file():
        raise FileNotFoundError(
            f"Baseline report not found at {baseline_report_path}. Run Phase 2 evaluation first."
        )

    splits_path = args.splits or Path(cfg.data.splits_path)
    splits_df = pd.read_csv(splits_path)
    verify_no_leakage(splits_df)

    # Clone config with inverse_frequency weighting pointed at outputs/weighted_loss
    w_cfg = load_config(args.config)
    w_cfg.training.class_weighting = "inverse_frequency"
    w_cfg.project.output_dir = str(weighted_root)

    loaders = create_dataloaders(splits_df, w_cfg)
    device = resolve_device(w_cfg.project.device)

    models = {}
    for name in w_cfg.models.backbones:
        ckpt_path = weighted_root / name / "checkpoints" / f"best_{name}.pt"
        if not args.skip_train:
            logger.info("Training class-weighted backbone: %s", name)
            model = build_backbone(
                backbone_name=name,
                pretrained=w_cfg.models.pretrained,
                dropout=w_cfg.models.dropout,
                num_classes=w_cfg.models.num_classes,
            )
            trainer = BackboneTrainer(model=model, cfg=w_cfg, run_dir=weighted_root / name)
            trainer.fit(loaders["train"], loaders["val"])
        loaded_m, _ = load_checkpoint(ckpt_path, device=device, expected_backbone=name)
        models[name] = loaded_m

    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    weighted_eval = evaluate_ensemble_on_loader(
        models=models,
        loader=loaders["test"],
        cfg=w_cfg,
        output_dir=weighted_root / "evaluation",
        run_benchmarks=False,
        val_loader=loaders["val"],
        test_df=test_df,
        run_robustness=False,
        run_gradcam_examples=False,
    )

    with baseline_report_path.open("r", encoding="utf-8") as handle:
        baseline_eval = json.load(handle)

    stage1_name = w_cfg.data.class_names[1]
    stage2_name = w_cfg.data.class_names[2]
    comparison_rows = []
    for loss_mode, report in (("unweighted_ce", baseline_eval), ("inverse_frequency_ce", weighted_eval)):
        for sys_name, m in report["systems"].items():
            comparison_rows.append(
                {
                    "system": sys_name,
                    "loss_mode": loss_mode,
                    "accuracy": m["accuracy"],
                    "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"],
                    "macro_f1": m["macro_f1"],
                    "stage_1_f1": m["per_class"][stage1_name]["f1_score"],
                    "stage_2_f1": m["per_class"][stage2_name]["f1_score"],
                    "stage_1_recall": m["per_class"][stage1_name]["recall"],
                    "stage_2_recall": m["per_class"][stage2_name]["recall"],
                    "ece": m["calibration"]["ece"],
                    "brier_score": m["calibration"]["brier_score"],
                    "nll": m["calibration"]["nll"],
                }
            )

    summary_payload = {
        "splits_path": str(splits_path.as_posix()),
        "test_samples": int(len(test_df)),
        "comparison_rows": comparison_rows,
    }
    comp_json = base_out / "evaluation" / "class_weight_comparison.json"
    comp_md = base_out / "evaluation" / "class_weight_comparison.md"
    with comp_json.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)
    _render_comparison_md(summary_payload, comp_md)
    logger.info("Saved class-weight comparison report to %s and %s", comp_json, comp_md)


if __name__ == "__main__":
    main()
