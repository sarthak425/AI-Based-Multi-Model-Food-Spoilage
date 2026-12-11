"""Controlled hyperparameter & imbalance experiment runner on identical splits (Section 1).

Trains controlled hyperparameter variations (e.g. dampened sqrt-inverse weights, label
smoothing, higher dropout, weighted sampling, adjusted learning rate) under fixed seeds
and compares held-out test metrics against baseline unweighted & full inverse-frequency runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from food_spoilage.config import load_config
import pandas as pd

from food_spoilage.datasets.dataset import create_dataloaders
from food_spoilage.datasets.splitting import verify_no_leakage
from food_spoilage.evaluation.evaluator import evaluate_ensemble_on_loader
from food_spoilage.models.registry import build_backbone, load_checkpoint
from food_spoilage.training.trainer import BackboneTrainer
from food_spoilage.utils.device import resolve_device
from food_spoilage.utils.logging import get_logger


EXPERIMENT_PRESETS: dict[str, dict[str, Any]] = {
    "sqrt_smooth_reg": {
        "description": "Dampened sqrt_inverse class weights + label_smoothing=0.05 + dropout=0.45 + lr=5e-5",
        "class_weighting": "sqrt_inverse",
        "label_smoothing": 0.05,
        "use_weighted_sampler": False,
        "dropout": 0.45,
        "lr": 5e-5,
    },
    "weighted_sampler_smooth": {
        "description": "Balanced WeightedRandomSampler + label_smoothing=0.05 + dropout=0.40 + lr=8e-5",
        "class_weighting": "none",
        "label_smoothing": 0.05,
        "use_weighted_sampler": True,
        "dropout": 0.40,
        "lr": 8e-5,
    },
}


def _extract_summary_rows(exp_name: str, desc: str, report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sys_name, m in report.get("systems", {}).items():
        if sys_name not in ("mobilenet_v2", "efficientnet_b0", "densenet121", "equal_weight_ensemble", "dynamic_entropy_ensemble", "calibrated_dynamic_ensemble"):
            continue
        per_cls = m.get("per_class", {})
        s1_f1 = per_cls.get("Consume Soon (50-79%)", {}).get("f1_score", 0.0)
        s2_f1 = per_cls.get("Early Spoilage (20-49%)", {}).get("f1_score", 0.0)
        rows.append(
            {
                "experiment": exp_name,
                "description": desc,
                "system": sys_name,
                "accuracy": float(m["accuracy"]),
                "macro_f1": float(m["macro_f1"]),
                "weighted_f1": float(m.get("weighted_f1", 0.0)),
                "stage_1_f1": float(s1_f1),
                "stage_2_f1": float(s2_f1),
                "ece": float(m["calibration"]["ece"]),
                "nll": float(m["calibration"]["nll"]),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled hyperparameter experiments on FruQ-DB.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--preset", type=str, default="sqrt_smooth_reg", choices=[*EXPERIMENT_PRESETS.keys(), "all"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    logger = get_logger("food_spoilage.hparam_experiments")
    base_cfg = load_config(args.config)
    base_out = Path(base_cfg.project.output_dir)
    splits_path = args.splits or Path(base_cfg.data.splits_path)
    splits_df = pd.read_csv(splits_path)
    verify_no_leakage(splits_df)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)

    target_presets = list(EXPERIMENT_PRESETS.keys()) if args.preset == "all" else [args.preset]
    all_rows: list[dict[str, Any]] = []

    # Include saved baseline references cleanly when available
    baseline_json = base_out / "evaluation" / "evaluation_report.json"
    if baseline_json.is_file():
        all_rows.extend(
            _extract_summary_rows(
                "baseline_unweighted",
                "Default config: class_weighting=none, label_smoothing=0.0, dropout=0.35, lr=1e-4",
                json.loads(baseline_json.read_text(encoding="utf-8")),
            )
        )
    weighted_json = base_out / "weighted_loss" / "evaluation" / "evaluation_report.json"
    if weighted_json.is_file():
        all_rows.extend(
            _extract_summary_rows(
                "inverse_frequency_ce",
                "Balanced inverse_frequency weights, dropout=0.35, lr=1e-4",
                json.loads(weighted_json.read_text(encoding="utf-8")),
            )
        )

    for exp_name in target_presets:
        spec = EXPERIMENT_PRESETS[exp_name]
        exp_root = base_out / "experiments" / exp_name
        cfg = load_config(args.config)
        cfg.project.output_dir = str(exp_root)
        cfg.training.epochs = int(args.epochs)
        cfg.training.t_max = int(args.epochs)
        cfg.training.early_stopping_patience = int(args.patience)
        cfg.training.class_weighting = str(spec["class_weighting"])
        cfg.training.label_smoothing = float(spec["label_smoothing"])
        cfg.training.use_weighted_sampler = bool(spec["use_weighted_sampler"])
        cfg.training.lr = float(spec["lr"])
        cfg.models.dropout = float(spec["dropout"])

        loaders = create_dataloaders(splits_df, cfg)
        device = resolve_device(cfg.project.device)
        models = {}
        for name in cfg.models.backbones:
            ckpt = exp_root / name / "checkpoints" / f"best_{name}.pt"
            if not args.skip_train:
                logger.info("[%s] Training %s (%s)", exp_name, name, spec["description"])
                m = build_backbone(
                    backbone_name=name,
                    pretrained=cfg.models.pretrained,
                    dropout=cfg.models.dropout,
                    num_classes=cfg.models.num_classes,
                )
                trainer = BackboneTrainer(model=m, cfg=cfg, run_dir=exp_root / name)
                trainer.fit(loaders["train"], loaders["val"])
            loaded_m, _ = load_checkpoint(ckpt, device=device, expected_backbone=name)
            models[name] = loaded_m

        rep = evaluate_ensemble_on_loader(
            models=models,
            loader=loaders["test"],
            cfg=cfg,
            output_dir=exp_root / "evaluation",
            run_benchmarks=False,
            val_loader=loaders["val"],
            test_df=test_df,
            run_robustness=False,
            run_gradcam_examples=False,
            run_mc_dropout=True,
        )
        all_rows.extend(_extract_summary_rows(exp_name, spec["description"], rep))

    out_json = base_out / "evaluation" / "hparam_experiments.json"
    out_md = base_out / "evaluation" / "hparam_experiments.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump({"splits_path": str(splits_path), "rows": all_rows}, handle, indent=2)

    lines = [
        "# Controlled Hyperparameter & Loss Experiment Comparison",
        "",
        "| Experiment | System | Accuracy | Macro F1 | Weighted F1 | Stage 1 F1 | Stage 2 F1 | ECE | NLL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        lines.append(
            f"| `{r['experiment']}` | `{r['system']}` | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
            f"{r['weighted_f1']:.4f} | {r['stage_1_f1']:.4f} | {r['stage_2_f1']:.4f} | "
            f"{r['ece']:.4f} | {r['nll']:.4f} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved hyperparameter comparison to %s and %s", out_json, out_md)


if __name__ == "__main__":
    main()
