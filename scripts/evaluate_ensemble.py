"""CLI to evaluate individual backbones, equal-weight baseline, and dynamic entropy ensemble."""

from __future__ import annotations

import argparse
from pathlib import Path

from food_spoilage.config import load_config
import pandas as pd
from food_spoilage.datasets.dataset import create_dataloaders
from food_spoilage.datasets.splitting import verify_no_leakage
from food_spoilage.evaluation.evaluator import evaluate_ensemble_on_loader
from food_spoilage.models.registry import load_checkpoint
from food_spoilage.utils.device import resolve_device
from food_spoilage.utils.logging import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models and ensemble on test split.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--effnet-ckpt", type=Path, required=True)
    parser.add_argument("--mobilenet-ckpt", type=Path, required=True)
    parser.add_argument("--densenet-ckpt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--skip-benchmarks", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("food_spoilage.evaluate")
    device = resolve_device(cfg.project.device)

    splits_path = args.splits or Path(cfg.data.splits_path)
    splits_df = pd.read_csv(splits_path)
    verify_no_leakage(splits_df)
    loaders = create_dataloaders(splits_df, cfg)

    ckpt_map = {
        "efficientnet_b0": args.effnet_ckpt,
        "mobilenet_v2": args.mobilenet_ckpt,
        "densenet121": args.densenet_ckpt,
    }
    models = {}
    for name, ckpt_path in ckpt_map.items():
        model, payload = load_checkpoint(ckpt_path, device=device, expected_backbone=name)
        logger.info("Loaded %s (epoch=%s) from %s", name, payload.get("epoch"), ckpt_path)
        models[name] = model

    out_dir = args.output_dir or (Path(cfg.project.output_dir) / "evaluation")
    report = evaluate_ensemble_on_loader(
        models=models,
        loader=loaders["test"],
        cfg=cfg,
        output_dir=out_dir,
        run_benchmarks=not args.skip_benchmarks,
    )

    for sys_name, metrics in report["systems"].items():
        logger.info(
            "%-26s | acc=%.4f | macro_f1=%.4f | ece=%.4f",
            sys_name,
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["calibration"]["ece"],
        )


if __name__ == "__main__":
    main()

