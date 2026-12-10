"""CLI to evaluate individual backbones, equal baseline, dynamic entropy, calibration, and robustness."""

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
    parser = argparse.ArgumentParser(
        description="Evaluate trained models and ensemble on the held-out test split."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--effnet-ckpt", type=Path, default=None)
    parser.add_argument("--mobilenet-ckpt", type=Path, default=None)
    parser.add_argument("--densenet-ckpt", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--skip-benchmarks", action="store_true")
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--skip-gradcam", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("food_spoilage.evaluate")
    device = resolve_device(cfg.project.device)

    splits_path = args.splits or Path(cfg.data.splits_path)
    if not splits_path.is_file():
        raise FileNotFoundError(
            f"Splits file not found at {splits_path}. Run dataset preparation first."
        )
    splits_df = pd.read_csv(splits_path)
    verify_no_leakage(splits_df)
    loaders = create_dataloaders(splits_df, cfg)

    base_out = Path(cfg.project.output_dir)
    ckpt_map = {
        "efficientnet_b0": args.effnet_ckpt
        or (base_out / "efficientnet_b0" / "checkpoints" / "best_efficientnet_b0.pt"),
        "mobilenet_v2": args.mobilenet_ckpt
        or (base_out / "mobilenet_v2" / "checkpoints" / "best_mobilenet_v2.pt"),
        "densenet121": args.densenet_ckpt
        or (base_out / "densenet121" / "checkpoints" / "best_densenet121.pt"),
    }
    models = {}
    for name, ckpt_path in ckpt_map.items():
        model, payload = load_checkpoint(ckpt_path, device=device, expected_backbone=name)
        logger.info("Loaded %s (epoch=%s) from %s", name, payload.get("epoch"), ckpt_path)
        models[name] = model

    out_dir = args.output_dir or (base_out / "evaluation")
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    report = evaluate_ensemble_on_loader(
        models=models,
        loader=loaders["test"],
        cfg=cfg,
        output_dir=out_dir,
        run_benchmarks=not args.skip_benchmarks,
        val_loader=loaders["val"],
        test_df=test_df,
        run_robustness=not args.skip_robustness,
        run_gradcam_examples=not args.skip_gradcam,
    )

    for sys_name, metrics in report["systems"].items():
        logger.info(
            "%-30s | acc=%.4f | macro_f1=%.4f | ece=%.4f",
            sys_name,
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["calibration"]["ece"],
        )


if __name__ == "__main__":
    main()
