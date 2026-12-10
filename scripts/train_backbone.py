"""CLI to train one or all three CNN backbones independently."""

from __future__ import annotations

import argparse
from pathlib import Path

from food_spoilage.config import SUPPORTED_BACKBONES, load_config
import pandas as pd
from food_spoilage.datasets.dataset import create_dataloaders
from food_spoilage.datasets.splitting import verify_no_leakage
from food_spoilage.models.registry import build_backbone
from food_spoilage.training.trainer import BackboneTrainer
from food_spoilage.utils.logging import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Train food spoilage CNN backbone(s).")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--splits", type=Path, default=None, help="Path to splits.csv.")
    parser.add_argument(
        "--backbone",
        type=str,
        default="all",
        choices=["all", *SUPPORTED_BACKBONES],
        help="Train a single backbone or all three sequentially.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--class-weighting",
        type=str,
        default=None,
        choices=["none", "inverse_frequency"],
        help="Optional override for training.class_weighting.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.class_weighting is not None:
        cfg.training.class_weighting = args.class_weighting
    logger = get_logger("food_spoilage.train")
    splits_path = args.splits or Path(cfg.data.splits_path)
    if not splits_path.is_file():
        raise FileNotFoundError(
            f"Splits file not found at {splits_path}. Run scripts/prepare_data.py first."
        )

    splits_df = pd.read_csv(splits_path)
    verify_no_leakage(splits_df)
    loaders = create_dataloaders(splits_df, cfg)

    targets = list(cfg.models.backbones) if args.backbone == "all" else [args.backbone]
    base_out = args.output_dir or Path(cfg.project.output_dir)

    for backbone_name in targets:
        logger.info("Starting training for backbone: %s", backbone_name)
        model = build_backbone(
            backbone_name=backbone_name,
            pretrained=cfg.models.pretrained,
            dropout=cfg.models.dropout,
            num_classes=cfg.models.num_classes,
        )
        trainer = BackboneTrainer(model=model, cfg=cfg, run_dir=base_out / backbone_name)
        res = trainer.fit(loaders["train"], loaders["val"])
        logger.info(
            "Finished %s | best epoch=%d (%s=%.4f) | ckpt=%s",
            res.backbone_name,
            res.best_epoch,
            res.best_metric_name,
            res.best_metric_value,
            res.best_checkpoint_path,
        )


if __name__ == "__main__":
    main()

