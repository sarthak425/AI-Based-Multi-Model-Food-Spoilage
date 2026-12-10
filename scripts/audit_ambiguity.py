"""CLI for Phase 3 Stage 1 & Stage 2 Manual Review Queue generation and Ambiguity Audit."""

from __future__ import annotations

import argparse
from pathlib import Path

from food_spoilage.config import load_config
import pandas as pd

from food_spoilage.datasets.review_audit import compute_ambiguity_and_review_queue
from food_spoilage.datasets.splitting import verify_no_leakage
from food_spoilage.models.registry import load_checkpoint
from food_spoilage.utils.device import resolve_device
from food_spoilage.utils.logging import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 1/2 Manual Review Queue and Ambiguity Audit.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--target-splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("food_spoilage.audit_ambiguity")
    device = resolve_device(cfg.project.device)
    base_out = Path(cfg.project.output_dir)

    splits_path = args.splits or Path(cfg.data.splits_path)
    splits_df = pd.read_csv(splits_path)
    verify_no_leakage(splits_df)

    models = {}
    for name in cfg.models.backbones:
        ckpt = base_out / name / "checkpoints" / f"best_{name}.pt"
        model, _ = load_checkpoint(ckpt, device=device, expected_backbone=name)
        models[name] = model

    queue_df, audit = compute_ambiguity_and_review_queue(
        models=models,
        splits_df=splits_df,
        cfg=cfg,
        target_splits=tuple(args.target_splits),
    )
    logger.info(
        "Audited %d samples across %s | queue=%d | disagreements=%d | Stage1/2 collapsed to Stage0=%d",
        audit["total_audited_samples"],
        args.target_splits,
        len(queue_df),
        audit["ambiguity_statistics"]["disagreement_count"],
        audit["stage1_vs_stage2_confusion"]["stage1_2_collapsed_to_stage0_count"],
    )


if __name__ == "__main__":
    main()
