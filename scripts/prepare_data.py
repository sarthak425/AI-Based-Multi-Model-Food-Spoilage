"""CLI to index, deduplicate, and create leakage-free 70/15/15 dataset splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from food_spoilage.config import load_config
from food_spoilage.datasets.ingestion import build_manifest_from_directory
from food_spoilage.datasets.splitting import create_grouped_stratified_splits
from food_spoilage.utils.logging import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare verified, deduplicated, leakage-free 70/15/15 splits."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--raw-dir", type=Path, required=True, help="Root folder with stage subfolders.")
    parser.add_argument("--manifest-out", type=Path, default=None)
    parser.add_argument("--splits-out", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("food_spoilage.prepare_data")

    manifest_out = args.manifest_out or Path(cfg.data.manifest_path)
    splits_out = args.splits_out or Path(cfg.data.splits_path)

    logger.info("Scanning raw dataset directory: %s", args.raw_dir)
    manifest_df = build_manifest_from_directory(
        root_dir=args.raw_dir,
        hamming_threshold=cfg.data.phash_hamming_threshold,
        drop_exact_duplicates=True,
        output_csv=manifest_out,
        metadata_out=cfg.data.dataset_metadata_path,
    )
    logger.info(
        "Indexed %d unique images across %d groups.",
        len(manifest_df),
        manifest_df["group_id"].nunique(),
    )

    splits_df = create_grouped_stratified_splits(
        manifest_df=manifest_df,
        split_ratios=cfg.data.split_ratios,
        seed=cfg.project.seed,
        output_csv=splits_out,
        summary_json=cfg.data.split_summary_path,
    )

    for split_name in ("train", "val", "test"):
        sub = splits_df[splits_df["split"] == split_name]
        counts = sub["stage_label"].value_counts().sort_index().to_dict()
        logger.info("Split '%s': %d samples | class counts=%s", split_name, len(sub), counts)


if __name__ == "__main__":
    main()
