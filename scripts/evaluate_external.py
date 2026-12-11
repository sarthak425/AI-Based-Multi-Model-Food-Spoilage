"""CLI to evaluate checkpoints cleanly on an independent external/custom food dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from food_spoilage.config import load_config
from food_spoilage.datasets.external import evaluate_external_dataset
from food_spoilage.utils.logging import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate models on an external dataset with SHA-256 / dHash zero-leakage screening."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--input-dir", type=Path, default=None, help="Directory with stage_0..3 or <category>/stage_0..3")
    parser.add_argument("--manifest-csv", type=Path, default=None, help="CSV with image_path,stage_label,food_category")
    parser.add_argument("--reference-splits", type=Path, default=Path("data/manifests/splits.csv"))
    parser.add_argument("--dataset-name", type=str, default="external_food_dataset")
    parser.add_argument("--source-url", type=str, default="local_collection")
    parser.add_argument("--license", type=str, default="unspecified")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation/external"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("food_spoilage.external_eval")
    provenance = {
        "dataset_name": args.dataset_name,
        "source_url_or_doi": args.source_url,
        "license": args.license,
    }
    report = evaluate_external_dataset(
        cfg=cfg,
        input_dir=args.input_dir,
        manifest_csv=args.manifest_csv,
        reference_splits_path=args.reference_splits,
        output_dir=args.output_dir,
        provenance=provenance,
    )
    dyn = report["systems"]["dynamic_entropy_ensemble"]
    logger.info(
        "External evaluation complete (%s): Accuracy=%.4f Macro-F1=%.4f Weighted-F1=%.4f | Saved to %s",
        args.dataset_name,
        dyn["accuracy"],
        dyn["macro_f1"],
        dyn["weighted_f1"],
        args.output_dir / "external_evaluation_report.json",
    )


if __name__ == "__main__":
    main()
