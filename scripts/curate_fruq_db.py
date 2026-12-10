"""Curate FruQ-DB (Zenodo DOI: 10.5281/zenodo.7224690) into a 4-stage leakage-free dataset.

Records complete provenance, quarantines corrupted/non-image files, deduplicates exact
SHA-256 copies, clusters time-lapse sequences via vectorized dHash (<= 6), reconciles
native `Mild` frames into Stage 1 vs Stage 2 transparently, and creates grouped
70/15/15 splits with zero cross-split cluster or hash overlap.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from food_spoilage.config import load_config
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from food_spoilage.datasets.ingestion import (
    IMAGE_EXTENSIONS,
    cluster_near_duplicates,
    compute_dhash,
    compute_sha256,
)
from food_spoilage.datasets.labeling import STAGE_NAMES
from food_spoilage.datasets.splitting import create_grouped_stratified_splits, verify_no_leakage
from food_spoilage.utils.logging import get_logger

FRUQ_PROVENANCE: dict[str, Any] = {
    "dataset_name": "Fruit Quality Datasets (FruQ-DB)",
    "doi": "10.5281/zenodo.7224690",
    "source_url": "https://zenodo.org/records/7224690",
    "license": "CC BY 4.0 (Creative Commons Attribution 4.0 International)",
    "permitted_use": "Share and adapt for research/commercial purposes with attribution under CC BY 4.0.",
    "zip_filename": "FruQ-DB.zip",
    "zip_md5": "1a942c2d49dc302bacef155561e1f9a8",
    "download_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    "native_classes": ["Fresh", "Mild", "Rotten"],
    "annotation_reconciliation": (
        "Fresh -> Stage 0; Rotten -> Stage 3; Mild partitioned per visual cluster "
        "into early half (Stage 1: Consume Soon) and late half (Stage 2: Early Spoilage) "
        "via Fresh-to-Rotten visual progression ratio (or frame sequence index for Mild-only clusters)."
    ),
}


def _parse_frame_indices(stem: str) -> tuple[int, int]:
    m = re.match(r"^Image(\d+)(?:\s*\((\d+)\))?$", stem)
    if not m:
        return 0, 1
    return int(m.group(1)), int(m.group(2) or 1)


def curate_fruq_db(
    fruq_root: str | Path,
    cfg_path: str | Path = "configs/default.yaml",
    hamming_threshold: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Curate extracted FruQ-DB directory into manifest, splits, and metadata JSONs."""
    logger = get_logger("food_spoilage.curate_fruq_db")
    cfg = load_config(cfg_path)
    root = Path(fruq_root)
    if (root / "FruQ-DB").is_dir():
        root = root / "FruQ-DB"
    if not root.is_dir():
        raise FileNotFoundError(f"FruQ-DB directory not found at {root}")

    rows: list[dict[str, Any]] = []
    features_by_idx: list[np.ndarray] = []
    corrupted_files: list[dict[str, str]] = []
    skipped_non_image: list[str] = []

    for raw_cls in ("Fresh", "Mild", "Rotten"):
        cls_dir = root / raw_cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Expected folder '{raw_cls}' inside {root}")
        for p in sorted(cls_dir.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() not in IMAGE_EXTENSIONS:
                skipped_non_image.append(p.name)
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    w, h = im.size
                    mode = im.mode
                    feat = (
                        np.asarray(
                            im.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR),
                            dtype=np.float32,
                        ).flatten()
                        / 255.0
                    )
                sha = compute_sha256(p)
                dh = compute_dhash(p)
            except (UnidentifiedImageError, OSError) as exc:
                corrupted_files.append({"filename": p.name, "raw_class": raw_cls, "error": str(exc)})
                continue

            frame_num, paren_idx = _parse_frame_indices(p.stem)
            resolved_p = p.resolve()
            try:
                stored_path = resolved_p.relative_to(Path.cwd().resolve()).as_posix()
            except ValueError:
                stored_path = str(resolved_p)
            rows.append(
                {
                    "image_id": sha[:16],
                    "image_path": stored_path,
                    "food_category": "multi_fruit_11_varieties",
                    "raw_label": raw_cls,
                    "stage_label": 0 if raw_cls == "Fresh" else (3 if raw_cls == "Rotten" else -1),
                    "freshness_pct": 90.0 if raw_cls == "Fresh" else (10.0 if raw_cls == "Rotten" else 50.0),
                    "progression_score": 0.0 if raw_cls == "Fresh" else (1.0 if raw_cls == "Rotten" else 0.5),
                    "frame_num": frame_num,
                    "paren_idx": paren_idx,
                    "width": int(w),
                    "height": int(h),
                    "color_mode": str(mode),
                    "sha256": sha,
                    "dhash": f"{dh:016x}",
                    "specimen_group_id": "",
                    "source_dataset": FRUQ_PROVENANCE["dataset_name"],
                    "annotation_source": (
                        "fruqdb_native_fresh"
                        if raw_cls == "Fresh"
                        else ("fruqdb_native_rotten" if raw_cls == "Rotten" else "pending_mild_split")
                    ),
                    "feat_idx": len(features_by_idx),
                }
            )
            features_by_idx.append(feat)

    raw_df = pd.DataFrame(rows)
    clustered = cluster_near_duplicates(raw_df, hamming_threshold=hamming_threshold)
    exact_dups = int(clustered["is_exact_duplicate"].sum())
    df = clustered[~clustered["is_exact_duplicate"]].reset_index(drop=True)
    # Use phash_cluster_id as specimen_group_id so time-lapse frames stay atomic
    df["specimen_group_id"] = df["phash_cluster_id"]
    df["group_id"] = df["phash_cluster_id"]

    # Partition Mild within each visual cluster into Stage 1 vs Stage 2
    cluster_indices: dict[str, list[int]] = defaultdict(list)
    for idx, cid in enumerate(df["phash_cluster_id"].tolist()):
        cluster_indices[cid].append(idx)

    stage_labels = df["stage_label"].tolist()
    fresh_pcts = df["freshness_pct"].tolist()
    prog_scores = df["progression_score"].tolist()
    ann_sources = df["annotation_source"].tolist()

    for cid, idxs in cluster_indices.items():
        fresh_idxs = [i for i in idxs if df.at[i, "raw_label"] == "Fresh"]
        mild_idxs = [i for i in idxs if df.at[i, "raw_label"] == "Mild"]
        rotten_idxs = [i for i in idxs if df.at[i, "raw_label"] == "Rotten"]
        if not mild_idxs:
            continue

        if fresh_idxs and rotten_idxs:
            mu_f = np.mean([features_by_idx[int(df.at[i, "feat_idx"])] for i in fresh_idxs], axis=0)
            mu_r = np.mean([features_by_idx[int(df.at[i, "feat_idx"])] for i in rotten_idxs], axis=0)
            ranked: list[tuple[float, int, int, int]] = []
            for i in mild_idxs:
                fv = features_by_idx[int(df.at[i, "feat_idx"])]
                d_f = float(np.linalg.norm(fv - mu_f))
                d_r = float(np.linalg.norm(fv - mu_r))
                ratio = d_f / (d_f + d_r + 1e-8)
                ranked.append((ratio, int(df.at[i, "frame_num"]), int(df.at[i, "paren_idx"]), i))
            ranked.sort()
            half = len(ranked) // 2
            for pos, (ratio, _, _, row_i) in enumerate(ranked):
                prog_scores[row_i] = ratio
                if pos < half:
                    stage_labels[row_i] = 1
                    fresh_pcts[row_i] = 65.0
                    ann_sources[row_i] = "fruqdb_mild_cluster_progression_early"
                else:
                    stage_labels[row_i] = 2
                    fresh_pcts[row_i] = 35.0
                    ann_sources[row_i] = "fruqdb_mild_cluster_progression_late"
        else:
            ranked_seq = sorted(
                mild_idxs,
                key=lambda i: (int(df.at[i, "frame_num"]), int(df.at[i, "paren_idx"]), i),
            )
            half = len(ranked_seq) // 2
            for pos, row_i in enumerate(ranked_seq):
                rel = pos / max(len(ranked_seq) - 1, 1)
                prog_scores[row_i] = rel
                if pos < half:
                    stage_labels[row_i] = 1
                    fresh_pcts[row_i] = 65.0
                    ann_sources[row_i] = "fruqdb_mild_chronological_early"
                else:
                    stage_labels[row_i] = 2
                    fresh_pcts[row_i] = 35.0
                    ann_sources[row_i] = "fruqdb_mild_chronological_late"

    df["stage_label"] = stage_labels
    df["freshness_pct"] = fresh_pcts
    df["progression_score"] = prog_scores
    df["annotation_source"] = ann_sources
    df["stage_name"] = [STAGE_NAMES[s] for s in stage_labels]
    df = df.drop(columns=["feat_idx", "frame_num", "paren_idx"])

    manifest_path = Path(cfg.data.manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_path, index=False)

    splits_df = create_grouped_stratified_splits(
        manifest_df=df,
        split_ratios=cfg.data.split_ratios,
        seed=cfg.project.seed,
        group_col="group_id",
        label_col="stage_label",
        output_csv=cfg.data.splits_path,
        summary_json=cfg.data.split_summary_path,
    )
    verify_no_leakage(splits_df, group_col="group_id")

    dim_counts = Counter(zip(df["width"].tolist(), df["height"].tolist()))
    meta_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": FRUQ_PROVENANCE,
        "total_valid_before_dedup": int(len(raw_df)),
        "exact_duplicates_removed": exact_dups,
        "final_image_count": int(len(df)),
        "unique_specimen_clusters": int(df["group_id"].nunique()),
        "hamming_threshold": hamming_threshold,
        "corrupted_files_quarantined": len(corrupted_files),
        "skipped_non_image_files": skipped_non_image,
        "raw_class_distribution": {
            str(k): int(v) for k, v in df["raw_label"].value_counts().sort_index().items()
        },
        "four_stage_distribution": {
            STAGE_NAMES[int(k)]: int(v) for k, v in df["stage_label"].value_counts().sort_index().items()
        },
        "image_dimensions_top5": [
            {"width": int(w), "height": int(h), "count": int(c)}
            for (w, h), c in dim_counts.most_common(5)
        ],
    }
    meta_path = Path(cfg.data.dataset_metadata_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta_payload, handle, indent=2)

    logger.info(
        "Curated FruQ-DB: %d unique images across %d visual clusters (dropped %d exact dups, %d non-image).",
        len(df),
        df["group_id"].nunique(),
        exact_dups,
        len(skipped_non_image),
    )
    return df, splits_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate extracted FruQ-DB into 4-stage splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--fruq-dir", type=Path, default=Path("data/raw/fruq_db/extracted"))
    parser.add_argument("--hamming-threshold", type=int, default=6)
    args = parser.parse_args()
    curate_fruq_db(args.fruq_dir, args.config, hamming_threshold=args.hamming_threshold)


if __name__ == "__main__":
    main()
