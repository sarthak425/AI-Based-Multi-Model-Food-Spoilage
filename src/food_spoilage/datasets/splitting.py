"""Leakage-free grouped stratified 70% / 15% / 15% dataset splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from food_spoilage.exceptions import DatasetIntegrityError


def create_grouped_stratified_splits(
    manifest_df: pd.DataFrame,
    split_ratios: dict[str, float] | None = None,
    seed: int = 42,
    group_col: str = "group_id",
    label_col: str = "stage_label",
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Assign records to train/val/test partitions without group or hash leakage.

    All rows sharing the same `group_col` (e.g., longitudinal captures or near-duplicate
    clusters) are assigned atomically to a single split while matching target per-class
    split proportions as closely as possible.
    """
    ratios = split_ratios or {"train": 0.70, "val": 0.15, "test": 0.15}
    if set(ratios.keys()) != {"train", "val", "test"}:
        raise DatasetIntegrityError("split_ratios must contain exact keys: train, val, test.")
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise DatasetIntegrityError("split_ratios must sum to 1.0.")

    if manifest_df.empty:
        raise DatasetIntegrityError("Manifest DataFrame is empty.")
    for col in (group_col, label_col):
        if col not in manifest_df.columns:
            raise DatasetIntegrityError(f"Manifest is missing required column '{col}'.")

    df = manifest_df.copy().reset_index(drop=True)
    split_names = ["train", "val", "test"]
    target_fracs = np.array([ratios[s] for s in split_names], dtype=np.float64)

    labels = sorted(df[label_col].unique().tolist())
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    num_labels = len(labels)

    # Aggregate per-group class counts
    group_records: list[tuple[str, np.ndarray, int]] = []
    for grp_id, grp_df in df.groupby(group_col, sort=True):
        counts = np.zeros(num_labels, dtype=np.float64)
        for lbl, cnt in grp_df[label_col].value_counts().items():
            counts[label_to_idx[lbl]] = float(cnt)
        group_records.append((str(grp_id), counts, int(len(grp_df))))

    if len(group_records) < 3:
        raise DatasetIntegrityError(
            f"Need at least 3 distinct groups for train/val/test split, found {len(group_records)}."
        )

    rng = np.random.default_rng(seed)
    rng.shuffle(group_records)
    # Assign larger groups first (while keeping shuffled tie-break) for tighter balance
    group_records.sort(key=lambda item: item[2], reverse=True)

    total_class_counts = sum(item[1] for item in group_records)
    target_class_counts = np.outer(target_fracs, total_class_counts)  # (3, C)
    current_class_counts = np.zeros((3, num_labels), dtype=np.float64)
    current_total_counts = np.zeros(3, dtype=np.float64)
    target_total_counts = target_fracs * len(df)

    group_to_split: dict[str, str] = {}

    for grp_id, grp_counts, grp_size in group_records:
        # Ensure empty splits get populated before optimizing remaining proportions
        empty_splits = [i for i in range(3) if current_total_counts[i] == 0]
        if empty_splits:
            # Choose empty split with highest target shortfall for this group's dominant class
            best_split = max(
                empty_splits,
                key=lambda s_idx: float(np.sum(target_class_counts[s_idx] * (grp_counts > 0))),
            )
        else:
            best_split = 0
            best_score = float("inf")
            for s_idx in range(3):
                cand = current_class_counts.copy()
                cand[s_idx] += grp_counts
                # Normalized L2 class-proportion error + overall split-size error
                class_err = np.sum(
                    ((cand - target_class_counts) / np.maximum(target_class_counts, 1.0)) ** 2
                )
                size_cand = current_total_counts.copy()
                size_cand[s_idx] += grp_size
                size_err = np.sum(
                    ((size_cand - target_total_counts) / np.maximum(target_total_counts, 1.0)) ** 2
                )
                score = float(class_err + 0.5 * size_err)
                if score < best_score:
                    best_score = score
                    best_split = s_idx

        current_class_counts[best_split] += grp_counts
        current_total_counts[best_split] += grp_size
        group_to_split[grp_id] = split_names[best_split]

    df["split"] = df[group_col].astype(str).map(group_to_split)
    verify_no_leakage(df, group_col=group_col)

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


def verify_no_leakage(
    splits_df: pd.DataFrame,
    group_col: str = "group_id",
) -> None:
    """Raise DatasetIntegrityError if any group_id or SHA-256 hash spans multiple splits."""
    if "split" not in splits_df.columns:
        raise DatasetIntegrityError("DataFrame is missing 'split' column.")

    for split_name in ("train", "val", "test"):
        if (splits_df["split"] == split_name).sum() == 0:
            raise DatasetIntegrityError(f"Split '{split_name}' contains zero samples.")

    if group_col in splits_df.columns:
        group_splits = splits_df.groupby(group_col)["split"].nunique()
        leaked_groups = group_splits[group_splits > 1]
        if not leaked_groups.empty:
            raise DatasetIntegrityError(
                f"Detected {len(leaked_groups)} groups leaking across splits: "
                f"{leaked_groups.index.tolist()[:5]}"
            )

    if "sha256" in splits_df.columns:
        sha_splits = splits_df.groupby("sha256")["split"].nunique()
        leaked_sha = sha_splits[sha_splits > 1]
        if not leaked_sha.empty:
            raise DatasetIntegrityError(
                f"Detected {len(leaked_sha)} identical SHA-256 files across splits."
            )

