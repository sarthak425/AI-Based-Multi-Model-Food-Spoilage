"""Tests for 4-stage labeling, deduplication, and zero-leakage grouped splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from food_spoilage.datasets.ingestion import build_manifest_from_directory
from food_spoilage.datasets.labeling import (
    freshness_percent_to_stage,
    longitudinal_time_to_freshness_percent,
)
from food_spoilage.datasets.splitting import create_grouped_stratified_splits, verify_no_leakage
from food_spoilage.exceptions import DatasetIntegrityError, InvalidInputError


def test_freshness_labeling_protocol() -> None:
    assert freshness_percent_to_stage(100.0) == 0
    assert freshness_percent_to_stage(80.0) == 0
    assert freshness_percent_to_stage(79.9) == 1
    assert freshness_percent_to_stage(50.0) == 1
    assert freshness_percent_to_stage(49.9) == 2
    assert freshness_percent_to_stage(20.0) == 2
    assert freshness_percent_to_stage(19.9) == 3
    assert freshness_percent_to_stage(0.0) == 3

    assert longitudinal_time_to_freshness_percent(0.0, 100.0) == 100.0
    assert longitudinal_time_to_freshness_percent(50.0, 100.0) == 50.0
    assert longitudinal_time_to_freshness_percent(120.0, 100.0) == 0.0

    with pytest.raises(InvalidInputError):
        freshness_percent_to_stage(-0.1)
    with pytest.raises(InvalidInputError):
        freshness_percent_to_stage(100.1)


def test_dedup_and_grouped_split_prevents_leakage(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    stage_dirs = ["stage_0", "stage_1", "stage_2", "stage_3"]

    for s_idx, folder in enumerate(stage_dirs):
        d = tmp_path / folder
        d.mkdir(parents=True, exist_ok=True)
        for sample_idx in range(6):
            # Distinct visual texture per group
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"img_{s_idx}_{sample_idx}.png")

    # Add an exact duplicate into stage_0 and verify deduplication drops it
    first_img = (tmp_path / "stage_0" / "img_0_0.png").read_bytes()
    (tmp_path / "stage_0" / "img_0_dup.png").write_bytes(first_img)

    manifest = build_manifest_from_directory(
        tmp_path,
        hamming_threshold=2,
        drop_exact_duplicates=True,
    )
    assert len(manifest) == 24

    # Simulate longitudinal group sharing across consecutive samples
    manifest["group_id"] = [f"spec_{i // 2}" for i in range(len(manifest))]
    manifest["phash_cluster_id"] = manifest["group_id"]
    summary_path = tmp_path / "split_summary.json"
    splits = create_grouped_stratified_splits(
        manifest,
        split_ratios={"train": 0.70, "val": 0.15, "test": 0.15},
        seed=42,
        summary_json=summary_path,
    )
    verify_no_leakage(splits, group_col="group_id")
    assert summary_path.is_file()

    # Verify intentional leakage triggers DatasetIntegrityError
    broken = splits.copy()
    first_grp = broken.loc[broken["split"] == "train", "group_id"].iloc[0]
    broken.loc[broken["split"] == "test", "group_id"] = first_grp
    with pytest.raises(DatasetIntegrityError):
        verify_no_leakage(broken, group_col="group_id")

    # Verify cross-split phash_cluster_id leakage also raises
    broken_ph = splits.copy()
    first_ph = broken_ph.loc[broken_ph["split"] == "train", "phash_cluster_id"].iloc[0]
    broken_ph.loc[broken_ph["split"] == "test", "phash_cluster_id"] = first_ph
    with pytest.raises(DatasetIntegrityError):
        verify_no_leakage(broken_ph, group_col="group_id")

