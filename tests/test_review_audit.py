"""Tests for Phase 3 non-destructive Manual Review Queue, Ambiguity Audit, and Class Weighting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import pandas as pd
from PIL import Image

from food_spoilage.config import AppConfig
from food_spoilage.datasets.dataset import create_dataloaders
from food_spoilage.datasets.ingestion import build_manifest_from_directory
from food_spoilage.datasets.review_audit import (
    compute_ambiguity_and_review_queue,
    record_manual_review,
)
from food_spoilage.datasets.splitting import create_grouped_stratified_splits
from food_spoilage.models.registry import build_backbone
from food_spoilage.training.trainer import BackboneTrainer, compute_balanced_class_weights


def _make_tiny_dataset(root: Path) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    for stage in range(4):
        d = root / f"stage_{stage}"
        d.mkdir(parents=True, exist_ok=True)
        for idx in range(5):
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"img_{stage}_{idx}.png")
    manifest = build_manifest_from_directory(root, hamming_threshold=0)
    return create_grouped_stratified_splits(manifest, seed=42)


def test_review_queue_audit_and_non_destructive_ledger(tmp_path: Path) -> None:
    splits_df = _make_tiny_dataset(tmp_path / "raw")
    splits_df.loc[splits_df["stage_label"].isin([1, 2]), "raw_label"] = "Mild"
    splits_path = tmp_path / "splits.csv"
    splits_df.to_csv(splits_path, index=False)
    orig_splits_bytes = splits_path.read_bytes()

    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.models.pretrained = False
    cfg.training.micro_batch_size = 4

    models = {
        name: build_backbone(name, pretrained=False, dropout=0.35, num_classes=4)
        for name in cfg.models.backbones
    }
    queue_csv = tmp_path / "queue.csv"
    audit_json = tmp_path / "audit.json"
    reviews_json = tmp_path / "reviews.json"
    reviews_csv = tmp_path / "reviews.csv"

    queue_df, audit = compute_ambiguity_and_review_queue(
        models=models,
        splits_df=splits_df,
        cfg=cfg,
        target_splits=("val", "test"),
        queue_csv=queue_csv,
        audit_json=audit_json,
        reviews_json=reviews_json,
    )
    assert queue_csv.is_file()
    assert audit_json.is_file()
    assert "stage1_vs_stage2_confusion" in audit
    assert "ambiguity_statistics" in audit
    assert not queue_df.empty

    target_id = str(queue_df.iloc[0]["image_id"])
    orig_stage = int(queue_df.iloc[0]["original_stage_label"])
    new_stage = (orig_stage + 1) % 4

    updated = record_manual_review(
        image_id=target_id,
        reviewed_stage_label=new_stage,
        reviewer_id="qa_reviewer",
        review_notes="Adjusted after visual inspection",
        splits_path=splits_path,
        queue_csv=queue_csv,
        reviews_json=reviews_json,
        reviews_csv=reviews_csv,
    )
    assert updated["review_status"] == "corrected"
    assert updated["original_stage_label"] == orig_stage
    assert updated["reviewed_stage_label"] == new_stage
    assert len(updated["correction_history"]) == 1

    # Re-approve back to original preserves chronological history and never modifies splits.csv
    approved = record_manual_review(
        image_id=target_id,
        reviewed_stage_label=orig_stage,
        reviewer_id="lead_reviewer",
        review_notes="Confirmed original stage",
        splits_path=splits_path,
        queue_csv=queue_csv,
        reviews_json=reviews_json,
        reviews_csv=reviews_csv,
    )
    assert approved["review_status"] == "approved"
    assert len(approved["correction_history"]) == 2
    assert splits_path.read_bytes() == orig_splits_bytes
    persisted = json.loads(reviews_json.read_text(encoding="utf-8"))
    assert persisted[target_id]["review_status"] == "approved"


def test_class_weighted_trainer_computes_inverse_frequencies(tmp_path: Path) -> None:
    weights = compute_balanced_class_weights([0, 0, 0, 1, 2, 3], num_classes=4)
    assert weights.shape == (4,)
    assert float(weights[0]) < float(weights[1])
    assert abs(float(weights.mean()) - 1.0) < 1e-5

    splits_df = _make_tiny_dataset(tmp_path / "raw_w")
    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.project.output_dir = str(tmp_path / "out_w")
    cfg.models.pretrained = False
    cfg.training.batch_size = 4
    cfg.training.micro_batch_size = 2
    cfg.training.epochs = 1
    cfg.training.t_max = 1
    cfg.training.class_weighting = "inverse_frequency"

    loaders = create_dataloaders(splits_df, cfg)
    model = build_backbone("mobilenet_v2", pretrained=False, dropout=0.35, num_classes=4)
    trainer = BackboneTrainer(model=model, cfg=cfg)
    trainer.fit(loaders["train"], loaders["val"])
    assert trainer.class_weights_list is not None
    assert len(trainer.class_weights_list) == 4

    # Controlled sqrt_inverse + label_smoothing + weighted sampler variant
    sqrt_w = compute_balanced_class_weights([0, 0, 0, 0, 1, 2, 3], num_classes=4, mode="sqrt_inverse")
    assert float(sqrt_w[1]) < float(compute_balanced_class_weights([0, 0, 0, 0, 1, 2, 3], num_classes=4, mode="inverse_frequency")[1])
    cfg_sqrt = AppConfig()
    cfg_sqrt.project.device = "cpu"
    cfg_sqrt.project.output_dir = str(tmp_path / "out_sqrt")
    cfg_sqrt.models.pretrained = False
    cfg_sqrt.training.batch_size = 4
    cfg_sqrt.training.micro_batch_size = 2
    cfg_sqrt.training.epochs = 1
    cfg_sqrt.training.t_max = 1
    cfg_sqrt.training.class_weighting = "sqrt_inverse"
    cfg_sqrt.training.label_smoothing = 0.05
    cfg_sqrt.training.use_weighted_sampler = True
    loaders_s = create_dataloaders(splits_df, cfg_sqrt)
    assert isinstance(loaders_s["train"].sampler, torch.utils.data.WeightedRandomSampler)
    m_s = build_backbone("mobilenet_v2", pretrained=False, dropout=0.45, num_classes=4)
    BackboneTrainer(model=m_s, cfg=cfg_sqrt).fit(loaders_s["train"], loaders_s["val"])
