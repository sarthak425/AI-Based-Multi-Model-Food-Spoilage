"""Tests for manual defect bounding-box / mask localization (IoU, Dice, Pointing Game)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from food_spoilage.config import AppConfig
from food_spoilage.ensemble.fusion import UncertaintyAwareEnsemble
from food_spoilage.exceptions import InvalidInputError
from food_spoilage.explainability.localization import (
    boxes_to_binary_mask,
    compute_heatmap_localization_metrics,
    compute_mask_overlap,
    evaluate_gradcam_localization_on_sample,
    load_binary_mask,
    load_defect_annotations,
    save_defect_annotation,
)
from food_spoilage.models.registry import build_backbone


def test_boxes_to_mask_and_exact_iou_dice() -> None:
    mask = boxes_to_binary_mask([[0.25, 0.25, 0.75, 0.75]], height=100, width=100, normalized=True)
    assert mask.shape == (100, 100)
    assert mask.sum() == 2500

    # Exact overlap: 50x50 box overlapping 50x50 box across half width (25x50 = 1250 intersection)
    gt = np.zeros((100, 100), dtype=bool)
    gt[25:75, 25:75] = True
    pred = np.zeros((100, 100), dtype=bool)
    pred[25:75, 50:100] = True
    ov = compute_mask_overlap(pred, gt)
    assert ov["intersection_pixels"] == 1250
    assert ov["union_pixels"] == 3750
    assert ov["iou"] == pytest.approx(1250.0 / 3750.0)
    assert ov["dice"] == pytest.approx(2500.0 / 5000.0)

    # Heatmap perfectly centered in GT box -> pointing game hit + energy inside mask == 1.0
    hm = np.zeros((100, 100), dtype=np.float32)
    hm[35:65, 35:65] = 0.9
    hm[45, 45] = 1.0
    loc = compute_heatmap_localization_metrics(hm, gt, threshold=0.5)
    assert loc["pointing_game_hit"] is True
    assert loc["energy_inside_mask_ratio"] == pytest.approx(1.0)
    assert 0.0 < loc["iou"] < 1.0
    assert len(loc["threshold_sweep"]) == 5
    assert "NOT pixel-accurate defect segmentation" in loc["disclaimer"]


def test_load_binary_mask_and_validation_errors(tmp_path: Path) -> None:
    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[16:48, 16:48] = 255
    mask_file = tmp_path / "mask.png"
    Image.fromarray(mask_arr).save(mask_file)

    loaded = load_binary_mask(mask_file, target_size=(224, 224))
    assert loaded.shape == (224, 224)
    assert loaded.dtype == bool
    assert loaded.sum() > 0

    with pytest.raises(InvalidInputError):
        boxes_to_binary_mask([], height=224, width=224)
    with pytest.raises(InvalidInputError):
        boxes_to_binary_mask([[0.8, 0.2, 0.3, 0.9]], height=224, width=224)
    with pytest.raises(InvalidInputError):
        load_binary_mask(np.zeros((32, 32), dtype=np.uint8))


def test_defect_annotation_store_and_gradcam_localization(tmp_path: Path) -> None:
    ann_file = tmp_path / "defect_annotations.json"
    saved = save_defect_annotation(
        sample_id="img_001",
        boxes=[[0.2, 0.2, 0.8, 0.8]],
        normalized=True,
        food_category="tomato",
        annotator_id="researcher_a",
        notes="Visible bruise center",
        annotations_path=ann_file,
    )
    assert saved["sample_id"] == "img_001"
    loaded_store = load_defect_annotations(ann_file)
    assert "img_001" in loaded_store
    assert loaded_store["img_001"]["food_category"] == "tomato"

    cfg = AppConfig()
    cfg.project.device = "cpu"
    models = {
        name: build_backbone(name, pretrained=False, dropout=0.35)
        for name in cfg.models.backbones
    }
    ensemble = UncertaintyAwareEnsemble(models, eps=cfg.ensemble.eps)
    rgb = Image.fromarray(np.full((224, 224, 3), 130, dtype=np.uint8), mode="RGB")
    gt = boxes_to_binary_mask(saved["boxes"], height=224, width=224, normalized=True)

    loc_report = evaluate_gradcam_localization_on_sample(
        models=models,
        ensemble=ensemble,
        cfg=cfg,
        rgb_image=rgb,
        gt_mask=gt,
        threshold=0.5,
    )
    assert set(loc_report["per_model_localization"].keys()) == set(cfg.models.backbones)
    assert 0.0 <= loc_report["ensemble_localization"]["iou"] <= 1.0
    assert 0.0 <= loc_report["ensemble_localization"]["dice"] <= 1.0
