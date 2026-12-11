"""Tests for external dataset leakage screening, per-category eval, weighted-F1, and memory profiling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from food_spoilage.config import AppConfig
from food_spoilage.datasets.external import (
    evaluate_external_dataset,
    screen_external_against_reference,
)
from food_spoilage.datasets.ingestion import build_manifest_from_directory
from food_spoilage.datasets.splitting import create_grouped_stratified_splits
from food_spoilage.ensemble.fusion import UncertaintyAwareEnsemble
from food_spoilage.evaluation.benchmark import benchmark_inference_suite
from food_spoilage.models.registry import build_backbone, save_checkpoint


def test_external_dataset_screening_prevents_leakage_and_evaluates_categories(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    ref_raw = tmp_path / "ref_raw"
    for stage in range(4):
        d = ref_raw / f"stage_{stage}"
        d.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"ref_{stage}_{i}.png")

    ref_manifest = build_manifest_from_directory(ref_raw, hamming_threshold=0)
    ref_splits_path = tmp_path / "ref_splits.csv"
    ref_splits = create_grouped_stratified_splits(ref_manifest, seed=42, output_csv=ref_splits_path)

    # External dataset organized by food category + stage AND including one leaked image from train split
    ext_raw = tmp_path / "ext_raw"
    for cat in ("apple", "banana"):
        for stage in range(4):
            d = ext_raw / cat / f"stage_{stage}"
            d.mkdir(parents=True, exist_ok=True)
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"{cat}_{stage}_0.png")

    leaked_train_src = Path(ref_splits[ref_splits["split"] == "train"].iloc[0]["image_path"])
    leaked_dst = ext_raw / "apple" / "stage_0" / "leaked_copy.png"
    leaked_dst.write_bytes(leaked_train_src.read_bytes())

    ext_manifest = build_manifest_from_directory(ext_raw, hamming_threshold=0)
    cleaned, audit = screen_external_against_reference(ext_manifest, ref_splits, hamming_threshold=0)
    assert audit["exact_sha256_overlap_count"] == 1
    assert audit["dropped_leaked_samples"] == 1
    assert audit["zero_leakage_verified"] is True

    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.project.output_dir = str(tmp_path / "outputs")
    ckpt_map = {}
    for name in cfg.models.backbones:
        m = build_backbone(name, pretrained=False, dropout=0.35, num_classes=4)
        ckpt_map[name] = save_checkpoint(tmp_path / f"{name}.pt", model=m, epoch=1)

    report = evaluate_external_dataset(
        cfg=cfg,
        input_dir=ext_raw,
        reference_splits_path=ref_splits_path,
        checkpoint_paths=ckpt_map,
        output_dir=tmp_path / "ext_eval",
        provenance={"dataset_name": "synthetic_ext_check", "license": "CC0"},
    )
    assert report["cross_dataset_leakage_audit"]["dropped_leaked_samples"] == 1
    assert set(report["per_category"].keys()) == {"apple", "banana"}
    assert "weighted_f1" in report["systems"]["dynamic_entropy_ensemble"]
    assert "mcnemar_equal_vs_dynamic" in report["uncertainty_diagnostics"]["equal_vs_dynamic_comparison"]
    assert (tmp_path / "ext_eval" / "external_evaluation_report.json").is_file()


def test_benchmark_suite_measures_latency_and_memory() -> None:
    models = {
        name: build_backbone(name, pretrained=False, dropout=0.35)
        for name in ("efficientnet_b0", "mobilenet_v2", "densenet121")
    }
    ens = UncertaintyAwareEnsemble(models, eps=1e-6)
    bench = benchmark_inference_suite(
        models=models,
        ensemble=ens,
        device=torch.device("cpu"),
        batch_size=1,
        warmup_runs=1,
        timed_runs=2,
        include_gradcam=True,
    )
    assert "memory_mb" in bench
    assert bench["memory_mb"]["ensemble_no_gradcam"]["cpu_tracemalloc_peak_mb"] > 0.0
    assert bench["memory_mb"]["ensemble_with_gradcam_pp"]["cpu_tracemalloc_peak_mb"] > 0.0
