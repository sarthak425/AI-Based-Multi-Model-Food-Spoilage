"""End-to-end synthetic sanity tests for training, evaluation, and full inference.

Note: Uses small synthetic image tensors strictly to verify software execution,
gradient accumulation, checkpoint loading, evaluation outputs, and batch inference.
Synthetic runs are NOT experimental evidence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from food_spoilage.config import AppConfig
from food_spoilage.datasets.dataset import create_dataloaders
from food_spoilage.datasets.ingestion import build_manifest_from_directory
from food_spoilage.datasets.splitting import create_grouped_stratified_splits
from food_spoilage.evaluation.evaluator import evaluate_ensemble_on_loader
from food_spoilage.inference.predictor import FoodSpoilagePredictor, save_explanation_panel
from food_spoilage.models.registry import build_backbone
from food_spoilage.training.trainer import BackboneTrainer


def _build_synthetic_dataset(root: Path, per_class: int = 6) -> Path:
    rng = np.random.default_rng(7)
    for stage in range(4):
        stage_dir = root / f"stage_{stage}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(stage_dir / f"sample_{stage}_{i}.png")
    return root


def test_e2e_synthetic_train_eval_and_predict(tmp_path: Path) -> None:
    raw_dir = _build_synthetic_dataset(tmp_path / "raw", per_class=6)
    manifest = build_manifest_from_directory(raw_dir, hamming_threshold=0)
    splits = create_grouped_stratified_splits(manifest, seed=42)

    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.project.output_dir = str(tmp_path / "outputs")
    cfg.models.pretrained = False
    cfg.food_validation.enabled = False  # Synthetic random RGB noise isolates 3-CNN pipeline mechanics
    cfg.training.batch_size = 4
    cfg.training.micro_batch_size = 2  # Exercises gradient accumulation (2 steps)
    cfg.training.epochs = 2
    cfg.training.t_max = 2
    cfg.evaluation.latency_warmup_runs = 1
    cfg.evaluation.latency_timed_runs = 2

    loaders = create_dataloaders(splits, cfg)

    ckpts: dict[str, Path] = {}
    trained_models = {}
    for backbone_name in cfg.models.backbones:
        model = build_backbone(
            backbone_name,
            pretrained=False,
            dropout=cfg.models.dropout,
            num_classes=4,
        )
        trainer = BackboneTrainer(model=model, cfg=cfg, run_dir=tmp_path / "runs" / backbone_name)
        res = trainer.fit(loaders["train"], loaders["val"])
        assert res.best_checkpoint_path.is_file()
        assert res.last_checkpoint_path.is_file()
        assert res.history_csv_path.is_file()
        assert res.history_json_path.is_file()
        assert res.curve_plot_path is not None and res.curve_plot_path.is_file()
        ckpts[backbone_name] = res.best_checkpoint_path
        trained_models[backbone_name] = model

    # Comparative evaluation on held-out test loader (with calibration, robustness & Grad-CAM++)
    test_df = splits[splits["split"] == "test"].reset_index(drop=True)
    report = evaluate_ensemble_on_loader(
        models=trained_models,
        loader=loaders["test"],
        cfg=cfg,
        output_dir=tmp_path / "eval",
        run_benchmarks=True,
        val_loader=loaders["val"],
        test_df=test_df,
        run_robustness=True,
        run_gradcam_examples=True,
    )
    assert set(report["systems"].keys()) == {
        "efficientnet_b0",
        "mobilenet_v2",
        "densenet121",
        "equal_weight_ensemble",
        "dynamic_entropy_ensemble",
        "calibrated_dynamic_ensemble",
        "calibrated_clipped_ensemble",
    }
    assert (tmp_path / "eval" / "evaluation_report.json").is_file()
    assert (tmp_path / "eval" / "evaluation_summary.csv").is_file()
    assert (tmp_path / "eval" / "per_class_metrics.csv").is_file()
    assert (tmp_path / "eval" / "disagreement_report.json").is_file()
    assert (tmp_path / "eval" / "reliability_diagrams.png").is_file()

    # Batch inference from saved checkpoints (with and without manual temperature)
    predictor = FoodSpoilagePredictor.from_checkpoints(ckpts, cfg=cfg)
    test_images = test_df["image_path"].tolist()[:2]

    preds_no_temp, _ = predictor.predict_batch(test_images, t_amb_celsius=None, explain=False)
    assert all(p.rsl_hours is None for p in preds_no_temp)

    preds, aligned_rgbs = predictor.predict_batch(test_images, t_amb_celsius=[4.0, 20.0], explain=True)
    assert len(preds) == 2
    for p in preds:
        assert 0 <= p.predicted_stage <= 3
        assert abs(sum(p.fused_probabilities.values()) - 1.0) < 1e-5
        assert abs(sum(p.dynamic_weights.values()) - 1.0) < 1e-5
        assert set(p.gradcam_heatmaps.keys()) == set(cfg.models.backbones)
        assert p.ensemble_heatmap is not None
        assert p.rsl_hours is not None and p.rsl_hours >= 0.0
        assert p.rsl_validation_status == "heuristic_unvalidated"

    panel_path = save_explanation_panel(aligned_rgbs[0], preds[0], tmp_path / "panel.png")
    assert panel_path.is_file()

