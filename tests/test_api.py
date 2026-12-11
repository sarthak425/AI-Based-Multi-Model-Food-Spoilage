"""Tests for the FastAPI backend serving the React Spoilage UI and Credits page."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
from fastapi import HTTPException
from PIL import Image
from starlette.datastructures import Headers, UploadFile

from food_spoilage.api.server import (
    ChatAssistantRequest,
    DefectAnnotationRequest,
    ManualReviewRequest,
    RSLSimulateRequest,
    StorageObservationRequest,
    create_app,
)
from food_spoilage.config import AppConfig
from food_spoilage.constants import STAGE_NAMES
from food_spoilage.datasets.ingestion import build_manifest_from_directory
from food_spoilage.datasets.review_audit import compute_ambiguity_and_review_queue
from food_spoilage.datasets.splitting import create_grouped_stratified_splits
from food_spoilage.models.registry import build_backbone, save_checkpoint


def _png_upload(
    filename: str = "sample.png",
    size: tuple[int, int] = (64, 64),
    color: tuple[int, int, int] = (40, 180, 90),
    content_type: str = "image/png",
) -> UploadFile:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return UploadFile(
        filename=filename,
        file=buf,
        headers=Headers({"content-type": content_type}),
    )


def _route_map(app: Any) -> dict[str, Callable[..., Any]]:
    return {
        route.path: route.endpoint
        for route in app.routes
        if hasattr(route, "endpoint") and getattr(route, "path", "").startswith("/api/")
    }


def _endpoint_for(app: Any, path: str, method: str = "GET") -> Callable[..., Any]:
    return next(
        route.endpoint
        for route in app.routes
        if getattr(route, "path", "") == path and method.upper() in getattr(route, "methods", set())
    )


def test_api_blocks_predict_without_checkpoints_and_hides_paths(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.project.output_dir = str(tmp_path / "outputs")
    cfg.data.splits_path = str(tmp_path / "manifests" / "splits.csv")
    app = create_app(cfg=cfg, allow_untrained_demo=False)
    routes = _route_map(app)

    assert set(routes.keys()) == {
        "/api/health",
        "/api/predict",
        "/api/predict/batch",
        "/api/rsl/simulate",
        "/api/rsl/profiles",
        "/api/rsl/observations",
        "/api/rsl/train-regressor",
        "/api/evaluation",
        "/api/evaluation/external",
        "/api/evaluation/food-validator",
        "/api/dataset-stats",
        "/api/review-queue",
        "/api/review-queue/image/{image_id}",
        "/api/review-queue/review",
        "/api/review-queue/export",
        "/api/localization/annotations",
        "/api/localization/evaluate",
        "/api/chat/status",
        "/api/chat",
    }

    health = routes["/api/health"]()
    assert health["version"] == "0.2.0"
    assert health["scope"] == "software_only_rgb_vision"
    assert health["models_loaded"] is False
    assert health["models_trained"] is False
    assert health["model_mode"] == "not_loaded"
    assert [c["name"] for c in health["classes"]] == [STAGE_NAMES[i] for i in range(4)]
    # Ensure no filesystem paths leak in health response
    assert "path" not in json.dumps(health["checkpoints"])

    with pytest.raises(HTTPException) as exc_info:
        routes["/api/predict"](file=_png_upload(), t_amb=None, explain=True)
    assert exc_info.value.status_code == 503

    ev = routes["/api/evaluation"]()
    assert ev["available"] is False
    assert "report_path" not in ev


def test_api_validation_optional_temp_and_untrained_demo(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.project.output_dir = str(tmp_path / "outputs")
    cfg.data.splits_path = str(tmp_path / "manifests" / "splits.csv")
    cfg.food_validation.enabled = False  # Synthetic green squares isolate raw API schema checks
    app = create_app(cfg=cfg, allow_untrained_demo=True)
    routes = _route_map(app)

    # Pure visual classification without manual temperature (t_amb=None), with MC Dropout T=3
    no_temp = routes["/api/predict"](
        file=_png_upload(filename="C:\\Users\\fake\\secret\\apple.png"),
        t_amb=None,
        explain=True,
        faithfulness=True,
        mc_samples=3,
    )
    assert no_temp["mc_dropout"]["mc_samples"] == 3
    assert no_temp["mc_dropout"]["epistemic_mutual_information_bits"] >= 0.0
    assert no_temp["filename"] == "apple.png"  # stripped client directory components
    assert no_temp["rsl_hours"] is None
    assert no_temp["t_amb_celsius"] is None
    assert no_temp["rsl_curve"] == []
    assert "review_required" in no_temp
    assert 0.0 <= no_temp["normalized_uncertainty"] <= 1.0
    assert "equal_weight_prediction" in no_temp
    assert "ensemble_comparison" in no_temp
    assert len(no_temp["model_outputs"]) == 3
    assert no_temp["gradcam_status"] == "ok"
    assert no_temp["faithfulness_metrics"] is not None
    assert "heatmap_legend" in no_temp
    assert no_temp["visualizations"]["ensemble_overlay"].startswith("data:image/png;base64,")
    assert no_temp["visualizations"]["ensemble_raw_heatmap"].startswith("data:image/png;base64,")

    # With manual temperature entry
    with_temp = routes["/api/predict"](file=_png_upload(), t_amb=14.0, explain=True)
    assert with_temp["rsl_hours"] is not None
    assert with_temp["rsl_days"] is not None
    assert math.isclose(with_temp["rsl_days"], with_temp["rsl_hours"] / 24.0, rel_tol=1e-6)
    assert with_temp["rsl_assumptions"]["heuristic_banner"] == "HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED"
    assert with_temp["rsl_validation_status"] == "heuristic_unvalidated"
    assert len(with_temp["rsl_curve"]) > 0
    input_url = with_temp["visualizations"]["input_rgb"]
    decoded = base64.b64decode(input_url.split(",", 1)[1])
    assert Image.open(io.BytesIO(decoded)).size == (224, 224)

    # Invalid content-type -> 415
    bad_mime = UploadFile(
        filename="notes.txt",
        file=io.BytesIO(b"hello"),
        headers=Headers({"content-type": "text/plain"}),
    )
    with pytest.raises(HTTPException) as mime_exc:
        routes["/api/predict"](file=bad_mime, t_amb=None, explain=False)
    assert mime_exc.value.status_code == 415

    # Corrupted bytes with image/* header -> 400
    corrupt = UploadFile(
        filename="corrupt.png",
        file=io.BytesIO(b"not_valid_png_bytes"),
        headers=Headers({"content-type": "image/png"}),
    )
    with pytest.raises(HTTPException) as bad_exc:
        routes["/api/predict"](file=corrupt, t_amb=None, explain=False)
    assert bad_exc.value.status_code == 400

    # Image smaller than 16x16 -> 422
    tiny = _png_upload(size=(8, 8))
    with pytest.raises(HTTPException) as tiny_exc:
        routes["/api/predict"](file=tiny, t_amb=None, explain=False)
    assert tiny_exc.value.status_code == 422

    # Empty upload -> 400
    empty_up = UploadFile(
        filename="empty.png",
        file=io.BytesIO(b""),
        headers=Headers({"content-type": "image/png"}),
    )
    with pytest.raises(HTTPException) as empty_exc:
        routes["/api/predict"](file=empty_up, t_amb=None, explain=False)
    assert empty_exc.value.status_code == 400

    # RSL simulation endpoint with food-specific profile
    sim = routes["/api/rsl/simulate"](
        RSLSimulateRequest(fused_probs=[1.0, 0.0, 0.0, 0.0], t_amb_celsius=14.0, food_category="generic")
    )
    assert math.isclose(sim["rsl_hours"], 80.0, rel_tol=1e-5)
    assert sim["validation_status"] == "heuristic_unvalidated"

    profiles = routes["/api/rsl/profiles"]()
    assert "strawberry" in profiles["profiles"]
    sim_straw = routes["/api/rsl/simulate"](
        RSLSimulateRequest(fused_probs=[1.0, 0.0, 0.0, 0.0], t_amb_celsius=4.0, food_category="strawberry")
    )
    assert math.isclose(sim_straw["rsl_hours"], 72.0, rel_tol=1e-5)
    assert sim_straw["assumptions"]["food_category"] == "strawberry"


def test_api_loads_checkpoints_and_calibration_and_evaluation(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.project.output_dir = str(tmp_path / "outputs")
    cfg.data.splits_path = str(tmp_path / "manifests" / "splits.csv")
    cfg.food_validation.enabled = False  # Synthetic green squares isolate checkpoint loading checks

    ckpt_map: dict[str, Path] = {}
    for name in cfg.models.backbones:
        m = build_backbone(name, pretrained=False, dropout=0.35, num_classes=4)
        ckpt_map[name] = save_checkpoint(path=tmp_path / f"{name}.pt", model=m, epoch=1)

    eval_path = tmp_path / "evaluation_report.json"
    eval_path.write_text(
        json.dumps({"systems": {}, "uncertainty_diagnostics": {"num_samples": 0}}),
        encoding="utf-8",
    )

    app = create_app(
        cfg=cfg,
        checkpoint_paths=ckpt_map,
        allow_untrained_demo=False,
        evaluation_report_path=eval_path,
        temperatures={name: 1.5 for name in cfg.models.backbones},
    )
    routes = _route_map(app)

    health = routes["/api/health"]()
    assert health["models_loaded"] is True
    assert health["models_trained"] is True
    assert health["calibrated"] is True

    data = routes["/api/predict"](file=_png_upload(), t_amb=4.0, explain=False)
    assert data["models_trained"] is True
    assert data["calibrated"] is True
    assert data["warning_banner"] is None
    assert data["gradcam_status"] == "skipped"

    ev = routes["/api/evaluation"]()
    assert ev["available"] is True


def test_api_batch_predict_dataset_stats_and_review_queue(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    rng = np.random.default_rng(123)
    for stage in range(4):
        d = raw_dir / f"stage_{stage}"
        d.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"s{stage}_{i}.png")

    manifest_df = build_manifest_from_directory(raw_dir, hamming_threshold=0)
    splits_path = tmp_path / "manifests" / "splits.csv"
    summary_path = tmp_path / "manifests" / "split_summary.json"
    meta_path = tmp_path / "manifests" / "dataset_metadata.json"
    splits_df = create_grouped_stratified_splits(
        manifest_df, seed=42, output_csv=splits_path, summary_json=summary_path
    )
    meta_path.write_text(
        json.dumps(
            {
                "total_valid_before_dedup": len(splits_df),
                "exact_duplicates_removed": 0,
                "final_image_count": len(splits_df),
                "unique_specimen_clusters": int(splits_df["group_id"].nunique()),
                "four_stage_distribution": {"Fresh (80-100%)": 4},
                "raw_class_distribution": {},
            }
        ),
        encoding="utf-8",
    )

    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.project.output_dir = str(tmp_path / "outputs")
    cfg.data.splits_path = str(splits_path)
    cfg.data.split_summary_path = str(summary_path)
    cfg.data.dataset_metadata_path = str(meta_path)
    cfg.food_validation.enabled = False  # Synthetic dark/green squares isolate quality/batch/review wiring

    app = create_app(cfg=cfg, allow_untrained_demo=True)
    routes = _route_map(app)

    # Quality warning check on small dark image
    pred_dark = routes["/api/predict"](file=_png_upload(size=(64, 64), color=(5, 5, 5)), t_amb=None, explain=False)
    warning_codes = {w["code"] for w in pred_dark["image_quality"]["warnings"]}
    assert "low_resolution" in warning_codes
    assert "dark_image" in warning_codes

    # Batch prediction with mixed valid + corrupted + unsupported files (must not crash batch)
    good_up = _png_upload(filename="good.png", size=(224, 224), color=(90, 150, 90))
    corrupt_up = UploadFile(
        filename="broken.png",
        file=io.BytesIO(b"bad_bytes"),
        headers=Headers({"content-type": "image/png"}),
    )
    text_up = UploadFile(
        filename="notes.txt",
        file=io.BytesIO(b"hello"),
        headers=Headers({"content-type": "text/plain"}),
    )
    batch_res = routes["/api/predict/batch"](files=[good_up, corrupt_up, text_up], t_amb=20.0, explain=False)
    assert batch_res["batch_summary"]["total_files"] == 3
    assert batch_res["batch_summary"]["succeeded"] == 1
    assert batch_res["batch_summary"]["failed"] == 2
    assert batch_res["results"][0]["status"] == "ok"
    assert batch_res["results"][0]["prediction"]["rsl_days"] is not None
    assert batch_res["results"][1]["status"] == "error"
    assert batch_res["results"][2]["status"] == "error"

    # Build review queue in isolated tmp_path/manifests and exercise endpoints
    demo_models = {n: build_backbone(n, pretrained=False, num_classes=4) for n in cfg.models.backbones}
    compute_ambiguity_and_review_queue(
        models=demo_models,
        splits_df=splits_df,
        cfg=cfg,
        target_splits=("train", "val", "test"),
        queue_csv=tmp_path / "manifests" / "manual_review_queue.csv",
        audit_json=Path(cfg.project.output_dir) / "evaluation" / "ambiguity_audit.json",
        reviews_json=tmp_path / "manifests" / "manual_reviews.json",
    )

    stats = routes["/api/dataset-stats"]()
    assert stats["available"] is True
    assert stats["review_stats"]["total_queue_candidates"] > 0

    queue_res = routes["/api/review-queue"]()
    assert queue_res["available"] is True
    target_item = queue_res["items"][0]
    new_stage = (target_item["original_stage_label"] + 1) % 4

    rev_res = routes["/api/review-queue/review"](
        ManualReviewRequest(
            image_id=target_item["image_id"],
            reviewed_stage_label=new_stage,
            reviewer_id="api_tester",
            review_notes="Updated via API",
        )
    )
    assert rev_res["record"]["review_status"] == "corrected"
    exported_csv = routes["/api/review-queue/export"](format="csv")
    assert b"api_tester" in exported_csv.body
    img_resp = routes["/api/review-queue/image/{image_id}"](target_item["image_id"])
    assert Path(img_resp.path).is_file()

    # Localization annotation & IoU/Dice evaluation endpoints
    loc_eval = routes["/api/localization/evaluate"](
        file=_png_upload(size=(224, 224)),
        boxes_json="[[0.2, 0.2, 0.8, 0.8]]",
        normalized=True,
        threshold=0.5,
        sample_id="loc_test_01",
        food_category="tomato",
        save_annotation=True,
    )
    assert 0.0 <= loc_eval["ensemble_localization"]["iou"] <= 1.0
    assert loc_eval["saved_annotation"] is True

    get_anns = _endpoint_for(app, "/api/localization/annotations", "GET")
    post_anns = _endpoint_for(app, "/api/localization/annotations", "POST")
    assert get_anns()["count"] == 1
    ann_post = post_anns(DefectAnnotationRequest(sample_id="loc_direct", boxes=[[0.1, 0.1, 0.5, 0.5]]))
    assert ann_post["status"] == "ok"
    assert get_anns()["count"] == 2

    # Storage observation logging + gated regressor endpoint
    post_obs = _endpoint_for(app, "/api/rsl/observations", "POST")
    get_obs = _endpoint_for(app, "/api/rsl/observations", "GET")
    obs_res = post_obs(
        StorageObservationRequest(
            specimen_id="tomato_batch_01",
            food_category="tomato",
            predicted_stage=0,
            p_spoil=0.02,
            storage_temp_celsius=10.0,
            observed_remaining_hours=150.0,
            endpoint_definition="visible softening",
        )
    )
    assert obs_res["status"] == "ok"
    assert get_obs()["summary"]["total_records"] == 1
    reg_gate = routes["/api/rsl/train-regressor"]()
    assert reg_gate["trained"] is False
    assert reg_gate["validation_status"] == "insufficient_ground_truth_data"

    # Grounded Ollama / offline fallback chatbot endpoints
    chat_stat = routes["/api/chat/status"]()
    assert "ollama" in chat_stat and "default_model" in chat_stat

    chat_res = routes["/api/chat"](
        ChatAssistantRequest(
            question="Explain confidence vs uncertainty for this prediction",
            prediction_payload=pred_dark,
            use_ollama=False,
        )
    )
    assert chat_res["source"] == "deterministic_grounded_fallback"
    assert str(pred_dark["predicted_label"]) in chat_res["reply"]

    with pytest.raises(HTTPException) as bad_chat:
        routes["/api/chat"](ChatAssistantRequest(question="   ", use_ollama=False))
    assert bad_chat.value.status_code == 422


def test_api_food_gate_rejects_non_food_and_preserves_batch(tmp_path: Path) -> None:
    import torch
    from food_spoilage.config import FoodValidationConfig
    from food_spoilage.validation.food_gate import FoodImageValidator, FoodValidatorNet, REJECTION_USER_MESSAGE

    class _ColorGate(FoodValidatorNet):
        def __init__(self) -> None:
            super().__init__(pretrained=False, dropout=0.0)

        def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ch1 = x[:, 1].mean(dim=(1, 2))
            logits = torch.zeros((x.shape[0], 2), dtype=torch.float32, device=x.device)
            emb = torch.zeros((x.shape[0], self.embedding_dim), dtype=torch.float32, device=x.device)
            for i in range(x.shape[0]):
                if float(ch1[i]) > 0.3:
                    logits[i, 0], logits[i, 1] = -3.0, 3.0
                else:
                    logits[i, 0], logits[i, 1] = 3.0, -3.0
                emb[i, 0] = 1.0
            return logits, emb

    proto = torch.zeros((1, 1024), dtype=torch.float32)
    proto[0, 0] = 1.0
    validator = FoodImageValidator(
        model=_ColorGate(),
        cfg=FoodValidationConfig(),
        device="cpu",
        food_prototypes=proto,
        ood_uncertain_distance=0.4,
        ood_reject_distance=1.2,
    )

    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.project.output_dir = str(tmp_path / "outputs")
    app = create_app(cfg=cfg, allow_untrained_demo=True, food_validator=validator)
    routes = _route_map(app)

    health = routes["/api/health"]()
    assert health["food_validator_loaded"] is True
    assert routes["/api/evaluation/food-validator"]()["available"] is False

    # Rejected non-food red document/object upload
    non_food_res = routes["/api/predict"](file=_png_upload(filename="book_page.png", size=(128, 128), color=(235, 30, 30)), t_amb=20.0, explain=True)
    assert non_food_res["food_accepted"] is False
    assert non_food_res["validation_status"] == "rejected"
    assert non_food_res["predicted_stage"] is None
    assert non_food_res["predicted_label"] is None
    assert non_food_res["rsl_hours"] is None
    assert non_food_res["gradcam_status"] == "skipped_food_gate"
    assert non_food_res["food_validation"]["user_message"] == REJECTION_USER_MESSAGE

    # Accepted green produce upload
    food_res = routes["/api/predict"](file=_png_upload(filename="apple.png", size=(128, 128), color=(30, 220, 40)), t_amb=20.0, explain=False)
    assert food_res["food_accepted"] is True
    assert food_res["predicted_stage"] in (0, 1, 2, 3)

    # Mixed batch separates food accepted from non-food rejected safely
    mixed_batch = routes["/api/predict/batch"](
        files=[
            _png_upload(filename="fresh_veg.png", size=(128, 128), color=(30, 220, 40)),
            _png_upload(filename="laptop.png", size=(128, 128), color=(235, 30, 30)),
        ],
        t_amb=15.0,
        explain=False,
    )
    assert mixed_batch["batch_summary"]["succeeded"] == 1
    assert mixed_batch["batch_summary"]["rejected_non_food_count"] == 1
    assert mixed_batch["results"][0]["status"] == "ok"
    assert mixed_batch["results"][1]["status"] == "rejected"
    assert mixed_batch["results"][1]["prediction"]["predicted_stage"] is None