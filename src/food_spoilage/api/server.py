"""FastAPI application wrapping FoodSpoilagePredictor, Grad-CAM++, and optional RSL simulation.

Priority 4 (Item 13) & Priority 3 (Items 9-10) safeguards:
- Software-only RGB input (webcam capture or file upload); no hardware/sensor endpoints.
- Validates MIME/format, file size (<=20 MB), and image dimensions (16..8192 px).
- Never exposes local filesystem paths or raw internal exceptions to clients.
- Makes ambient temperature (`t_amb`) optional for pure visual classification without RSL.
- Isolates Grad-CAM++ failures so classification still succeeds cleanly.
"""

from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from food_spoilage.assistant.contract import GroundedAssistantConfig
from food_spoilage.assistant.service import (
    answer_grounded_question,
    check_ollama_health,
)
from food_spoilage.config import AppConfig, load_config
from food_spoilage.datasets.labeling import get_class_metadata
from food_spoilage.datasets.review_audit import (
    DEFAULT_AMBIGUITY_AUDIT_JSON,
    DEFAULT_MANUAL_REVIEWS_CSV,
    DEFAULT_MANUAL_REVIEWS_JSON,
    DEFAULT_REVIEW_QUEUE_CSV,
    load_manual_reviews,
    record_manual_review,
)
from food_spoilage.exceptions import InvalidInputError
from food_spoilage.explainability.localization import (
    DEFAULT_DEFECT_ANNOTATIONS_JSON,
    boxes_to_binary_mask,
    evaluate_gradcam_localization_on_sample,
    load_defect_annotations,
    save_defect_annotation,
)
from food_spoilage.inference.predictor import FoodSpoilagePredictor
from food_spoilage.models.backbones import BACKBONE_FEATURE_DIMS, count_parameters
from food_spoilage.models.registry import build_backbone
from food_spoilage.preprocessing.quality import inspect_image_quality
from food_spoilage.shelf_life.observations import (
    DEFAULT_RSL_REGRESSOR_JSON,
    DEFAULT_STORAGE_OBSERVATIONS_CSV,
    DEFAULT_STORAGE_OBSERVATIONS_JSON,
    load_storage_observations,
    record_storage_observation,
    summarize_storage_observations,
    train_and_evaluate_rsl_regressor,
)
from food_spoilage.shelf_life.rsl import (
    estimate_rsl_single,
    list_food_rsl_profiles,
    resolve_food_rsl_profile,
)
from food_spoilage.utils.device import resolve_device
from food_spoilage.utils.logging import get_logger
from food_spoilage.validation.food_gate import FoodImageValidator

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MIN_IMAGE_DIM = 16
MAX_IMAGE_DIM = 8192
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}
DEFAULT_CURVE_TEMPS = [-5.0, 0.0, 4.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
MAX_BATCH_FILES = 50


class RSLSimulateRequest(BaseModel):
    """Request payload for exact Q10 RSL curve simulation."""

    fused_probs: list[float] = Field(..., min_length=4, max_length=4)
    t_amb_celsius: float = 4.0
    temperatures: list[float] = Field(default_factory=lambda: list(DEFAULT_CURVE_TEMPS))
    food_category: str = "generic"


class ManualReviewRequest(BaseModel):
    """Request payload to approve or correct a Stage 1/2 queue sample non-destructively."""

    image_id: str = Field(..., min_length=1)
    reviewed_stage_label: int = Field(..., ge=0, le=3)
    reviewer_id: str = Field(default="authorized_reviewer", min_length=1)
    review_notes: str = Field(default="")


class DefectAnnotationRequest(BaseModel):
    """Manual bounding-box defect annotation record (never treated as auto segmentation)."""

    sample_id: str = Field(..., min_length=1)
    boxes: list[list[float]] = Field(..., min_length=1)
    normalized: bool = True
    food_category: str = "generic"
    annotator_id: str = "authorized_annotator"
    notes: str = ""


class StorageObservationRequest(BaseModel):
    """Observed real longitudinal storage endpoint record for honest RSL validation."""

    specimen_id: str = Field(..., min_length=1)
    food_category: str = "generic"
    predicted_stage: int = Field(..., ge=0, le=3)
    p_spoil: float = Field(..., ge=0.0, le=1.0)
    storage_temp_celsius: float = Field(..., ge=-273.15)
    observed_remaining_hours: float = Field(..., ge=0.0)
    endpoint_definition: str = Field(..., min_length=1)
    observer_id: str = "research_observer"
    notes: str = ""


class ChatAssistantRequest(BaseModel):
    """Request payload for the grounded Ollama / offline explanation chatbot."""

    question: str = Field(..., min_length=1, max_length=2000)
    prediction_payload: dict[str, Any] | None = None
    history: list[dict[str, str]] = Field(default_factory=list)
    model_name: str | None = None
    use_ollama: bool = True


def _decode_and_validate_upload(file: UploadFile) -> tuple[Image.Image, dict[str, Any], str]:
    """Decode and validate a single uploaded image without touching filesystem paths."""
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail="Unsupported media type. Please provide a valid JPEG, PNG, WEBP, or BMP image.",
        )

    raw_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the 20 MB limit.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img_format = (img.format or "").upper()
            if img_format and img_format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported image format '{img_format}'. Use JPEG, PNG, WEBP, or BMP.",
                )
            width, height = img.size
            if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
                raise HTTPException(
                    status_code=422,
                    detail=f"Image dimensions ({width}x{height}) are smaller than minimum {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} px.",
                )
            if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
                raise HTTPException(
                    status_code=422,
                    detail=f"Image dimensions ({width}x{height}) exceed maximum {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM} px.",
                )
            rgb_pil = img.convert("RGB")
            rgb_pil.load()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file could not be decoded as a valid image.",
        ) from None

    quality = inspect_image_quality(rgb_pil)
    safe_name = Path(file.filename or "captured_image.png").name
    return rgb_pil, quality, safe_name


def _array_to_png_data_url(rgb_uint8: np.ndarray) -> str:
    img = Image.fromarray(rgb_uint8.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _default_checkpoint_paths(cfg: AppConfig) -> dict[str, Path]:
    base = Path(cfg.project.output_dir)
    return {
        name: base / name / "checkpoints" / f"best_{name}.pt"
        for name in cfg.models.backbones
    }


def _load_calibration_temperatures(cfg: AppConfig) -> dict[str, float] | None:
    cal_path = Path(cfg.project.output_dir) / "evaluation" / "calibration_temperatures.json"
    if not cal_path.is_file():
        return None
    try:
        with cal_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        temps = data.get("temperatures")
        if isinstance(temps, dict):
            return {k: float(v) for k, v in temps.items()}
    except Exception:
        return None
    return None


def create_app(
    cfg: AppConfig | None = None,
    checkpoint_paths: Mapping[str, str | Path] | None = None,
    allow_untrained_demo: bool = False,
    evaluation_report_path: str | Path | None = None,
    temperatures: Mapping[str, float] | None = None,
    food_validator: FoodImageValidator | None = None,
    food_validator_path: str | Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI backend for the React frontend."""
    app_cfg = cfg or load_config()
    logger = get_logger("food_spoilage.api")
    device = resolve_device(app_cfg.project.device)
    resolved_ckpts = {
        name: Path(p)
        for name, p in (checkpoint_paths or _default_checkpoint_paths(app_cfg)).items()
    }
    eval_path = Path(
        evaluation_report_path
        or Path(app_cfg.project.output_dir) / "evaluation" / "evaluation_report.json"
    )
    external_eval_path = Path(app_cfg.project.output_dir) / "evaluation" / "external" / "external_evaluation_report.json"
    food_val_report_path = Path(app_cfg.project.output_dir) / "food_validator" / "food_validator_evaluation.json"
    manifests_dir = Path(app_cfg.data.splits_path).parent
    review_queue_csv = manifests_dir / DEFAULT_REVIEW_QUEUE_CSV.name
    manual_reviews_json = manifests_dir / DEFAULT_MANUAL_REVIEWS_JSON.name
    manual_reviews_csv = manifests_dir / DEFAULT_MANUAL_REVIEWS_CSV.name
    defect_annotations_json = manifests_dir / DEFAULT_DEFECT_ANNOTATIONS_JSON.name
    storage_observations_json = manifests_dir / DEFAULT_STORAGE_OBSERVATIONS_JSON.name
    storage_observations_csv = manifests_dir / DEFAULT_STORAGE_OBSERVATIONS_CSV.name
    rsl_regressor_json = Path(app_cfg.project.output_dir) / "shelf_life" / DEFAULT_RSL_REGRESSOR_JSON.name
    resolved_temps = temperatures or _load_calibration_temperatures(app_cfg)

    resolved_food_validator = food_validator
    if resolved_food_validator is None and app_cfg.food_validation.enabled:
        fv_ckpt = Path(food_validator_path or app_cfg.food_validation.checkpoint_path)
        if food_validator_path is not None or fv_ckpt.is_file():
            resolved_food_validator = FoodImageValidator.from_checkpoint(
                fv_ckpt, cfg=app_cfg.food_validation, device=device
            )

    all_ckpts_exist = all(
        name in resolved_ckpts and resolved_ckpts[name].is_file()
        for name in app_cfg.models.backbones
    )

    predictor: FoodSpoilagePredictor | None = None
    models_trained = False
    model_mode = "not_loaded"
    backbone_specs: list[dict[str, Any]] = []

    if all_ckpts_exist:
        predictor = FoodSpoilagePredictor.from_checkpoints(
            resolved_ckpts,
            cfg=app_cfg,
            temperatures=resolved_temps,
            food_validator_path=food_validator_path,
        )
        if resolved_food_validator is not None:
            predictor.food_validator = resolved_food_validator
        models_trained = True
        model_mode = "trained_checkpoints"
    elif allow_untrained_demo:
        demo_models = {
            name: build_backbone(
                backbone_name=name,
                pretrained=False,
                dropout=app_cfg.models.dropout,
                num_classes=app_cfg.models.num_classes,
                device=device,
            )
            for name in app_cfg.models.backbones
        }
        predictor = FoodSpoilagePredictor(
            models=demo_models,
            cfg=app_cfg,
            food_validator=resolved_food_validator,
        )
        models_trained = False
        model_mode = "untrained_demo"

    if predictor is not None:
        for name, model in predictor.models.items():
            counts = count_parameters(model)
            backbone_specs.append(
                {
                    "name": name,
                    "feature_dim": BACKBONE_FEATURE_DIMS[name],
                    "total_params": counts["total"],
                    "trainable_params": counts["trainable"],
                }
            )
    else:
        for name in app_cfg.models.backbones:
            backbone_specs.append(
                {
                    "name": name,
                    "feature_dim": BACKBONE_FEATURE_DIMS[name],
                    "total_params": None,
                    "trainable_params": None,
                }
            )

    app = FastAPI(
        title="Food Spoilage Ensemble API",
        version="0.2.0",
        description=(
            "Software-only RGB image classification (webcam capture or upload), dynamic entropy "
            "fusion, Grad-CAM++ localization, and optional manual-temperature Q10 RSL estimation."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.2.0",
            "scope": "software_only_rgb_vision",
            "models_loaded": predictor is not None,
            "models_trained": models_trained,
            "calibrated": bool(predictor.calibrated) if predictor is not None else False,
            "model_mode": model_mode,
            "device": str(device),
            "classes": get_class_metadata(),
            "checkpoints": {
                name: {
                    "available": bool(name in resolved_ckpts and resolved_ckpts[name].is_file()),
                }
                for name in app_cfg.models.backbones
            },
            "backbones": backbone_specs,
            "food_validator_loaded": bool(predictor is not None and predictor.food_validator is not None),
            "food_validator_mode": (
                "active_mobilenet_v3_small_gate"
                if (predictor is not None and predictor.food_validator is not None)
                else "not_loaded"
            ),
            "rsl_validation_status": app_cfg.shelf_life.validation_status,
        }

    def _format_prediction_payload(
        rgb_pil: Image.Image,
        quality: dict[str, Any],
        safe_name: str,
        t_amb: float | None,
        explain: bool,
        compute_faith: bool,
        mc_samples: int = 0,
        food_category: str = "generic",
    ) -> dict[str, Any]:
        assert predictor is not None
        preds, aligned_rgbs = predictor.predict_batch(
            sources=[rgb_pil],
            t_amb_celsius=t_amb,
            explain=explain,
            compute_faithfulness=compute_faith,
            mc_samples=mc_samples,
            food_category=food_category,
        )
        pred = preds[0]
        aligned_rgb = aligned_rgbs[0]

        rsl_curve: list[dict[str, float]] = []
        if t_amb is not None and pred.food_accepted and pred.predicted_stage is not None:
            prof = resolve_food_rsl_profile(food_category)
            use_custom_cat = prof["category"] != "generic"
            fused_vec = torch.tensor(list(pred.fused_probabilities.values()), dtype=torch.float32)
            for temp_c in DEFAULT_CURVE_TEMPS:
                pt = estimate_rsl_single(
                    fused_probs=fused_vec,
                    t_amb_celsius=temp_c,
                    predicted_stage=pred.predicted_stage,
                    rsl_base_hours=None if use_custom_cat else app_cfg.shelf_life.rsl_base_hours,
                    q10=None if use_custom_cat else app_cfg.shelf_life.q10,
                    t_ref_celsius=None if use_custom_cat else app_cfg.shelf_life.t_ref_celsius,
                    validation_status=pred.rsl_validation_status,
                    food_category=food_category,
                )
                rsl_curve.append({"t_amb_celsius": temp_c, "rsl_hours": pt.rsl_hours})

        overlays_b64 = (
            {k: _array_to_png_data_url(v) for k, v in pred.gradcam_overlays.items()}
            if (pred.food_accepted and explain and pred.gradcam_status == "ok")
            else {}
        )
        raw_heatmaps_b64 = (
            {k: _array_to_png_data_url(v) for k, v in pred.gradcam_raw_heatmaps_rgb.items()}
            if (pred.food_accepted and explain and pred.gradcam_status == "ok")
            else {}
        )
        ensemble_overlay_b64 = (
            _array_to_png_data_url(pred.ensemble_overlay)
            if (pred.food_accepted and explain and pred.gradcam_status == "ok" and pred.ensemble_overlay is not None)
            else None
        )
        ensemble_raw_b64 = (
            _array_to_png_data_url(pred.ensemble_raw_heatmap_rgb)
            if (pred.food_accepted and explain and pred.gradcam_status == "ok" and pred.ensemble_raw_heatmap_rgb is not None)
            else None
        )

        return {
            **pred.to_summary_dict(),
            "filename": safe_name,
            "image_quality": quality,
            "models_trained": models_trained,
            "model_mode": model_mode,
            "warning_banner": (
                None
                if models_trained
                else (
                    "UNTRAINED DEMO MODE: Predictions use uninitialized 4-class heads for software "
                    "pipeline inspection only and must not be used for real evaluation."
                )
            ),
            "rsl_curve": rsl_curve,
            "visualizations": {
                "input_rgb": _array_to_png_data_url(aligned_rgb),
                "overlays_by_model": overlays_b64,
                "raw_heatmaps_by_model": raw_heatmaps_b64,
                "ensemble_overlay": ensemble_overlay_b64,
                "ensemble_raw_heatmap": ensemble_raw_b64,
            },
        }

    @app.post("/api/predict")
    def predict(
        file: UploadFile = File(...),
        t_amb: float | None = Form(None),
        explain: bool = Form(True),
        faithfulness: bool = Form(False),
        mc_samples: int = Form(0),
        food_category: str = Form("generic"),
    ) -> dict[str, Any]:
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Trained model checkpoints are not available on the server. Train models first "
                    "or start the API in untrained demo mode for pipeline inspection."
                ),
            )

        rgb_pil, quality, safe_name = _decode_and_validate_upload(file)
        resolved_t = None if isinstance(t_amb, type(Form(None))) else t_amb
        resolved_explain = explain if isinstance(explain, bool) else True
        compute_faith = faithfulness if isinstance(faithfulness, bool) else False
        resolved_mc = mc_samples if isinstance(mc_samples, int) else 0
        resolved_cat = food_category if isinstance(food_category, str) else "generic"
        if resolved_mc not in (0,) and not (2 <= resolved_mc <= 50):
            raise HTTPException(
                status_code=422,
                detail="mc_samples must be 0 (deterministic) or an integer between 2 and 50.",
            )
        try:
            return _format_prediction_payload(
                rgb_pil=rgb_pil,
                quality=quality,
                safe_name=safe_name,
                t_amb=resolved_t,
                explain=resolved_explain,
                compute_faith=compute_faith,
                mc_samples=resolved_mc,
                food_category=resolved_cat,
            )
        except InvalidInputError as exc:
            logger.warning("Rejected inference input: %s", exc)
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except Exception:
            logger.exception("Unexpected inference failure")
            raise HTTPException(
                status_code=500,
                detail="Internal inference error occurred while analyzing the image.",
            ) from None

    @app.post("/api/predict/batch")
    def predict_batch_endpoint(
        files: list[UploadFile] = File(...),
        t_amb: float | None = Form(None),
        explain: bool = Form(False),
        food_category: str = Form("generic"),
    ) -> dict[str, Any]:
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Trained model checkpoints are not available on the server. Train models first "
                    "or start the API in untrained demo mode for pipeline inspection."
                ),
            )
        if not files:
            raise HTTPException(status_code=400, detail="At least one image file is required.")
        if len(files) > MAX_BATCH_FILES:
            raise HTTPException(
                status_code=422,
                detail=f"Batch size exceeds limit of {MAX_BATCH_FILES} files per request.",
            )

        resolved_t = None if isinstance(t_amb, type(Form(None))) else t_amb
        resolved_explain = explain if isinstance(explain, bool) else False
        resolved_cat = food_category if isinstance(food_category, str) else "generic"

        results: list[dict[str, Any]] = []
        stage_counts: dict[str, int] = {meta["name"]: 0 for meta in get_class_metadata()}
        confidences: list[float] = []
        entropies: list[float] = []
        review_count = 0
        rejected_count = 0
        uncertain_count = 0

        for upload in files:
            safe_name = Path(upload.filename or "unnamed_image").name
            try:
                rgb_pil, quality, clean_name = _decode_and_validate_upload(upload)
                pred_payload = _format_prediction_payload(
                    rgb_pil=rgb_pil,
                    quality=quality,
                    safe_name=clean_name,
                    t_amb=resolved_t,
                    explain=resolved_explain,
                    compute_faith=False,
                    food_category=resolved_cat,
                )
                food_accepted = bool(pred_payload.get("food_accepted", True))
                val_status = str(pred_payload.get("validation_status", "accepted"))
                fv_info = pred_payload.get("food_validation") or {}

                if food_accepted:
                    stage_lbl = str(pred_payload["predicted_label"])
                    stage_counts[stage_lbl] = stage_counts.get(stage_lbl, 0) + 1
                    confidences.append(float(pred_payload["top_confidence"]))
                    entropies.append(float(pred_payload["fused_entropy_bits"]))
                    if pred_payload["review_required"]:
                        review_count += 1
                    results.append(
                        {
                            "filename": clean_name,
                            "status": "ok",
                            "error": None,
                            "prediction": pred_payload,
                        }
                    )
                else:
                    if val_status == "uncertain":
                        uncertain_count += 1
                        review_count += 1
                        row_status = "uncertain"
                    else:
                        rejected_count += 1
                        row_status = "rejected"
                    results.append(
                        {
                            "filename": clean_name,
                            "status": row_status,
                            "error": str(fv_info.get("user_message") or fv_info.get("reason") or "Image blocked by food gate."),
                            "prediction": pred_payload,
                        }
                    )
            except HTTPException as exc:
                results.append(
                    {
                        "filename": safe_name,
                        "status": "error",
                        "error": str(exc.detail),
                        "prediction": None,
                    }
                )
            except InvalidInputError as exc:
                results.append(
                    {
                        "filename": safe_name,
                        "status": "error",
                        "error": str(exc),
                        "prediction": None,
                    }
                )
            except Exception:
                logger.exception("Unexpected error in batch item %s", safe_name)
                results.append(
                    {
                        "filename": safe_name,
                        "status": "error",
                        "error": "Unexpected error analyzing this file.",
                        "prediction": None,
                    }
                )

        succeeded = sum(1 for r in results if r["status"] == "ok")
        failed = sum(1 for r in results if r["status"] == "error")
        return {
            "models_trained": models_trained,
            "model_mode": model_mode,
            "batch_summary": {
                "total_files": len(results),
                "succeeded": succeeded,
                "rejected_non_food_count": rejected_count,
                "uncertain_count": uncertain_count,
                "failed": failed,
                "review_required_count": review_count,
                "stage_distribution": stage_counts,
                "mean_confidence": float(np.mean(confidences)) if confidences else None,
                "mean_entropy_bits": float(np.mean(entropies)) if entropies else None,
            },
            "results": results,
        }

    @app.post("/api/rsl/simulate")
    def simulate_rsl(payload: RSLSimulateRequest) -> dict[str, Any]:
        try:
            probs_t = torch.tensor(payload.fused_probs, dtype=torch.float32)
            prof = resolve_food_rsl_profile(payload.food_category)
            use_custom_cat = prof["category"] != "generic"
            point = estimate_rsl_single(
                fused_probs=probs_t,
                t_amb_celsius=payload.t_amb_celsius,
                rsl_base_hours=None if use_custom_cat else app_cfg.shelf_life.rsl_base_hours,
                q10=None if use_custom_cat else app_cfg.shelf_life.q10,
                t_ref_celsius=None if use_custom_cat else app_cfg.shelf_life.t_ref_celsius,
                validation_status=app_cfg.shelf_life.validation_status,
                food_category=payload.food_category,
            )
            curve = []
            for t_val in payload.temperatures:
                c_pt = estimate_rsl_single(
                    fused_probs=probs_t,
                    t_amb_celsius=t_val,
                    predicted_stage=point.predicted_stage,
                    rsl_base_hours=None if use_custom_cat else app_cfg.shelf_life.rsl_base_hours,
                    q10=None if use_custom_cat else app_cfg.shelf_life.q10,
                    t_ref_celsius=None if use_custom_cat else app_cfg.shelf_life.t_ref_celsius,
                    validation_status=app_cfg.shelf_life.validation_status,
                    food_category=payload.food_category,
                )
                curve.append({"t_amb_celsius": t_val, "rsl_hours": c_pt.rsl_hours})
        except InvalidInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

        return {
            "predicted_stage": point.predicted_stage,
            "rsl_base_hours": point.rsl_base_hours,
            "p_spoil": point.p_spoil,
            "t_amb_celsius": point.t_amb_celsius,
            "temperature_factor": point.temperature_factor,
            "rsl_hours": point.rsl_hours,
            "rsl_days": point.rsl_days,
            "validation_status": point.validation_status,
            "assumptions": point.assumptions,
            "warnings": point.warnings,
            "rsl_curve": curve,
        }

    @app.get("/api/rsl/profiles")
    def get_rsl_profiles() -> dict[str, Any]:
        return {
            "profiles": list_food_rsl_profiles(),
            "validation_notice": (
                "Category profiles provide literature/domain heuristic starting baselines and "
                "require real longitudinal storage observations before calibration."
            ),
        }

    @app.get("/api/rsl/observations")
    def get_rsl_observations() -> dict[str, Any]:
        records = load_storage_observations(storage_observations_json)
        regressor = _safe_load_json(rsl_regressor_json)
        return {
            "records": records,
            "summary": summarize_storage_observations(records),
            "regressor": regressor,
        }

    @app.post("/api/rsl/observations")
    def create_rsl_observation(payload: StorageObservationRequest) -> dict[str, Any]:
        try:
            rec = record_storage_observation(
                specimen_id=payload.specimen_id,
                food_category=payload.food_category,
                predicted_stage=payload.predicted_stage,
                p_spoil=payload.p_spoil,
                storage_temp_celsius=payload.storage_temp_celsius,
                observed_remaining_hours=payload.observed_remaining_hours,
                endpoint_definition=payload.endpoint_definition,
                observer_id=payload.observer_id,
                notes=payload.notes,
                json_path=storage_observations_json,
                csv_path=storage_observations_csv,
            )
            records = load_storage_observations(storage_observations_json)
            return {
                "status": "ok",
                "record": rec,
                "summary": summarize_storage_observations(records),
            }
        except InvalidInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/rsl/train-regressor")
    def train_rsl_regressor_endpoint() -> dict[str, Any]:
        records = load_storage_observations(storage_observations_json)
        return train_and_evaluate_rsl_regressor(
            records=records,
            random_seed=app_cfg.project.seed,
            output_path=rsl_regressor_json,
        )

    @app.get("/api/evaluation")
    def evaluation_report() -> dict[str, Any]:
        if not eval_path.is_file():
            return {
                "available": False,
                "report": None,
                "message": (
                    "No evaluation report generated yet. Curate a dataset, train all three "
                    "backbones, and run scripts/evaluate_ensemble.py."
                ),
            }
        try:
            with eval_path.open("r", encoding="utf-8") as handle:
                report = json.load(handle)
        except Exception:
            logger.exception("Failed reading evaluation report")
            raise HTTPException(
                status_code=500,
                detail="Evaluation report could not be parsed.",
            ) from None
        return {
            "available": True,
            "report": report,
            "message": None,
        }

    @app.get("/api/evaluation/external")
    def external_evaluation_report() -> dict[str, Any]:
        ext_report = _safe_load_json(external_eval_path)
        if ext_report is None:
            return {
                "available": False,
                "report": None,
                "message": (
                    "No external evaluation report generated yet. Run scripts/evaluate_external.py "
                    "on an independent folder dataset or manifest CSV."
                ),
            }
        return {
            "available": True,
            "report": ext_report,
            "message": None,
        }

    @app.get("/api/evaluation/food-validator")
    def food_validator_evaluation_report() -> dict[str, Any]:
        fv_report = _safe_load_json(food_val_report_path)
        if fv_report is None:
            return {
                "available": False,
                "report": None,
                "message": "No food-vs-non-food evaluation report generated yet. Run scripts/train_food_validator.py.",
            }
        return {
            "available": True,
            "report": fv_report,
            "message": None,
        }

    def _safe_load_json(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    @app.get("/api/dataset-stats")
    def dataset_stats() -> dict[str, Any]:
        meta_path = Path(app_cfg.data.dataset_metadata_path)
        split_sum_path = Path(app_cfg.data.split_summary_path)
        meta = _safe_load_json(meta_path)
        split_summary = _safe_load_json(split_sum_path)
        if meta is None or split_summary is None:
            return {
                "available": False,
                "message": "Dataset metadata or split summary manifests have not been generated yet.",
            }

        audit = _safe_load_json(Path(app_cfg.project.output_dir) / "evaluation" / "ambiguity_audit.json")
        class_weight_comp = _safe_load_json(
            Path(app_cfg.project.output_dir) / "evaluation" / "class_weight_comparison.json"
        )
        ledger = load_manual_reviews(manual_reviews_json)
        queue_total = 0
        if review_queue_csv.is_file():
            try:
                queue_total = int(len(pd.read_csv(review_queue_csv)))
            except Exception:
                queue_total = 0
        reviewed_cnt = len(ledger)
        approved_cnt = sum(1 for v in ledger.values() if v.get("review_status") == "approved")
        corrected_cnt = sum(1 for v in ledger.values() if v.get("review_status") == "corrected")

        return {
            "available": True,
            "metadata": meta,
            "split_summary": split_summary,
            "review_stats": {
                "total_queue_candidates": queue_total,
                "reviewed_count": reviewed_cnt,
                "unreviewed_count": max(queue_total - reviewed_cnt, 0),
                "approved_count": approved_cnt,
                "corrected_count": corrected_cnt,
            },
            "ambiguity_audit": audit,
            "class_weight_comparison": class_weight_comp,
        }

    @app.get("/api/review-queue")
    def get_review_queue(
        status: str = Query("all"),
        reason: str = Query("all"),
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        q_path = review_queue_csv
        if not q_path.is_file():
            return {
                "available": False,
                "total": 0,
                "items": [],
                "message": "Manual review queue not generated yet. Run scripts/audit_ambiguity.py.",
            }
        q_df = pd.read_csv(q_path, keep_default_na=False)
        status_arg = status if isinstance(status, str) else "all"
        reason_arg = reason if isinstance(reason, str) else "all"
        limit_arg = limit if isinstance(limit, int) else 50
        offset_arg = offset if isinstance(offset, int) else 0

        if status_arg != "all":
            q_df = q_df[q_df["review_status"] == status_arg]
        if reason_arg != "all":
            q_df = q_df[q_df["priority_reasons"].astype(str).str.contains(reason_arg, regex=False)]

        total = int(len(q_df))
        page = q_df.iloc[offset_arg : offset_arg + limit_arg]
        items: list[dict[str, Any]] = []
        for _, row in page.iterrows():
            indiv = json.loads(row["individual_predictions_json"] or "{}")
            history = json.loads(row["correction_history_json"] or "[]")
            rev_lbl = str(row.get("reviewed_stage_label", "")).strip()
            items.append(
                {
                    "image_id": str(row["image_id"]),
                    "image_filename": Path(str(row["image_path"])).name,
                    "split": str(row["split"]),
                    "raw_label": str(row["raw_label"]),
                    "original_stage_label": int(row["original_stage_label"]),
                    "original_stage_name": str(row["original_stage_name"]),
                    "progression_score": float(row["progression_score"]),
                    "annotation_source": str(row["annotation_source"]),
                    "individual_predictions": indiv,
                    "ensemble_pred_stage": int(row["ensemble_pred_stage"]),
                    "ensemble_pred_label": str(row["ensemble_pred_label"]),
                    "equal_weight_pred_stage": int(row["equal_weight_pred_stage"]),
                    "top_confidence": float(row["top_confidence"]),
                    "fused_entropy_bits": float(row["fused_entropy_bits"]),
                    "normalized_uncertainty": float(row["normalized_uncertainty"]),
                    "model_disagreement": str(row["model_disagreement"]).lower() == "true",
                    "priority_reasons": [r for r in str(row["priority_reasons"]).split(";") if r],
                    "review_status": str(row["review_status"]),
                    "reviewed_stage_label": int(float(rev_lbl)) if rev_lbl else None,
                    "reviewed_stage_name": str(row.get("reviewed_stage_name", "")),
                    "reviewer_id": str(row.get("reviewer_id", "")),
                    "review_notes": str(row.get("review_notes", "")),
                    "reviewed_at_utc": str(row.get("reviewed_at_utc", "")),
                    "correction_history": history,
                }
            )
        return {"available": True, "total": total, "items": items, "message": None}

    @app.get("/api/review-queue/image/{image_id}")
    def get_review_queue_image(image_id: str) -> Response:
        splits_file = Path(app_cfg.data.splits_path)
        if not splits_file.is_file():
            raise HTTPException(status_code=404, detail="Dataset splits manifest is unavailable.")
        splits_df = pd.read_csv(splits_file)
        match = splits_df[splits_df["image_id"].astype(str) == str(image_id)]
        if match.empty:
            raise HTTPException(status_code=404, detail="Image ID not found in dataset manifest.")
        img_path = Path(str(match.iloc[0]["image_path"])).resolve()
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Image asset is unavailable on server.")
        return FileResponse(img_path)

    @app.post("/api/review-queue/review")
    def submit_manual_review(payload: ManualReviewRequest) -> dict[str, Any]:
        try:
            updated = record_manual_review(
                image_id=payload.image_id,
                reviewed_stage_label=payload.reviewed_stage_label,
                reviewer_id=payload.reviewer_id,
                review_notes=payload.review_notes,
                splits_path=app_cfg.data.splits_path,
                queue_csv=review_queue_csv,
                reviews_json=manual_reviews_json,
                reviews_csv=manual_reviews_csv,
            )
            return {
                "status": "ok",
                "record": {
                    "image_id": updated["image_id"],
                    "original_stage_label": updated["original_stage_label"],
                    "original_stage_name": updated["original_stage_name"],
                    "reviewed_stage_label": updated["reviewed_stage_label"],
                    "reviewed_stage_name": updated["reviewed_stage_name"],
                    "review_status": updated["review_status"],
                    "reviewer_id": updated["reviewer_id"],
                    "review_notes": updated["review_notes"],
                    "reviewed_at_utc": updated["reviewed_at_utc"],
                    "correction_history": updated["correction_history"],
                },
            }
        except InvalidInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except Exception:
            logger.exception("Failed saving manual review record")
            raise HTTPException(status_code=500, detail="Failed saving manual review record.") from None

    @app.get("/api/review-queue/export")
    def export_manual_review_audit(format: str = Query("json")) -> Response:
        fmt = (format if isinstance(format, str) else "json").lower()
        ledger = load_manual_reviews(manual_reviews_json)
        if fmt == "csv":
            buf = io.StringIO()
            fieldnames = [
                "image_id",
                "raw_label",
                "original_stage_label",
                "original_stage_name",
                "reviewed_stage_label",
                "reviewed_stage_name",
                "review_status",
                "reviewer_id",
                "review_notes",
                "reviewed_at_utc",
                "correction_history_json",
            ]
            writer = csv.DictWriter(buf, fieldnames=fieldnames)
            writer.writeheader()
            for img_id in sorted(ledger.keys()):
                rec = ledger[img_id]
                writer.writerow(
                    {
                        "image_id": img_id,
                        "raw_label": rec.get("raw_label", ""),
                        "original_stage_label": rec.get("original_stage_label"),
                        "original_stage_name": rec.get("original_stage_name", ""),
                        "reviewed_stage_label": rec.get("reviewed_stage_label"),
                        "reviewed_stage_name": rec.get("reviewed_stage_name", ""),
                        "review_status": rec.get("review_status", ""),
                        "reviewer_id": rec.get("reviewer_id", ""),
                        "review_notes": rec.get("review_notes", ""),
                        "reviewed_at_utc": rec.get("reviewed_at_utc", ""),
                        "correction_history_json": json.dumps(rec.get("correction_history", [])),
                    }
                )
            return Response(
                content=buf.getvalue(),
                media_type="text/csv",
                headers={"Content-Disposition": "attachment; filename=manual_review_audit.csv"},
            )
        return Response(
            content=json.dumps({"records": list(ledger.values())}, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=manual_review_audit.json"},
        )

    @app.get("/api/localization/annotations")
    def get_localization_annotations() -> dict[str, Any]:
        store = load_defect_annotations(defect_annotations_json)
        sanitized = [
            {k: v for k, v in rec.items() if k != "image_path"}
            for rec in store.values()
        ]
        return {"count": len(sanitized), "annotations": sanitized}

    @app.post("/api/localization/annotations")
    def create_localization_annotation(payload: DefectAnnotationRequest) -> dict[str, Any]:
        try:
            saved = save_defect_annotation(
                sample_id=payload.sample_id,
                boxes=payload.boxes,
                normalized=payload.normalized,
                food_category=payload.food_category,
                annotator_id=payload.annotator_id,
                notes=payload.notes,
                annotations_path=defect_annotations_json,
            )
            return {
                "status": "ok",
                "annotation": {k: v for k, v in saved.items() if k != "image_path"},
            }
        except InvalidInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/localization/evaluate")
    def evaluate_localization_endpoint(
        file: UploadFile = File(...),
        boxes_json: str = Form(...),
        normalized: bool = Form(True),
        threshold: float = Form(0.5),
        sample_id: str | None = Form(None),
        food_category: str = Form("generic"),
        save_annotation: bool = Form(False),
    ) -> dict[str, Any]:
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail="Trained model checkpoints or untrained demo mode required for Grad-CAM++ localization.",
            )
        rgb_pil, _, safe_name = _decode_and_validate_upload(file)
        resolved_norm = normalized if isinstance(normalized, bool) else True
        resolved_thresh = threshold if isinstance(threshold, (int, float)) and not isinstance(threshold, bool) else 0.5
        resolved_sample_id = (
            sample_id
            if isinstance(sample_id, str) and sample_id.strip()
            else Path(safe_name).stem
        )
        resolved_cat = food_category if isinstance(food_category, str) else "generic"
        resolved_save = save_annotation if isinstance(save_annotation, bool) else False

        try:
            boxes = json.loads(boxes_json)
            if not isinstance(boxes, list):
                raise InvalidInputError("boxes_json must decode to a JSON array of [x1, y1, x2, y2] boxes.")
            gt_mask = boxes_to_binary_mask(
                boxes=boxes,
                height=app_cfg.data.image_size,
                width=app_cfg.data.image_size,
                normalized=resolved_norm,
            )
            loc_res = evaluate_gradcam_localization_on_sample(
                models=predictor.models,
                ensemble=predictor.ensemble,
                cfg=app_cfg,
                rgb_image=rgb_pil,
                gt_mask=gt_mask,
                temperatures=predictor.temperatures if predictor.calibrated else None,
                threshold=float(resolved_thresh),
            )
            if resolved_save:
                save_defect_annotation(
                    sample_id=resolved_sample_id,
                    boxes=boxes,
                    normalized=resolved_norm,
                    food_category=resolved_cat,
                    annotations_path=defect_annotations_json,
                )
            return {
                "filename": safe_name,
                "saved_annotation": resolved_save,
                **loc_res,
            }
        except json.JSONDecodeError:
            raise HTTPException(status_code=422, detail="boxes_json is not valid JSON.") from None
        except InvalidInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.get("/api/chat/status")
    def chat_status() -> dict[str, Any]:
        """Inspect local Ollama availability without altering core CNN predictions."""
        cfg = GroundedAssistantConfig()
        ollama = check_ollama_health(base_url=cfg.base_url, timeout=1.0)
        pulled = ollama.get("models") or []
        effective_model = (
            cfg.model_name
            if (not pulled or cfg.model_name in pulled)
            else str(pulled[0])
        )
        return {
            "ollama": ollama,
            "default_model": effective_model,
            "fallback_mode": "deterministic_grounded_fallback",
        }

    @app.post("/api/chat")
    def chat_assistant(request: ChatAssistantRequest) -> dict[str, Any]:
        """Answer user questions grounded strictly on backend CNN/RSL outputs."""
        cfg = GroundedAssistantConfig(
            enabled=bool(request.use_ollama),
            model_name=request.model_name or GroundedAssistantConfig.model_name,
        )
        try:
            return answer_grounded_question(
                user_question=request.question,
                prediction_payload=request.prediction_payload,
                history=request.history,
                cfg=cfg,
                try_ollama=bool(request.use_ollama),
            )
        except InvalidInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    return app
