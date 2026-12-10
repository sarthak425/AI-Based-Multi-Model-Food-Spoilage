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
import io
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from food_spoilage.config import AppConfig, load_config
from food_spoilage.datasets.labeling import get_class_metadata
from food_spoilage.exceptions import InvalidInputError
from food_spoilage.inference.predictor import FoodSpoilagePredictor
from food_spoilage.models.backbones import BACKBONE_FEATURE_DIMS, count_parameters
from food_spoilage.models.registry import build_backbone
from food_spoilage.shelf_life.rsl import estimate_rsl_single
from food_spoilage.utils.device import resolve_device
from food_spoilage.utils.logging import get_logger

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MIN_IMAGE_DIM = 16
MAX_IMAGE_DIM = 8192
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}
DEFAULT_CURVE_TEMPS = [-5.0, 0.0, 4.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]


class RSLSimulateRequest(BaseModel):
    """Request payload for exact Q10 RSL curve simulation."""

    fused_probs: list[float] = Field(..., min_length=4, max_length=4)
    t_amb_celsius: float = 4.0
    temperatures: list[float] = Field(default_factory=lambda: list(DEFAULT_CURVE_TEMPS))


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
    resolved_temps = temperatures or _load_calibration_temperatures(app_cfg)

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
        )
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
        predictor = FoodSpoilagePredictor(models=demo_models, cfg=app_cfg)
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
            "rsl_validation_status": app_cfg.shelf_life.validation_status,
        }

    @app.post("/api/predict")
    def predict(
        file: UploadFile = File(...),
        t_amb: float | None = Form(None),
        explain: bool = Form(True),
    ) -> dict[str, Any]:
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Trained model checkpoints are not available on the server. Train models first "
                    "or start the API in untrained demo mode for pipeline inspection."
                ),
            )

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

        try:
            preds, aligned_rgbs = predictor.predict_batch(
                sources=[rgb_pil],
                t_amb_celsius=t_amb,
                explain=explain,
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

        pred = preds[0]
        aligned_rgb = aligned_rgbs[0]

        rsl_curve: list[dict[str, float]] = []
        if t_amb is not None:
            fused_vec = torch.tensor(list(pred.fused_probabilities.values()), dtype=torch.float32)
            for temp_c in DEFAULT_CURVE_TEMPS:
                pt = estimate_rsl_single(
                    fused_probs=fused_vec,
                    t_amb_celsius=temp_c,
                    predicted_stage=pred.predicted_stage,
                    rsl_base_hours=app_cfg.shelf_life.rsl_base_hours,
                    q10=app_cfg.shelf_life.q10,
                    t_ref_celsius=app_cfg.shelf_life.t_ref_celsius,
                    validation_status=app_cfg.shelf_life.validation_status,
                )
                rsl_curve.append({"t_amb_celsius": temp_c, "rsl_hours": pt.rsl_hours})

        overlays_b64 = (
            {k: _array_to_png_data_url(v) for k, v in pred.gradcam_overlays.items()}
            if (explain and pred.gradcam_status == "ok")
            else {}
        )
        ensemble_overlay_b64 = (
            _array_to_png_data_url(pred.ensemble_overlay)
            if (explain and pred.gradcam_status == "ok" and pred.ensemble_overlay is not None)
            else None
        )

        # Do not expose full client paths; strip directory components
        safe_name = Path(file.filename or "captured_image.png").name
        return {
            **pred.to_summary_dict(),
            "filename": safe_name,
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
                "ensemble_overlay": ensemble_overlay_b64,
            },
        }

    @app.post("/api/rsl/simulate")
    def simulate_rsl(payload: RSLSimulateRequest) -> dict[str, Any]:
        try:
            probs_t = torch.tensor(payload.fused_probs, dtype=torch.float32)
            point = estimate_rsl_single(
                fused_probs=probs_t,
                t_amb_celsius=payload.t_amb_celsius,
                rsl_base_hours=app_cfg.shelf_life.rsl_base_hours,
                q10=app_cfg.shelf_life.q10,
                t_ref_celsius=app_cfg.shelf_life.t_ref_celsius,
                validation_status=app_cfg.shelf_life.validation_status,
            )
            curve = []
            for t_val in payload.temperatures:
                c_pt = estimate_rsl_single(
                    fused_probs=probs_t,
                    t_amb_celsius=t_val,
                    predicted_stage=point.predicted_stage,
                    rsl_base_hours=app_cfg.shelf_life.rsl_base_hours,
                    q10=app_cfg.shelf_life.q10,
                    t_ref_celsius=app_cfg.shelf_life.t_ref_celsius,
                    validation_status=app_cfg.shelf_life.validation_status,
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
            "validation_status": point.validation_status,
            "assumptions": point.assumptions,
            "warnings": point.warnings,
            "rsl_curve": curve,
        }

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

    return app
