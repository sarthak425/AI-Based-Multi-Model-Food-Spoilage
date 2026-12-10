"""FastAPI application wrapping FoodSpoilagePredictor, Grad-CAM++, and RSL simulation.

Enforces scientific honesty:
- Uses trained checkpoints by default when available under `outputs/<backbone>/checkpoints/`.
- Never fabricates evaluation reports or pretends untrained weights are trained.
- Returns HTTP 503 on `/api/predict` if checkpoints are missing unless started explicitly
  with `allow_untrained_demo=True`, in which case responses include explicit warnings.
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
from food_spoilage.exceptions import InvalidInputError
from food_spoilage.inference.predictor import FoodSpoilagePredictor
from food_spoilage.models.backbones import BACKBONE_FEATURE_DIMS, count_parameters
from food_spoilage.models.registry import build_backbone
from food_spoilage.shelf_life.rsl import estimate_rsl_single
from food_spoilage.utils.device import get_environment_metadata, resolve_device

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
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


def create_app(
    cfg: AppConfig | None = None,
    checkpoint_paths: Mapping[str, str | Path] | None = None,
    allow_untrained_demo: bool = False,
    evaluation_report_path: str | Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI backend for the React frontend."""
    app_cfg = cfg or load_config()
    device = resolve_device(app_cfg.project.device)
    resolved_ckpts = {
        name: Path(p)
        for name, p in (checkpoint_paths or _default_checkpoint_paths(app_cfg)).items()
    }
    eval_path = Path(
        evaluation_report_path
        or Path(app_cfg.project.output_dir) / "evaluation" / "evaluation_report.json"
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
        predictor = FoodSpoilagePredictor.from_checkpoints(resolved_ckpts, cfg=app_cfg)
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
        version="0.1.0",
        description=(
            "Uncertainty-aware multi-CNN food spoilage classification, Grad-CAM++ localization, "
            "and Q10 shelf-life estimation API."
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
            "models_loaded": predictor is not None,
            "models_trained": models_trained,
            "model_mode": model_mode,
            "device": str(device),
            "checkpoints": {
                name: {
                    "path": str(resolved_ckpts.get(name, "")),
                    "exists": bool(name in resolved_ckpts and resolved_ckpts[name].is_file()),
                }
                for name in app_cfg.models.backbones
            },
            "backbones": backbone_specs,
            "environment": get_environment_metadata(device),
        }

    @app.post("/api/predict")
    def predict(
        file: UploadFile = File(...),
        t_amb: float = Form(4.0),
        explain: bool = Form(True),
    ) -> dict[str, Any]:
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Trained model checkpoints were not found. Train backbones with "
                    "`scripts/train_backbone.py` or restart the API with `--allow-untrained-demo` "
                    "for architecture/pipeline inspection only."
                ),
            )

        raw_bytes = file.file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 20 MB limit.")

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                rgb_pil = img.convert("RGB")
                rgb_pil.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

        try:
            preds, aligned_rgbs = predictor.predict_batch(
                sources=[rgb_pil],
                t_amb_celsius=t_amb,
                explain=explain,
            )
        except InvalidInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        pred = preds[0]
        aligned_rgb = aligned_rgbs[0]

        fused_vec = torch.tensor(
            list(pred.fused_probabilities.values()),
            dtype=torch.float32,
        )
        rsl_curve = []
        for temp_c in DEFAULT_CURVE_TEMPS:
            pt = estimate_rsl_single(
                fused_probs=fused_vec,
                t_amb_celsius=temp_c,
                predicted_stage=pred.predicted_stage,
                rsl_base_hours=app_cfg.shelf_life.rsl_base_hours,
                q10=app_cfg.shelf_life.q10,
                t_ref_celsius=app_cfg.shelf_life.t_ref_celsius,
            )
            rsl_curve.append({"t_amb_celsius": temp_c, "rsl_hours": pt.rsl_hours})

        overlays_b64 = (
            {k: _array_to_png_data_url(v) for k, v in pred.gradcam_overlays.items()}
            if explain
            else {}
        )
        ensemble_overlay_b64 = (
            _array_to_png_data_url(pred.ensemble_overlay)
            if (explain and pred.ensemble_overlay is not None)
            else None
        )

        response: dict[str, Any] = {
            **pred.to_summary_dict(),
            "filename": file.filename or "uploaded_image",
            "models_trained": models_trained,
            "model_mode": model_mode,
            "warning_banner": (
                None
                if models_trained
                else (
                    "UNWEIGHTED / UNTRAINED DEMO MODE: Outputs use randomly initialized "
                    "4-class heads for pipeline inspection only and do not reflect real spoilage accuracy."
                )
            ),
            "rsl_curve": rsl_curve,
            "visualizations": {
                "input_rgb": _array_to_png_data_url(aligned_rgb),
                "overlays_by_model": overlays_b64,
                "ensemble_overlay": ensemble_overlay_b64,
            },
        }
        return response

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
                )
                curve.append({"t_amb_celsius": t_val, "rsl_hours": c_pt.rsl_hours})
        except InvalidInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {
            "predicted_stage": point.predicted_stage,
            "rsl_base_hours": point.rsl_base_hours,
            "p_spoil": point.p_spoil,
            "t_amb_celsius": point.t_amb_celsius,
            "temperature_factor": point.temperature_factor,
            "rsl_hours": point.rsl_hours,
            "warnings": point.warnings,
            "rsl_curve": curve,
        }

    @app.get("/api/evaluation")
    def evaluation_report() -> dict[str, Any]:
        if not eval_path.is_file():
            return {
                "available": False,
                "report": None,
                "report_path": str(eval_path),
                "message": (
                    "No evaluation_report.json found yet. Prepare a dataset, train all three "
                    "backbones, and run scripts/evaluate_ensemble.py to populate real metrics."
                ),
            }
        with eval_path.open("r", encoding="utf-8") as handle:
            report = json.load(handle)
        return {
            "available": True,
            "report": report,
            "report_path": str(eval_path),
            "message": None,
        }

    return app
