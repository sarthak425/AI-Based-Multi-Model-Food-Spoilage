"""Tests for the FastAPI backend serving the React Spoilage UI and Credits page."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi import HTTPException
from PIL import Image
from starlette.datastructures import UploadFile

from food_spoilage.api.server import RSLSimulateRequest, create_app
from food_spoilage.config import AppConfig
from food_spoilage.models.registry import build_backbone, save_checkpoint


def _png_upload(filename: str = "sample.png", color: tuple[int, int, int] = (40, 180, 90)) -> UploadFile:
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return UploadFile(filename=filename, file=buf)


def _route_map(app: Any) -> dict[str, Callable[..., Any]]:
    return {
        route.path: route.endpoint
        for route in app.routes
        if hasattr(route, "endpoint") and getattr(route, "path", "").startswith("/api/")
    }


def test_api_blocks_predict_without_checkpoints_when_demo_disabled(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.project.output_dir = str(tmp_path / "outputs")
    app = create_app(cfg=cfg, allow_untrained_demo=False)
    routes = _route_map(app)

    assert set(routes.keys()) == {
        "/api/health",
        "/api/predict",
        "/api/rsl/simulate",
        "/api/evaluation",
    }

    health = routes["/api/health"]()
    assert health["models_loaded"] is False
    assert health["models_trained"] is False
    assert health["model_mode"] == "not_loaded"

    with pytest.raises(HTTPException) as exc_info:
        routes["/api/predict"](file=_png_upload(), t_amb=4.0, explain=True)
    assert exc_info.value.status_code == 503

    ev = routes["/api/evaluation"]()
    assert ev["available"] is False


def test_api_untrained_demo_predict_and_rsl_simulate(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.project.output_dir = str(tmp_path / "outputs")
    app = create_app(cfg=cfg, allow_untrained_demo=True)
    routes = _route_map(app)

    health = routes["/api/health"]()
    assert health["models_loaded"] is True
    assert health["models_trained"] is False
    assert health["model_mode"] == "untrained_demo"

    data = routes["/api/predict"](file=_png_upload(), t_amb=14.0, explain=True)
    assert data["models_trained"] is False
    assert data["warning_banner"] is not None
    assert 0 <= data["predicted_stage"] <= 3
    assert len(data["rsl_curve"]) > 0

    input_url = data["visualizations"]["input_rgb"]
    assert input_url.startswith("data:image/png;base64,")
    decoded = base64.b64decode(input_url.split(",", 1)[1])
    assert Image.open(io.BytesIO(decoded)).size == (224, 224)

    assert data["visualizations"]["ensemble_overlay"].startswith("data:image/png;base64,")
    assert set(data["visualizations"]["overlays_by_model"].keys()) == set(cfg.models.backbones)

    bad_upload = UploadFile(filename="bad.txt", file=io.BytesIO(b"not an image"))
    with pytest.raises(HTTPException) as bad_exc:
        routes["/api/predict"](file=bad_upload, t_amb=4.0, explain=False)
    assert bad_exc.value.status_code == 400

    sim = routes["/api/rsl/simulate"](
        RSLSimulateRequest(fused_probs=[1.0, 0.0, 0.0, 0.0], t_amb_celsius=14.0)
    )
    assert math.isclose(sim["rsl_hours"], 80.0, rel_tol=1e-5)

    with pytest.raises(HTTPException) as invalid_rsl:
        routes["/api/rsl/simulate"](
            RSLSimulateRequest(fused_probs=[0.5, 0.5, 0.5, 0.0], t_amb_celsius=4.0)
        )
    assert invalid_rsl.value.status_code == 422


def test_api_loads_checkpoints_and_evaluation_report(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.project.output_dir = str(tmp_path / "outputs")

    ckpt_map: dict[str, Path] = {}
    for name in cfg.models.backbones:
        m = build_backbone(name, pretrained=False, dropout=0.35, num_classes=4)
        ckpt_map[name] = save_checkpoint(
            path=tmp_path / f"{name}.pt",
            model=m,
            epoch=1,
        )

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
    )
    routes = _route_map(app)

    health = routes["/api/health"]()
    assert health["models_loaded"] is True
    assert health["models_trained"] is True

    data = routes["/api/predict"](file=_png_upload(), t_amb=4.0, explain=False)
    assert data["models_trained"] is True
    assert data["warning_banner"] is None

    ev = routes["/api/evaluation"]()
    assert ev["available"] is True
