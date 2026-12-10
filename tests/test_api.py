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
from starlette.datastructures import Headers, UploadFile

from food_spoilage.api.server import RSLSimulateRequest, create_app
from food_spoilage.config import AppConfig
from food_spoilage.constants import STAGE_NAMES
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


def test_api_blocks_predict_without_checkpoints_and_hides_paths(tmp_path: Path) -> None:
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
    app = create_app(cfg=cfg, allow_untrained_demo=True)
    routes = _route_map(app)

    # Pure visual classification without manual temperature (t_amb=None)
    no_temp = routes["/api/predict"](
        file=_png_upload(filename="C:\\Users\\fake\\secret\\apple.png"),
        t_amb=None,
        explain=True,
    )
    assert no_temp["filename"] == "apple.png"  # stripped client directory components
    assert no_temp["rsl_hours"] is None
    assert no_temp["t_amb_celsius"] is None
    assert no_temp["rsl_curve"] == []
    assert "review_required" in no_temp
    assert no_temp["gradcam_status"] == "ok"
    assert no_temp["visualizations"]["ensemble_overlay"].startswith("data:image/png;base64,")

    # With manual temperature entry
    with_temp = routes["/api/predict"](file=_png_upload(), t_amb=14.0, explain=True)
    assert with_temp["rsl_hours"] is not None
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

    # RSL simulation endpoint
    sim = routes["/api/rsl/simulate"](
        RSLSimulateRequest(fused_probs=[1.0, 0.0, 0.0, 0.0], t_amb_celsius=14.0)
    )
    assert math.isclose(sim["rsl_hours"], 80.0, rel_tol=1e-5)
    assert sim["validation_status"] == "heuristic_unvalidated"


def test_api_loads_checkpoints_and_calibration_and_evaluation(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.project.device = "cpu"
    cfg.project.output_dir = str(tmp_path / "outputs")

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
