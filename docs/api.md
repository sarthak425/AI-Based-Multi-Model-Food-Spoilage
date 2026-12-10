# FastAPI Inference & Evaluation API Reference

Software-only RGB image classification API serving the multi-CNN ensemble (`EfficientNetB0`, `MobileNetV2`, `DenseNet121`), Grad-CAM++ localization, and optional manual-temperature Q10 shelf-life estimation.

Base URL (local dev): `http://127.0.0.1:8000` (proxied at `/api` from Vite on `http://localhost:5173`).

---

## 1. `GET /api/health`

Reports server readiness, software-only scope, checkpoint availability (without exposing local disk paths), canonical four-stage class order, and calibration status.

**Response `200 OK` (excerpt):**
```json
{
  "status": "ok",
  "scope": "software_only_rgb_vision",
  "models_loaded": true,
  "models_trained": true,
  "calibrated": true,
  "model_mode": "trained_checkpoints",
  "device": "cuda",
  "rsl_validation_status": "heuristic_unvalidated"
}
```

---

## 2. `POST /api/predict`

Classifies an uploaded or webcam-captured RGB image (`multipart/form-data`).

**Form Fields:**
- `file` (required): JPEG, PNG, WEBP, or BMP image (`<= 20 MB`, dimensions `16×16` to `8192×8192`).
- `t_amb` (optional `float`): Manual ambient storage temperature in `°C`. **Omit for pure visual classification without shelf-life calculation.**
- `explain` (optional `bool`, default `true`): Whether to generate Grad-CAM++ overlays.

**Example `curl` (visual classification only):**
```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -F "file=@sample.png" \
  -F "explain=true"
```

**Example `curl` (with manual storage temperature `20.0 °C`):**
```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -F "file=@sample.png" \
  -F "t_amb=20.0" \
  -F "explain=true"
```

**Error Codes:**
- `400` — Empty or corrupted image file.
- `413` — File exceeds 20 MB.
- `415` — Unsupported non-image MIME type or image format.
- `422` — Invalid image dimensions (`<16 px` or `>8192 px`) or invalid `t_amb` (`< -273.15 °C`, `NaN`).
- `503` — Checkpoints not found and server not started with `--allow-untrained-demo`.

---

## 3. `POST /api/rsl/simulate`

Recomputes the exact $Q_{10}$ shelf-life curve for a given `[p0, p1, p2, p3]` probability vector across ambient temperatures without re-uploading an image.

**Request JSON:**
```json
{
  "fused_probs": [0.85, 0.10, 0.03, 0.02],
  "t_amb_celsius": 22.0
}
```

---

## 4. `GET /api/evaluation`

Returns the persisted test-partition evaluation report (`available: true`) or `available: false` when `evaluation_report.json` has not been generated yet.
