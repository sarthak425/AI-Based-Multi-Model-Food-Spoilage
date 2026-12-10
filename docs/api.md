# FastAPI Inference & Evaluation API Reference (v0.2.0)

Software-only RGB image classification API serving the multi-CNN ensemble (`EfficientNetB0`, `MobileNetV2`, `DenseNet121`), Grad-CAM++ localization, optional manual-temperature Q10 shelf-life estimation, batch prediction, dataset statistics, and Stage 1 / Stage 2 manual review workflows.

Base URL (local dev): `http://127.0.0.1:8000` (proxied at `/api` from Vite on `http://localhost:5173`).

---

## 1. `GET /api/health`

Reports server readiness, software-only scope, checkpoint availability (without exposing local disk paths), canonical four-stage class order, and calibration status.

**Response `200 OK` (excerpt):**
```json
{
  "status": "ok",
  "version": "0.2.0",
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
- `file` (required): JPEG, PNG, WEBP, BMP, or TIFF image (`<= 20 MB`, dimensions `16×16` to `8192×8192`).
- `t_amb` (optional `float`): Manual ambient storage temperature in `°C`. **Omit for pure visual classification without shelf-life calculation.**
- `explain` (optional `bool`, default `true`): Whether to generate Grad-CAM++ overlays and colormap heatmaps.
- `faithfulness` (optional `bool`, default `false`): Whether to compute progressive Deletion and Insertion AUC curves for the dynamic ensemble heatmap (`8` masking steps).

**Response Highlights:**
- Individual model predictions, probabilities, confidences, entropies, and dynamic weights (`W_i`).
- Ensemble dynamic prediction alongside `equal_weight_prediction` and `ensemble_comparison` (`methods_agree`, `disagreement_count`, etc.).
- Separate confidence (`top_confidence`), Shannon entropy (`fused_entropy_bits`), normalized uncertainty (`normalized_uncertainty`), `review_required`, and explicit `confidence_note` stating confidence is not food-safety probability.
- Non-blocking `image_quality` diagnostics (`low_resolution`, `blurry_image`, `dark_image`, `overexposed_image`) computed without modifying pixels.
- Optional `rsl_hours`, `rsl_days`, `rsl_curve`, and `rsl_assumptions` explicitly badged `HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED`.
- `visualizations` (`input_rgb`, `overlays_by_model`, `raw_heatmaps_by_model`, `ensemble_overlay`, `ensemble_raw_heatmap`) and `heatmap_legend`.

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

## 3. `POST /api/predict/batch`

Processes multiple uploaded RGB images (`multipart/form-data`, up to `50` files per request) sequentially with strict per-file error isolation so invalid/corrupted files record `"status": "error"` without aborting valid images.

**Form Fields:**
- `files` (required `list[UploadFile]`): Up to `50` images.
- `t_amb` (optional `float`): Shared manual ambient temperature in `°C` (`null` disables RSL).
- `explain` (optional `bool`, default `false`): Whether to include Grad-CAM++ overlays per item.

**Response:** Returns `models_trained`, `model_mode`, `batch_summary` (`total_files`, `succeeded`, `failed`, `review_required_count`, `stage_distribution`, `mean_confidence`, `mean_entropy_bits`), and per-file `results`.

---

## 4. `POST /api/rsl/simulate`

Recomputes the exact $Q_{10}$ shelf-life curve for a given `[p0, p1, p2, p3]` probability vector across ambient temperatures without re-uploading an image. Returns `rsl_hours`, `rsl_days`, `validation_status`, `assumptions`, `warnings`, and `rsl_curve`.

**Request JSON:**
```json
{
  "fused_probs": [0.85, 0.10, 0.03, 0.02],
  "t_amb_celsius": 22.0
}
```

---

## 5. `GET /api/evaluation`

Returns the persisted held-out test evaluation report (`available: true`) or `available: false` when `evaluation_report.json` has not been generated yet. Includes per-backbone & ensemble metrics, calibration metrics (`ECE`, `Brier`, `NLL`), equal-vs-dynamic comparison, robustness stress tests, CPU vs CUDA latency, and Grad-CAM++ faithfulness summaries.

---

## 6. `GET /api/dataset-stats`

Aggregates genuine dataset provenance and split counts from `data/manifests/dataset_metadata.json` and `split_summary.json`, plus live manual review progress (`total_queue_candidates`, `reviewed_count`, `unreviewed_count`, `approved_count`, `corrected_count`), `ambiguity_audit.json`, and `class_weight_comparison.json`.

---

## 7. Stage 1 / Stage 2 Manual Review Queue Endpoints

- `GET /api/review-queue?status=all&reason=all&limit=50&offset=0`: Lists ambiguous/disagreed Stage 1 and Stage 2 queue candidates from `data/manifests/manual_review_queue.csv`.
- `GET /api/review-queue/image/{image_id}`: Streams the image asset by ID without exposing local disk paths.
- `POST /api/review-queue/review`: Accepts JSON `{ "image_id", "reviewed_stage_label", "reviewer_id", "review_notes" }` (`0..3`), appending audit history non-destructively to `data/manifests/manual_reviews.json` and `.csv` while leaving `splits.csv` untouched.
- `GET /api/review-queue/export?format=json|csv`: Downloads the manual review audit ledger as `manual_review_audit.json` or `manual_review_audit.csv`.
