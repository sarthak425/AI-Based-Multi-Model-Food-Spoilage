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
  "food_validator_loaded": true,
  "food_validator_mode": "active_mobilenet_v3_small_gate",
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
- `mc_samples` (optional `int`, default `0`): When `>= 2` (up to `50`), performs Monte Carlo Dropout forward passes (BatchNorm frozen in `eval()`) to populate `mc_dropout` (`epistemic_mutual_information_bits`, `aleatoric_expected_entropy_bits`, `mean_prob_std`).
- `food_category` (optional `str`, default `"generic"`): Heuristic category baseline (`generic`, `strawberry`, `leafy_greens`, `banana`, `tomato`, `cucumber`, `bell_pepper`, `apple`, `citrus`, `potato`).

**Response Highlights:**
- **Pre-Stage Food Image Validation Gate (`food_validation`, `food_accepted`, `validation_status`):** Runs `MobileNetV3-Small` + temperature calibration (`T=1.3239`) + 24-prototype embedding OOD check **before** the 3-CNN freshness models:
  - `validation_status: "accepted"` (`food_accepted: true`): Proceeds to EfficientNetB0 + MobileNetV2 + DenseNet121 freshness classification, Grad-CAM++, and optional RSL.
  - `validation_status: "rejected"` (`food_accepted: false`): Stops immediately before freshness models (`predicted_stage: null`, `predicted_label: null`, `rsl_hours: null`, `gradcam_status: "skipped_food_gate"`) and returns `"Invalid image. Please upload or capture an image containing food."` plus rejection reason.
  - `validation_status: "uncertain"` (`food_accepted: false`): Stops before freshness models on borderline/OOD inputs and requests a clearer food image or manual review.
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
- `food_category` (optional `str`, default `"generic"`): Shared heuristic food-category profile when `t_amb` is set.

**Response:** Returns `models_trained`, `model_mode`, `batch_summary` (`total_files`, `succeeded`, `rejected_non_food_count`, `uncertain_count`, `failed`, `review_required_count`, `stage_distribution`, `mean_confidence`, `mean_entropy_bits`), and per-file `results` (rejected/uncertain rows return `status: "rejected" | "uncertain"` with `predicted_stage: null` and are excluded from `stage_distribution`).

---

## 4. `POST /api/rsl/simulate`

Recomputes the exact $Q_{10}$ shelf-life curve for a given `[p0, p1, p2, p3]` probability vector across ambient temperatures without re-uploading an image. Returns `rsl_hours`, `rsl_days`, `validation_status`, `assumptions`, `warnings`, and `rsl_curve`.

**Request JSON:**
```json
{
  "fused_probs": [0.85, 0.10, 0.03, 0.02],
  "t_amb_celsius": 22.0,
  "food_category": "generic"
}
```

### Extended Food-Category & Storage Observation Endpoints
- `GET /api/rsl/profiles`: Lists configurable food-specific $Q_{10}$ heuristic starting profiles (`heuristic_category_prior` unless validated).
- `GET /api/rsl/observations`: Returns logged longitudinal storage observations (`storage_observations.json`) plus honest `MAE` / `RMSE` metrics vs. observed hours and regressor state.
- `POST /api/rsl/observations`: Validates and appends a real longitudinal storage endpoint observation (`specimen_id`, `food_category`, `predicted_stage`, `p_spoil`, `storage_temp_celsius`, `observed_remaining_hours`, `endpoint_definition`).
- `POST /api/rsl/train-regressor`: Trains & 5-fold cross-validates an empirical Ridge regression calibrator (`MAE`, `RMSE`, `R²`) **only** when `>= 15` real observed records exist (`trained: false` otherwise).

---

## 5. `GET /api/evaluation` & `GET /api/evaluation/external`

`GET /api/evaluation` returns the persisted held-out test evaluation report (`available: true`) including `weighted_f1`, calibration metrics (`ECE`, `Brier`, `NLL`), equal-vs-dynamic McNemar exact p-value, MC Dropout decomposition, OOD separation AUROCs (`Fused Entropy`, `Free Energy`, `MC MI`), perturbation robustness, CPU/CUDA latency + memory usage (`MB`), and Grad-CAM++ faithfulness curves.

`GET /api/evaluation/external` returns isolated cross-dataset evaluation (`outputs/evaluation/external/external_evaluation_report.json`) when generated via `scripts/evaluate_external.py`.

`GET /api/evaluation/food-validator` returns held-out multi-domain Food vs. Non-Food Gate precision, recall, F1-score, ROC-AUC, and per-domain False Acceptance Rate (`outputs/food_validator/food_validator_evaluation.json`).

---

## 6. `GET /api/dataset-stats`

Aggregates genuine dataset provenance and split counts from `data/manifests/dataset_metadata.json` and `split_summary.json`, plus live manual review progress (`total_queue_candidates`, `reviewed_count`, `unreviewed_count`, `approved_count`, `corrected_count`), `ambiguity_audit.json`, and `class_weight_comparison.json`.

---

## 7. Stage 1 / Stage 2 Manual Review Queue Endpoints

- `GET /api/review-queue?status=all&reason=all&limit=50&offset=0`: Lists ambiguous/disagreed Stage 1 and Stage 2 queue candidates from `data/manifests/manual_review_queue.csv`.
- `GET /api/review-queue/image/{image_id}`: Streams the image asset by ID without exposing local disk paths.
- `POST /api/review-queue/review`: Accepts JSON `{ "image_id", "reviewed_stage_label", "reviewer_id", "review_notes" }` (`0..3`), appending audit history non-destructively to `data/manifests/manual_reviews.json` and `.csv` while leaving `splits.csv` untouched.
- `GET /api/review-queue/export?format=json|csv`: Downloads the manual review audit ledger as `manual_review_audit.json` or `manual_review_audit.csv`.

---

## 8. Defect Localization Annotation & IoU / Dice Evaluation Endpoints

- `GET /api/localization/annotations`: Lists saved manual bounding-box defect annotations (`data/manifests/defect_annotations.json`).
- `POST /api/localization/annotations`: Saves validated normalized/pixel defect bounding boxes (`DefectAnnotationRequest`).
- `POST /api/localization/evaluate`: Evaluates uploaded image + `boxes_json` (`[[x1, y1, x2, y2]]`) against per-backbone and dynamic-ensemble Grad-CAM++ maps, returning `IoU`, `Dice`, `Pointing Game Hit`, `Energy Inside Mask Ratio`, multi-threshold sweep (`0.3..0.7`), and explicit non-segmentation disclaimer.

---

## 9. Grounded AI Explanation Chatbot Endpoints (`Phase 8`)

- `GET /api/chat/status`: Checks whether a local Ollama daemon (`http://127.0.0.1:11434/api/tags`) is reachable, lists available pulled models, and reports the active default model (`llama3.1:8b` or first available pulled model) plus `fallback_mode: "deterministic_grounded_fallback"`.
- `POST /api/chat`: Accepts `ChatAssistantRequest` (`question`, optional `prediction_payload`, `history`, `model_name`, `use_ollama`). Extracts verified backend numeric fields and limitations (`extract_grounded_facts`), queries local Ollama at low temperature (`0.1`) when reachable, or falls back deterministically to `build_deterministic_grounded_reply` so no predictions, probabilities, or unsafe guarantees are ever invented. Returns HTTP `422` if `question` is empty/whitespace.
