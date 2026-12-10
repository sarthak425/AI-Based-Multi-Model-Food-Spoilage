# AI-Based Multi-Model Food Spoilage Detection (`v0.2.0` — Software-Only)

**An Uncertainty-Aware Ensemble Framework with Explainable Localization and Heuristic Shelf-Life Estimation**

> [!IMPORTANT]
> **Software-Only Project Scope:** This application runs **purely in software** using RGB images from **webcam capture or image upload** plus **optional manual ambient temperature entry** for heuristic shelf-life estimation. There are **no physical sensors, ESP32, Raspberry Pi, IoT devices, or hardware actuators**.

> [!CAUTION]
> **Food-Safety Limitation:** Visual RGB appearance assessment **cannot detect microscopic pathogens** (*Salmonella*, *E. coli*, *Listeria*), invisible toxins, or internal contamination. Outputs are appearance-based decision-support estimates only — **never** a food-safety certificate or *"safe to eat"* guarantee.

---

## 1. Software-Only System Architecture

```text
[Webcam Capture or File Upload] (224x224 RGB, ImageNet Norm)
        │
        ├──► EfficientNetB0 (Dropout 0.35 → 4-stage logits)
        ├──► MobileNetV2    (Dropout 0.35 → 4-stage logits)
        └──► DenseNet121    (Dropout 0.35 → 4-stage logits)
                 │
                 ▼
     Validation Temperature Scaling (T_i fitted on val split)
                 │
                 ▼
     Softmax Probabilities P_i & Base-2 Shannon Entropy H(P_i)
                 │
                 ▼
     Dynamic Fusion (W_i ∝ 1 / (H(P_i) + 1e-6)) & Clipped Alternative
                 │
                 ▼
     Canonical Stage (0..3) + Uncertainty / Manual Review Flag
                 │
       ┌─────────┴─────────────────────────────┐
       ▼                                       ▼
Grad-CAM++ Attribution               [Optional Manual T_amb (°C)]
(7x7 non-inplace maps + W_i overlay)   Heuristic Q10 RSL Estimate (Hours)
```

See [docs/architecture_traceability.md](docs/architecture_traceability.md) and [docs/annotation_protocol.md](docs/annotation_protocol.md) for complete traceability and rubric definitions.

---

## 2. Project Status (`v0.2.0` — Verified Training, Calibration, Ambiguity Audit & Held-Out Evaluation)

- **Software & Data Curation Verified:**
  - Canonical four-stage constants shared across dataset curation, models, FastAPI (`/api/health`), and React UI (`src/food_spoilage/constants.py`).
  - Curated real dataset (`FruQ-DB`, `DOI: 10.5281/zenodo.7224690`, `CC BY 4.0`): `5,182` unique `224×224` PNGs (`465` exact SHA-256 duplicates removed, `1` non-image `.lnk` quarantined), partitioned into leakage-free grouped splits (`train = 3,441` / `14` clusters, `val = 868` / `2` unseen clusters, `test = 873` / `2` unseen clusters; `dHash <= 6`, `0` cross-split group/SHA-256/cluster overlap; `3.094×` class imbalance; `splits.csv` SHA-256 `4fa57e40...`).
  - Three pretrained CNN backbones (`EfficientNetB0`, `MobileNetV2`, `DenseNet121`) trained on CUDA (`NVIDIA GeForce GTX 1650`, `torch 2.6.0+cu124`, `AdamW lr=1e-4`, `CosineAnnealingLR T_max=50 / epochs=50`, `micro_batch_size=16`, `early_stopping_patience=12`).
- **Held-Out Baseline Evaluation (`N = 873` Unseen-Cluster Test Images, Seed `42`, Git `9f2ce07d`):**

| System | Accuracy | Macro Precision | Macro Recall | Macro F1 | OvR ROC-AUC | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `efficientnet_b0` | 0.6609 | 0.3511 | 0.4967 | 0.3923 | 0.7878 | 0.3649 | 0.6646 | 1.7996 |
| `mobilenet_v2` | 0.6667 | 0.3521 | 0.5000 | 0.3950 | 0.9066 | 0.3275 | 0.6549 | 2.4217 |
| `densenet121` | 0.6667 | 0.3521 | 0.5000 | 0.3950 | 0.8830 | 0.3016 | 0.6281 | 1.8741 |
| `equal_weight_ensemble` | 0.6667 | 0.3521 | 0.5000 | 0.3950 | 0.8185 | 0.3051 | 0.6388 | 1.9020 |
| `dynamic_entropy_ensemble` | 0.6667 | 0.3521 | 0.5000 | 0.3950 | 0.9012 | 0.3187 | 0.6402 | 2.0092 |
| `calibrated_dynamic_ensemble` | 0.6667 | 0.3521 | 0.5000 | 0.3950 | 0.8875 | 0.2295 | 0.5457 | 1.1255 |
| `calibrated_clipped_ensemble` | 0.6667 | 0.3521 | 0.5000 | 0.3950 | 0.8875 | 0.2195 | 0.5460 | 1.1356 |
| `equal_weight_calibrated` (cal fusion cmp) | 0.6667 | — | — | — | — | 0.1319 | 0.4880 | 0.9602 |

- **Class-Weighted Loss Experiment (`outputs/evaluation/class_weight_comparison.md`, Inverse-Frequency Weights `[0.5143, 1.5057, 1.4918, 0.4882]`):**
  - Retraining under balanced inverse-frequency CE raised calibrated dynamic-ensemble Accuracy (`0.6667 → 0.6942`), Macro-F1 (`0.3950 → 0.4818`), and reduced ECE (`0.2295 → 0.1962`), Brier (`0.5457 → 0.3593`), and NLL (`1.1255 → 0.6914`). `Stage 1 (Consume Soon)` F1 rose from `0.0000` to `0.1582` (`calibrated_dynamic_ensemble`) and `0.2882` (`mobilenet_v2`), outperforming weighted `equal_weight_ensemble` (`Accuracy 0.6781`, `Macro-F1 0.4771`, `ECE 0.2997`, `NLL 0.8424`). **Honest limitation:** `Stage 2 (Early Spoilage)` remained `0.0000` F1 under both loss modes, and unweighted individual accuracy was slightly higher for `efficientnet_b0` (`0.6609 vs 0.5624`) and `mobilenet_v2` (`0.6667 vs 0.6014`) on unseen clusters.
- **Empirical Diagnostics, Ambiguity Audit, Faithfulness & Runtime Latency (`outputs/evaluation/`):**
  - **Baseline Intermediate-Stage Collapse:** Baseline unweighted models cleanly separate `Fresh` (`Stage 0`, `201/201` recall) and `Spoiled` (`Stage 3`, `1.000` F1 except `0.9934` on EfficientNetB0), while `Stage 1 (n=145)` and `Stage 2 (n=146)` collapse to `Stage 0` (`0.0000` F1) because unseen test clusters shift appearance and `FruQ-DB` maps one native `Mild` label across Stages 1–2 (`OvR ROC-AUC` still reaches `0.9066` overall).
  - **Stage 1 / 2 Ambiguity Audit (`audit_ambiguity.py` across `1,741` val+test images):** Flagged `903` candidates for non-destructive human inspection (`502` Stage 1/2 images, `522` backbone disagreements = `29.98%`, `163` high-entropy = `9.36%`, `406` Stage 1/2 samples collapsed to Stage 0), persisted separately from `splits.csv` in `data/manifests/manual_review_queue.csv`.
  - **Calibration, Entropy & Abstention:** Validation temperature scaling (`T = 5.4023` EfficientNetB0, `4.3753` MobileNetV2, `1.2183` DenseNet121) improved ensemble calibration; predictive entropy correlates negatively with correctness (`Spearman ρ = -0.6761` uncalibrated MobileNetV2, `-0.5733` DenseNet121, `-0.5759` calibrated clipped ensemble); validation gating at `H ≤ 1.0 bits` reaches `100.0%` selective accuracy (`17.5%` coverage). Across `5/873` baseline test disagreements (`0.57%`), lowest-entropy wrong rate was `0.0%` and unweighted equal vs dynamic argmax agreement was `100.0%`.
  - **Robustness, OOD, Grad-CAM++, & Runtime Latency:** Bright glare drops accuracy from `0.6667` to `0.5578` (`manual_review_rate 15.5% → 27.9%`); `25%` occlusion increases review rate to `36.9%`; synthetic non-food OOD probes trigger a `68.75%` manual-review rejection rate (`mean_entropy = 1.5589 bits`). Across `6` verified diagnostic samples, ensemble Grad-CAM++ Deletion/Insertion AUCs measured `0.8185` / `0.9275` (`0.9562–0.9872` single-backbone Insertion AUC). Batch=1 latency (`no Grad-CAM++` / `with Grad-CAM++`): CUDA mean `53.39 ms / 136.87 ms` (`GTX 1650`), CPU mean `134.57 ms / 301.21 ms`.
  - **Heuristic RSL Status:** No observed commodity time-to-spoilage ground truth exists in `FruQ-DB`; RSL remains explicitly marked `HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED`.

---

## 3. Environment Setup (Windows & Linux)

Requires **Python 3.11 or 3.12** (tested on Python 3.12.4) and **Node.js 18+** (tested on v24.13.0) for the React UI.

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

### GPU Acceleration (Optional — NVIDIA CUDA)
If `torch.cuda.is_available()` is `False` on an NVIDIA GPU machine, install a CUDA PyTorch wheel:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
The runtime automatically chooses `cuda` when available (`project.device: "auto"`) and falls back cleanly to `cpu` otherwise.

---

## 4. Dataset Acquisition & Leakage-Free Splits

### Curated Benchmark (`FruQ-DB`)
- **Dataset:** *Fruit Quality Datasets (`FruQ-DB`)* — 11 produce varieties (`5,647` raw `224×224` PNG frames extracted from time-lapse sequences).
- **DOI / URL:** `10.5281/zenodo.7224690` (`https://zenodo.org/records/7224690`)
- **License:** `CC BY 4.0`
- **Curation & 4-Stage Reconciliation:** See [docs/annotation_protocol.md](docs/annotation_protocol.md). Run:
```powershell
.\.venv\Scripts\python.exe scripts\curate_fruq_db.py --config configs\default.yaml --fruq-dir data\raw\fruq_db\extracted --hamming-threshold 6
```
Produces:
- `data/manifests/master_manifest.csv`
- `data/manifests/splits.csv` (grouped atomic `70/15/15` target splits keyed by `dHash <= 6` visual sequence clusters)
- `data/manifests/split_summary.json` & `data/manifests/dataset_metadata.json`

### Custom Folder Datasets
For any folder dataset organized as `stage_0/`..`stage_3/` (or `<food_category>/stage_0/`..`stage_3/`):
```powershell
.\.venv\Scripts\python.exe scripts\prepare_data.py --config configs\default.yaml --raw-dir data\raw\my_dataset
```

---

## 5. Training, Calibration, Evaluation & Reproducibility

### Step 1 — Train All Three Backbones (`epochs = 50`, `T_max = 50`)
```powershell
.\.venv\Scripts\python.exe scripts\train_backbone.py --config configs\default.yaml --splits data\manifests\splits.csv --backbone all
```
Expected checkpoints saved automatically under:
- `outputs/efficientnet_b0/checkpoints/best_efficientnet_b0.pt`
- `outputs/mobilenet_v2/checkpoints/best_mobilenet_v2.pt`
- `outputs/densenet121/checkpoints/best_densenet121.pt`

### Step 2 — Reproduce Full Test Evaluation, Calibration & Robustness
```powershell
.\.venv\Scripts\python.exe scripts\run_reproducible_eval.py --config configs\default.yaml --splits data\manifests\splits.csv
```
Generates `outputs/evaluation/evaluation_report.json`, `evaluation_summary.csv`, `per_class_metrics.csv`, `evaluation_tables.md`, `calibration_temperatures.json`, `disagreement_report.json`, `reliability_diagrams.png`, confusion matrices, OvR ROC curves, robustness stress tests, Grad-CAM++ faithfulness panels, and CPU/GPU latency measurements.

### Step 3 — Stage 1/2 Ambiguity Audit & Class-Weighted Loss Experiment
```powershell
.\.venv\Scripts\python.exe scripts\audit_ambiguity.py --config configs\default.yaml --splits data\manifests\splits.csv
.\.venv\Scripts\python.exe scripts\compare_class_weights.py --config configs\default.yaml --splits data\manifests\splits.csv
```
Produces non-destructive audit ledger files (`data/manifests/manual_review_queue.csv`, `outputs/evaluation/ambiguity_audit.json`) and balanced cross-entropy comparison reports (`outputs/evaluation/class_weight_comparison.json` and `.md`).

### Step 4 — Single-Image CLI Prediction
Visual classification only (no RSL):
```powershell
.\.venv\Scripts\python.exe scripts\predict.py --config configs\default.yaml --image path\to\image.png
```
With optional manual storage temperature (`--t-amb 20.0`):
```powershell
.\.venv\Scripts\python.exe scripts\predict.py --config configs\default.yaml --image path\to\image.png --t-amb 20.0
```

---

## 6. API Server & React Web UI (`v0.2.0` — Software-Only)

See [docs/api.md](docs/api.md), [docs/external_evaluation_protocol.md](docs/external_evaluation_protocol.md), and [docs/future_ollama_assistant.md](docs/future_ollama_assistant.md) for endpoint payloads, external benchmark safeguards, and the Phase 8 future Ollama architectural boundary.

- **Web Views (`frontend/src/pages/`):**
  - **Analyzer (`AnalyzerPage`):** Webcam capture & image upload with non-blocking lighting/blur/resolution warnings, side-by-side original vs. Grad-CAM++ ensemble & per-backbone maps (`0.0–1.0` legend), equal-vs-dynamic comparison, separate confidence vs. Shannon uncertainty, optional manual `T_amb` RSL simulation (`hours` & `days` + heuristic disclosure), and client-side academic PDF export (`jsPDF`).
  - **Batch (`BatchPage`):** Multi-image evaluation (up to `50` files per request) with isolated per-file error recovery and CSV export.
  - **History (`HistoryPage`):** Browser `localStorage` history with stage/date filters, delete/confirm-clear controls, detail drill-down, and PDF export.
  - **Evaluation & Models (`EvaluationPage`):** Interactive SVG bar charts comparing real test Accuracy, Macro Precision/Recall/F1, and CPU vs. CUDA latencies from `evaluation_report.json`.
  - **Dataset & Review (`DatasetDashboardPage`):** Curated `FruQ-DB` distribution, split balance, ambiguity statistics, and interactive Stage 1/2 human review queue with CSV/JSON export.
  - **Credits (`CreditsPage`):** Synchronized `v0.2.0` team/guide/institution placeholders (`frontend/src/data/credits.ts`, editable manually without inventing personal data).

**Terminal 1 — FastAPI Backend** (use `--allow-untrained-demo` only to inspect UI plumbing before real checkpoints are trained):
```powershell
.\.venv\Scripts\python.exe scripts\serve_api.py --config configs\default.yaml
```

**Terminal 2 — React + Vite Frontend:**
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Edit `frontend/src/data/credits.ts` manually before submission to replace placeholder team/roll/guide/institution entries.

---

## 7. Automated Verification Suites

**Python Test Suite (`pytest` — math, models, Grad-CAM++ faithfulness, RSL, calibration, robustness, quality warnings, review audit, assistant contract, leakage, API, E2E sanity):**
```powershell
.\.venv\Scripts\python.exe -m pytest tests/
```

**Frontend Tests & Production Build (`Vitest` + `Testing Library` + `TypeScript` + `Vite`):**
```powershell
cd frontend
npm test
npm run build
```

---

## 8. Limitations, License, Citation & Contribution

- **Key Scientific Limitations:**
  1. Visual RGB appearance cannot detect pathogenic microorganisms or internal spoilage.
  2. $Q_{10}=2.1$ and stage baselines `(168, 72, 24, 0 h)` at `4°C` are **heuristic/experimental** unless validated against per-commodity time-to-spoilage data.
  3. `FruQ-DB` originally contains 3 native classes (`Fresh`, `Mild`, `Rotten`) across ~18 time-lapse clusters; Stage 1 vs. Stage 2 reconciliation is explicitly audited in `master_manifest.csv`.
  4. Predictive entropy alone does not guarantee complete epistemic uncertainty separation under severe domain shift; an `"Uncertain / Needs Manual Review"` threshold is provided as a safeguard.
- **License & Attribution:** Code authored for academic research; `FruQ-DB` is used under `CC BY 4.0` (`DOI: 10.5281/zenodo.7224690`, Abayomi-Alli & Damaševičius).
- **Contributions:** Keep checkpoints, generated outputs, and large raw archives out of Git (configured in `.gitignore`, while portable metadata manifests live under `data/manifests/`), and verify both `pytest tests/` and `npm test` pass before committing.
