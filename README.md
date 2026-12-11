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
        ▼
  Image Quality Check (Blur, Dark Lighting, Glare, Resolution — Non-Blocking)
        │
        ▼
  Food vs. Non-Food + OOD Gate (MobileNetV3-Small + 24 Food Prototypes)
        ├──► Rejected (Non-Food) / Uncertain ──► STOP (No Stage, No History/PDF)
        ▼
  Accepted Food ──► Parallel Freshness Ensemble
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
- **Held-Out Baseline Evaluation (`N = 873` Unseen-Cluster Test Images, Seed `42`, Git `920bd790`):**

| System | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | OvR ROC-AUC | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `efficientnet_b0` | 0.6609 | 0.3511 | 0.4967 | 0.3923 | 0.5661 | 0.7878 | 0.3649 | 0.6646 | 1.7996 |
| `mobilenet_v2` | 0.6667 | 0.3521 | 0.5000 | 0.3950 | 0.5700 | 0.9066 | 0.3275 | 0.6549 | 2.4217 |
| `densenet121` | 0.6667 | 0.3521 | 0.5000 | 0.3950 | 0.5700 | 0.8830 | 0.3016 | 0.6281 | 1.8741 |
| `equal_weight_ensemble` | 0.6667 | 0.3521 | 0.5000 | 0.3950 | 0.5700 | 0.8185 | 0.3051 | 0.6388 | 1.9020 |
| `dynamic_entropy_ensemble` | 0.6667 | 0.3521 | 0.5000 | 0.3950 | 0.5700 | 0.9012 | 0.3187 | 0.6402 | 2.0092 |
| `calibrated_dynamic_ensemble` | 0.6667 | 0.3521 | 0.5000 | 0.3950 | 0.5700 | 0.8875 | 0.2295 | 0.5457 | 1.1255 |
| `calibrated_clipped_ensemble` | 0.6667 | 0.3521 | 0.5000 | 0.3950 | 0.5700 | 0.8875 | 0.2195 | 0.5460 | 1.1356 |
| `equal_weight_calibrated` (cal fusion cmp) | 0.6667 | — | — | — | — | — | 0.1319 | 0.4880 | 0.9602 |

- **Controlled Loss & Hyperparameter Experiments (`outputs/evaluation/hparam_experiments.md` & `class_weight_comparison.md`):**
  - `inverse_frequency_ce` (weights `[0.5143, 1.5057, 1.4918, 0.4882]`, `dropout=0.35`, `lr=1e-4`): Raised `calibrated_dynamic_ensemble` Accuracy (`0.6667 → 0.6942`), Macro-F1 (`0.3950 → 0.4818`), Weighted-F1 (`0.5700 → 0.6394`), Stage 1 F1 (`0.0000 → 0.1582`, `mobilenet_v2` `0.2882`), and reduced ECE (`0.2295 → 0.1962`) & NLL (`1.1255 → 0.6914`), outperforming weighted `equal_weight_ensemble` (`Accuracy 0.6781`, `Macro-F1 0.4771`, `Weighted-F1 0.6313`, `ECE 0.2997`).
  - `sqrt_smooth_reg` (dampened `sqrt_inverse` weights `[0.7423, 1.2701, 1.2643, 0.7233]`, `label_smoothing=0.05`, `dropout=0.45`, `lr=5e-5`): Improved calibration (`densenet121` ECE `0.3016 → 0.2041`, NLL `1.8741 → 0.6558`; `mobilenet_v2` Macro-F1 `0.4073`, Weighted-F1 `0.5813`, NLL `2.4217 → 0.6112`; `calibrated_dynamic_ensemble` NLL `1.1255 → 0.6596`, ECE `0.2221`), though dampened weights did not eliminate Stage 1/2 intermediate-cluster collapse (`Stage 1/2 F1 = 0.0000`).
  - **Honest Cluster Breakdown (`per_visual_cluster`):** Unseen `cluster_000014` (`n=265`, Spoiled) achieved `100.0%` Accuracy / `1.000` Macro-F1, whereas `cluster_000002` (`n=608`, holding Fresh + Mild/Stage 1 & 2) accounted for all intermediate errors (`52.14%` Accuracy, `0.3950` Macro-F1).
- **Uncertainty, MC Dropout (`T=10`), OOD Separation, Faithfulness & Profiling (`outputs/evaluation/`):**
  - **McNemar & Calibration:** On baseline unweighted predictions, equal vs. dynamic and calibrated-dynamic ensemble produced `0` discordant test pairs (`582` both correct, `291` both wrong, `exact p = 1.0000`). Validation temperature scaling (`T = 5.4023` EfficientNetB0, `4.3753` MobileNetV2, `1.2183` DenseNet121) reduced ensemble NLL `2.0092 → 1.1255`.
  - **MC Dropout (`T = 10`, BatchNorm frozen in `eval()`):** Epistemic Mutual Information averaged `0.00048 bits` on correct test predictions vs. `0.00137 bits` on misclassified predictions (`ECE = 0.2215`, `NLL = 1.1110`, Accuracy `0.6667`).
  - **OOD Separation (`N_id = 873` vs. `N_ood = 32` synthetic non-food probes):** Free Energy AUROC `0.9194` (`FPR@95 = 18.79%`), Neg-MSP AUROC `0.9183`, Fused Entropy AUROC `0.9161` (`75.0%` manual review rejection), MC Mutual Information AUROC `0.8960`.
  - **Robustness & Grad-CAM++:** Bright glare drops accuracy from `0.6667` to `0.5578` (`manual_review_rate 15.5% → 27.9%`); `25%` occlusion increases review rate to `36.9%`. Across `6` diagnostic samples, ensemble Grad-CAM++ Deletion/Insertion AUCs measured `0.8185 / 0.9275`.
  - **Latency & Memory (`batch_size = 1`):** CUDA (`GTX 1650`) `ensemble_no_gradcam`: `47.40 ms` (`159.59 MB` peak VRAM allocated, `1393.63 MB` RSS); `ensemble_with_gradcam_pp`: `155.19 ms` (`279.18 MB` peak VRAM allocated). CPU: `138.80 ms` (`1491.24 MB` RSS) / `395.94 ms` with Grad-CAM++ (`1615.16 MB` RSS).
  - **Heuristic RSL & Longitudinal Observations:** Supported across `10` commodity priors (`generic` default `(168/72/24/0h, Q10=2.1)` + 9 produce profiles) alongside a persistent observation ledger (`storage_observations.json`) and 5-fold CV Ridge regressor strictly gated at `≥ 15` real endpoints; without empirical endpoint observations, outputs remain explicitly labeled `HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED`.
- **Food Image Validation & Non-Food Rejection Gate (`outputs/food_validator/food_validator_evaluation.md`):**
  - **Dataset & Architecture:** `MobileNetV3-Small` pretrained on ImageNet-1K and fine-tuned on `3,263` curated multi-domain RGB photographs ([food_validation_splits.csv](data/manifests/food_validation_splits.csv): `train=2,291`, `val=503`, `test=469`, `0` SHA-256 overlap with the `873` `FruQ-DB` test split) paired with validation temperature calibration (`T = 1.3239`) and `24` normalized food embedding prototypes for OOD distance gating (`Accept`, `Uncertain`, `Reject`) prior to executing the 3-CNN freshness models.
  - **Held-Out Multi-Domain Test (`N = 469`, `food = 215`, `non_food = 254`):** Gate Accuracy `96.38%`, ROC-AUC `0.9992`, Food Precision `0.9901` / Recall `0.9302` / F1 `0.9592` (`0` hard false rejections), Non-Food Precision `0.9438` / Recall `0.9921` / F1 `0.9674`, **False Acceptance Rate (FAR) = `0.79%`** (`2/254`; per-domain FAR = `0.00%` across `doc_book_page`, `electronics`, `clothes_shoes`, `people`, `vehicles`; `2.56%` `furniture_household`; `3.70%` `animals`).
  - **Unseen `FruQ-DB` Produce (`N = 873`) & Degraded Stress:** `0 / 873` unseen produce images falsely rejected (`100.00%` Stages `0/1/2` accepted; `69.55%` Stage `3` rotten accepted and `30.45%` held safely as `uncertain` for manual review). Under Gaussian blur (`r=2.5`), low light (`0.28x`), and bright glare (`1.65x`), Non-Food FAR remained `0.00%`, `0.39%`, and `0.39%` (`ROC-AUC 0.9987–0.9993`).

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
- `outputs/food_validator/best_food_validator.pt` (Food vs. Non-Food Gate)

### Step 1B — Curate & Train Food vs. Non-Food Pre-Gate (`MobileNetV3-Small` + OOD Prototypes)
```powershell
.\.venv\Scripts\python.exe scripts\curate_food_validation_dataset.py --raw-dir data\raw\food_validation --manifests-dir data\manifests --fruq-splits data\manifests\splits.csv --seed 42
.\.venv\Scripts\python.exe scripts\train_food_validator.py --config configs\default.yaml --splits data\manifests\food_validation_splits.csv --fruq-splits data\manifests\splits.csv --out-dir outputs\food_validator --epochs 10 --batch-size 32 --lr 2e-4
```
Saves `outputs/food_validator/best_food_validator.pt`, `food_validator_evaluation.json`, and `food_validator_evaluation.md`.

### Step 2 — Reproduce Full Test Evaluation, Calibration & Robustness
```powershell
.\.venv\Scripts\python.exe scripts\run_reproducible_eval.py --config configs\default.yaml --splits data\manifests\splits.csv
```
Generates `outputs/evaluation/evaluation_report.json`, `evaluation_summary.csv`, `per_class_metrics.csv`, `evaluation_tables.md`, `calibration_temperatures.json`, `disagreement_report.json`, `reliability_diagrams.png`, confusion matrices, OvR ROC curves, robustness stress tests, Grad-CAM++ faithfulness panels, and CPU/GPU latency measurements.

### Step 3 — Stage 1/2 Ambiguity Audit & Controlled Loss/Hyperparameter Experiments
```powershell
.\.venv\Scripts\python.exe scripts\audit_ambiguity.py --config configs\default.yaml --splits data\manifests\splits.csv
.\.venv\Scripts\python.exe scripts\compare_class_weights.py --config configs\default.yaml --splits data\manifests\splits.csv
.\.venv\Scripts\python.exe scripts\run_hparam_experiments.py --config configs\default.yaml --splits data\manifests\splits.csv --preset all --epochs 8 --patience 4
```
Produces non-destructive audit ledger files (`data/manifests/manual_review_queue.csv`, `outputs/evaluation/ambiguity_audit.json`), balanced cross-entropy comparison reports (`outputs/evaluation/class_weight_comparison.json` / `.md`), and controlled hyperparameter comparisons (`outputs/evaluation/hparam_experiments.json` / `.md`).

### Step 4 — Independent External Dataset Evaluation (Zero-Leakage Screened)
Once an independent folder/CSV dataset with valid license and 4-stage annotations is placed on disk:
```powershell
.\.venv\Scripts\python.exe scripts\evaluate_external.py --config configs\default.yaml --dataset-name external_set --raw-dir path\to\external_images
```
Screens every image against `FruQ-DB` `train` for exact SHA-256 and near-duplicate (`dHash <= 6`) overlap, evaluates all models + per-category metrics, and saves `outputs/evaluation/external_evaluation.json`.

### Step 5 — Single-Image CLI Prediction (with Optional MC Dropout & Commodity Profile)
Visual classification only (no RSL):
```powershell
.\.venv\Scripts\python.exe scripts\predict.py --config configs\default.yaml --image path\to\image.png
```
With optional manual storage temperature, produce RSL profile, and Monte Carlo Dropout epistemic uncertainty (`T = 5`):
```powershell
.\.venv\Scripts\python.exe scripts\predict.py --config configs\default.yaml --image path\to\image.png --t-amb 20.0 --food-category strawberry --mc-samples 5
```

---

## 6. API Server & React Web UI (`v0.2.0` — Software-Only)

See [docs/api.md](docs/api.md), [docs/external_evaluation_protocol.md](docs/external_evaluation_protocol.md), and [docs/future_ollama_assistant.md](docs/future_ollama_assistant.md) for endpoint payloads, external benchmark safeguards, and the Phase 8 future Ollama architectural boundary.

- **Web Views (`frontend/src/pages/`):**
  - **Analyzer (`AnalyzerPage`):** Webcam capture & image upload with non-blocking lighting/blur/resolution warnings, **Food-vs-Non-Food + OOD validation gate card** (blocks non-food/uncertain inputs before running freshness CNNs and prevents saving them to history/PDFs), side-by-side original vs. Grad-CAM++ ensemble & per-backbone maps (`0.0–1.0` legend), interactive defect bounding-box `IoU` / `Dice` / `Pointing Game` overlap calculator, MC Dropout (`T=10`) epistemic toggle, equal-vs-dynamic comparison, separate confidence vs. Shannon uncertainty, optional commodity-aware manual `T_amb` RSL simulation (`hours` & `days` + heuristic disclosure), grounded AI Explanation Chatbot (`Ollama` live or offline deterministic fallback), and client-side academic PDF export (`jsPDF`).
  - **Batch (`BatchPage`):** Multi-image evaluation (up to `50` files per request) with isolated Food Gate filtering (`Accepted` / `Rejected (Non-Food)` / `Uncertain`), per-file error recovery, and CSV export excluding rejected items from freshness distributions.
  - **History (`HistoryPage`):** Browser `localStorage` history (strictly food-accepted predictions) with stage/date filters, CSV export, delete/confirm-clear controls, detail drill-down, and PDF export.
  - **Evaluation & Models (`EvaluationPage`):** Interactive SVG bar charts comparing real test Accuracy, Macro Precision/Recall/F1, `Weighted F1`, McNemar exact p-value, per-backbone ensemble contribution weights, CPU vs. CUDA latency & memory (`VRAM` / `RSS`), MC Dropout epistemic stats, OOD separation AUROC, per-cluster breakdown, Food-vs-Non-Food Gate per-domain FAR metrics, and independent external benchmark card from `evaluation_report.json` / `food_validator_evaluation.json` / `external_evaluation.json`.
  - **Dataset & Review (`DatasetDashboardPage`):** Curated `FruQ-DB` distribution, split balance, ambiguity statistics, longitudinal storage endpoint logger + data-gated empirical Ridge calibrator, and interactive Stage 1/2 human review queue with CSV/JSON export.
  - **Credits (`CreditsPage`):** Synchronized `v0.2.0` team/guide/institution placeholders (`frontend/src/data/credits.ts`, editable manually without inventing personal data).

### Optional Local Ollama Chatbot (Phase 8)
If [Ollama](https://ollama.com) is installed locally (`ollama serve` + `ollama pull llama3.1:8b`), `GET /api/chat/status` detects it automatically and `POST /api/chat` uses low-temperature (`0.1`) grounded prompts built strictly from backend prediction JSON. When Ollama is not running, the backend transparently uses a deterministic grounded fallback (`deterministic_grounded_fallback`) so zero predictions, probabilities, or food-safety claims are ever hallucinated.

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
