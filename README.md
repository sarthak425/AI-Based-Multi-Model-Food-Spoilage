# AI-Based Multi-Model Food Spoilage Detection (Software-Only)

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

## 2. Project Status (Honest Verification Boundary)

- **Implemented & Verified (`pytest`: 35 passed; `vitest`: 4 passed; `vite build` passed):**
  - Canonical four-stage constants shared across dataset curation, models, FastAPI, and React UI (`src/food_spoilage/constants.py`).
  - Curated real dataset (`FruQ-DB`, `DOI: 10.5281/zenodo.7224690`, `CC BY 4.0`): `5,182` unique `224×224` images (`465` exact SHA-256 duplicates removed, `1` non-image `.lnk` quarantined), split into `train` (`3,441`), `val` (`868`), and `test` (`873`) across `18` `dHash <= 6` visual sequence clusters with zero cross-split leakage (`data/manifests/splits.csv`).
  - Three pretrained CNN backbones (`EfficientNetB0`, `MobileNetV2`, `DenseNet121`), consistent `epochs=50 / T_max=50` cosine schedule, `micro_batch_size=16` gradient accumulation for 4 GB VRAM GPUs, validation temperature scaling, clipped inverse-entropy comparison, abstention/manual-review thresholds, perturbation/OOD robustness suite, Grad-CAM++ + Deletion/Insertion faithfulness, and Q10 RSL with regression evaluator.
  - FastAPI backend (`scripts/serve_api.py`) with strict MIME/dimension/size validation, optional `t_amb`, no local path exposure, and React + TypeScript UI (`frontend/`) with webcam capture (plus permission fallback), image preview/retake/remove, optional RSL toggle, and editable [credits.ts](frontend/src/data/credits.ts).
- **Real-Dataset Training & Empirical Evaluation Status:**
  - CUDA environment (`torch 2.6.0+cu124` on `NVIDIA GeForce GTX 1650`) verified; `MobileNetV2` (`best_epoch=8`, `val_macro_f1=0.3636`) and `EfficientNetB0` (`best_epoch=4`, `val_macro_f1=0.2579`) training completed on curated `FruQ-DB`. `DenseNet121` training and full test-set evaluation (`scripts/run_reproducible_eval.py`) are currently in progress; full test benchmarks, calibration metrics, and CPU/GPU latency profiles will be populated directly from `outputs/evaluation/evaluation_report.json` once completed. **No guessed or synthetic accuracy metrics are reported.**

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

### Step 3 — Single-Image CLI Prediction
Visual classification only (no RSL):
```powershell
.\.venv\Scripts\python.exe scripts\predict.py --config configs\default.yaml --image path\to\image.png
```
With optional manual storage temperature (`--t-amb 20.0`):
```powershell
.\.venv\Scripts\python.exe scripts\predict.py --config configs\default.yaml --image path\to\image.png --t-amb 20.0
```

---

## 6. API Server & React Web UI (Webcam + Upload + Credits)

See [docs/api.md](docs/api.md) for endpoint payloads and error codes.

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
Open `http://localhost:5173`. Edit `frontend/src/data/credits.ts` to customize team members, guide, and institution details.

---

## 7. Automated Verification Suites

**Python Tests (35 tests — math, models, Grad-CAM++, RSL, calibration, robustness, leakage, API, E2E sanity):**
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
- **Contributions:** Keep dataset manifests, checkpoints, and large raw archives out of Git (configured in `.gitignore`), and verify both `pytest tests/` and `npm test` pass before committing.
