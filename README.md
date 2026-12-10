# AI-Based Multi-Model Food Spoilage Detection

**An Uncertainty-Aware Ensemble Framework with Explainable Localization and Shelf-Life Estimation**

A modular, reproducible PyTorch implementation of a four-stage food spoilage classification and shelf-life estimation pipeline combining:
1. **Three Pretrained CNN Backbones:** `EfficientNetB0`, `MobileNetV2`, and `DenseNet121` (`224 × 224` RGB, `Dropout(0.35)` + 4-class linear heads).
2. **Uncertainty-Aware Dynamic Entropy Fusion:** Shannon predictive entropy weighting ($\varepsilon = 10^{-6}$) plus an equal-weight baseline for ablation.
3. **Explainable Localization (Grad-CAM++):** Per-backbone and entropy-weighted composite heatmaps + Deletion/Insertion faithfulness diagnostics.
4. **Temperature-Aware Remaining Shelf-Life (RSL):** Exact $Q_{10}$-adjusted shelf-life calculation ($Q_{10} = 2.1$, $T_{\text{ref}} = 4^\circ\text{C}$).

> [!CAUTION]
> **Food Safety Notice:** Visual RGB spoilage detection is a quality-grading and decision-support aid only. It cannot detect invisible pathogens (*Salmonella*, *E. coli*, *Listeria*), endotoxins, or mycotoxins and must never be used alone to certify food safety.

> [!NOTE]
> **Experimental Status:** All unit, mathematical, and synthetic pipeline sanity tests pass, **but no real dataset weights have been trained or benchmarked yet.** No fabricated accuracy or benchmark metrics exist in this repository.

---

## 1. Python Environment Setup

Requires **Python 3.11+** (verified on Windows with Python 3.12.4).

```powershell
# From the repository root:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## 2. Dependency Installation & `requirements.txt`

Install core dependencies and `pytest`:

```powershell
pip install -r requirements.txt
pip install -e . --no-deps
```

### Enabling NVIDIA CUDA GPU Acceleration (Recommended for Training)
If `python -c "import torch; print(torch.cuda.is_available())"` prints `False` on a machine with an NVIDIA GPU (such as a GTX 1650 or RTX series), replace the CPU PyTorch build with a CUDA wheel:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

The framework automatically selects `cuda` when available (`project.device: "auto"` in `configs/default.yaml`) and falls back cleanly to `cpu` otherwise.

---

## 3. Repository Layout

- `configs/default.yaml` — Centralized hyperparameters, preprocessing, RSL constants, and hardware settings.
- `src/food_spoilage/preprocessing/` — `224×224` RGB loading, ImageNet normalization, and color-safe augmentations.
- `src/food_spoilage/datasets/` — 4-stage labeling protocol, SHA-256 + dHash deduplication, leakage-free `70/15/15` grouped splitter, and deterministic DataLoaders.
- `src/food_spoilage/models/` — `EfficientNetB0`, `MobileNetV2`, `DenseNet121` wrappers and checkpoint serialization.
- `src/food_spoilage/math_utils/` — Numerically stable `float32` softmax, base-2 Shannon entropy, and inverse-entropy weights.
- `src/food_spoilage/ensemble/` — `UncertaintyAwareEnsemble` dynamic fusion & equal-weight baseline.
- `src/food_spoilage/explainability/` — Non-inplace Grad-CAM++ attribution, overlays, and Deletion/Insertion AUC checks.
- `src/food_spoilage/shelf_life/` — Exact $Q_{10}$ RSL estimator with domain/boundary warnings.
- `src/food_spoilage/training/` — `AdamW` + `CosineAnnealingLR` trainer with gradient accumulation, logging, and curve plotting.
- `src/food_spoilage/evaluation/` — Classification, ROC-AUC, ECE/Brier calibration, disagreement diagnostics, and latency profiling.
- `src/food_spoilage/inference/` — End-to-end predictor & Grad-CAM++ panel renderer.
- `scripts/` — CLI entrypoints for data preparation, training, evaluation, API serving, and prediction.
- `frontend/` — React + TypeScript + Vite web UI (Spoilage Analyzer, Evaluation dashboard, and editable `src/data/credits.ts`).
- `tests/` — Comprehensive `pytest` suite.

See `docs/architecture_traceability.md` for full paper-to-code mapping and documented assumptions.

---

## 4. Dataset Preparation Instructions

The framework classifies images into four freshness stages:
- **Stage 0:** `Fresh (80–100%)`
- **Stage 1:** `Consume Soon (50–79%)`
- **Stage 2:** `Early Spoilage (20–49%)`
- **Stage 3:** `Spoiled (<20%)`

### Organizing Your Dataset
Place labeled images under a folder hierarchy using either flat stage directories or `<food_type>/<stage_folder>/`:

```text
data/raw/my_dataset/
├── stage_0/   # or fresh/
├── stage_1/   # or consume_soon/
├── stage_2/   # or early_spoilage/
└── stage_3/   # or spoiled/
```

> **Important Note on Public 3-Class Datasets:** Public datasets like **FruQ-DB** (`CC BY 4.0`) or **AgriFreshNET** (`CC BY 4.0`) provide 3 quality tiers (*Fresh, Mild/Semi-Fresh, Rotten*). Before running `prepare_data.py`, split intermediate samples into `stage_1` vs `stage_2` using either longitudinal time-remaining ratios $F(t) = 100(1 - t / T_{\text{spoil}})$ or a documented visual rubric. If longitudinal specimen IDs are available, include a `specimen_group_id` column in `data/manifests/master_manifest.csv` so consecutive captures of the same physical item never leak across splits.

### Build Deduplicated, Leakage-Free 70/15/15 Splits

```powershell
python scripts/prepare_data.py --config configs/default.yaml --raw-dir data/raw/my_dataset
```

This hashes every file (`SHA-256`), clusters near-duplicate frames (`dHash` Hamming distance $\le 6$), drops exact duplicates, and generates `data/manifests/splits.csv` with verified zero group/hash overlap across `train` (70%), `val` (15%), and `test` (15%).

---

## 5. Configuration Instructions

Edit `configs/default.yaml` (or pass a custom YAML with `--config`):

- **Low-VRAM GPUs (e.g., 4 GB GTX 1650):** Keep `training.batch_size: 32` and set `training.micro_batch_size: 8` (or `16`). The trainer uses 4× (or 2×) gradient accumulation to preserve the effective batch size of `32` without CUDA out-of-memory errors. Set `training.use_amp: true` on CUDA for additional VRAM savings (losses, entropy, and fusion remain `float32`).
- **Scheduler Note (`t_max: 50` vs `epochs: 60`):** `CosineAnnealingLR` follows the paper's `T_max=50`, `eta_min=1e-6`, and `epochs=60`. Note that in PyTorch, LR reaches `1e-6` at epoch 50 and rebounds upward during epochs 51–60; the trainer retains the best validation checkpoint (`best_<backbone>.pt`) automatically and logs a warning. Set `t_max: 60` in a separate config for monotonic decay ablation.

---

## 6. Sanity Test Commands

Run the complete `pytest` verification suite (uses analytical hand-calculated checks and tiny synthetic fixtures for software verification):

```powershell
.\.venv\Scripts\python.exe -m pytest tests/
```

Run a targeted test module (e.g., mathematical verification or Grad-CAM++):

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_math_and_ensemble.py tests/test_rsl.py
```

---

## 7. Training Commands

Train all three backbones sequentially (`efficientnet_b0`, `mobilenet_v2`, `densenet121`):

```powershell
python scripts/train_backbone.py --config configs/default.yaml --splits data/manifests/splits.csv --backbone all
```

Or train a single backbone independently:

```powershell
python scripts/train_backbone.py --config configs/default.yaml --splits data/manifests/splits.csv --backbone efficientnet_b0
```

Outputs saved under `outputs/<backbone>/`:
- `checkpoints/best_<backbone>.pt` (selected by `training.checkpoint_metric`, default `val_macro_f1`)
- `checkpoints/last_<backbone>.pt`
- `<backbone>_history.csv`, `<backbone>_history.json`, `<backbone>_curves.png`
- `environment.json`, `train.log`

---

## 8. Ensemble Evaluation Commands

Evaluate all three individual backbones, the equal-weight ensemble baseline, and the dynamic entropy ensemble on the held-out `test` split:

```powershell
python scripts/evaluate_ensemble.py `
  --config configs/default.yaml `
  --splits data/manifests/splits.csv `
  --effnet-ckpt outputs/efficientnet_b0/checkpoints/best_efficientnet_b0.pt `
  --mobilenet-ckpt outputs/mobilenet_v2/checkpoints/best_mobilenet_v2.pt `
  --densenet-ckpt outputs/densenet121/checkpoints/best_densenet121.pt
```

Artifacts saved under `outputs/evaluation/`:
- `evaluation_report.json` (Accuracy, Macro/Weighted P/R/F1, per-class metrics, confusion matrices, OvR ROC-AUC, ECE/Brier/NLL calibration, disagreement diagnostics, parameter counts, and batch=1 inference latency).
- Confusion matrix and ROC curve PNGs per system.

---

## 9. Inference Commands

Run full prediction (4-stage classification, dynamic weights, Grad-CAM++ panels, and RSL in hours) on a food image at ambient temperature `T_amb` (e.g., `22.0°C`):

```powershell
python scripts/predict.py `
  --config configs/default.yaml `
  --image path/to/sample.jpg `
  --t-amb 22.0 `
  --effnet-ckpt outputs/efficientnet_b0/checkpoints/best_efficientnet_b0.pt `
  --mobilenet-ckpt outputs/mobilenet_v2/checkpoints/best_mobilenet_v2.pt `
  --densenet-ckpt outputs/densenet121/checkpoints/best_densenet121.pt
```

Add `--no-explain` to skip Grad-CAM++ computation for lower latency.

---

## 10. React Web UI & Project Credits Page

The repository includes a React + TypeScript + Vite web interface (`frontend/`) backed by FastAPI (`scripts/serve_api.py`), providing:
- **Analyzer**: Image upload, live `T_amb` slider with Q10 temperature curve, per-backbone Shannon entropy/weights, and Grad-CAM++ overlays.
- **Evaluation & Models**: Verified backbone specifications and real `evaluation_report.json` benchmarks.
- **Credits**: Team contributors, faculty guide/institution, research methodology equations, dataset licenses, and open-source stack attributions.

### Customize Project Credits
Edit `frontend/src/data/credits.ts` to replace placeholder names, roll numbers, faculty guide, department, and institution details.

### Run Backend + React UI Locally

Terminal 1 — start FastAPI backend (use `--allow-untrained-demo` only if you want to inspect the UI before training real checkpoints):
```powershell
.\.venv\Scripts\python.exe scripts\serve_api.py --config configs\default.yaml --allow-untrained-demo
```

Terminal 2 — start React frontend:
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

---

## 11. Checkpoint Management

Checkpoints are serialized via PyTorch `state_dict` plus metadata (`backbone_name`, `dropout`, `num_classes`, `epoch`, validation metrics, optimizer/scheduler state, and config snapshot). `load_checkpoint(..., expected_backbone=...)` strictly verifies architecture metadata before loading weights.

---

## 12. Troubleshooting

- **`CUDA out of memory` on 4 GB GPUs:** Reduce `training.micro_batch_size` to `8` or `4` while keeping `training.batch_size: 32`, and set `training.use_amp: true`.
- **Pretrained weight download fails offline:** First run with `models.pretrained: true` downloads ImageNet weights from PyTorch Hub (`~/.cache/torch/hub/checkpoints`). Pre-cache weights on an online machine or set `models.pretrained: false` only for structural tests.
- **Windows `DataLoader` multiprocessing errors:** Keep `data.num_workers: 0` in `configs/default.yaml` on Windows if shared-memory paging issues occur.
- **Windows `OSError: [WinError 1114] ... c10.dll`:** On Windows with `torch 2.11+cpu` and `pandas`/`pyarrow`, `torch` must be imported before `pandas`. The `food_spoilage` package handles this automatically at import time; in standalone scripts, always `import torch` (or `import food_spoilage`) before `import pandas`.
- **RSL exceeds baseline hours (e.g., `>168 h`):** Occurs mathematically when $T_{\text{amb}} < 4^\circ\text{C}$ because $Q_{10}^{(4 - T_{\text{amb}})/10} > 1$; check `rsl_warnings` in the output JSON for sub-zero/chilling advisories.

