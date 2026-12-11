# Software-Only Architecture & Research Traceability Log

> **Scope Boundary:** This project is **100% software-only** (`RGB` webcam capture or image upload + optional manual ambient temperature entry). It includes **no hardware sensors, ESP32, Raspberry Pi, IoT devices, or physical actuators**.

---

## 1. Software-Only System Architecture

```text
[Webcam Capture or File Upload] (224x224 RGB, ImageNet Norm)
        │
        ▼
  Image Quality Inspection (blur, dark, glare, resolution — non-blocking)
        │
        ▼
  Food vs. Non-Food + OOD Gate (MobileNetV3-Small + 24 Food Prototypes)
        ├──► Non-Food / Uncertain ──► REJECT / HOLD (No stage, no Grad-CAM++, no history/PDF)
        ▼
  Accepted Food ──► Parallel 3-CNN Backbones
        ├──► EfficientNetB0 (Dropout 0.35 → 4-stage logits)
        ├──► MobileNetV2    (Dropout 0.35 → 4-stage logits)
        └──► DenseNet121    (Dropout 0.35 → 4-stage logits)
                 │
                 ▼
     Validation Temperature Scaling (T_i, optional / fitted on val)
                 │
                 ▼
     Softmax Probabilities P_i & Base-2 Shannon Entropy H(P_i)
                 │
                 ▼
     Dynamic Weighting (W_i ∝ 1 / (H(P_i) + 1e-6)) & Clipped Alternative
                 │
                 ▼
     Fused Distribution P_fused → Stage 0..3 + Uncertainty / Manual Review Flag
                 │
       ┌─────────┴─────────────────────────────┐
       ▼                                       ▼
Grad-CAM++ Attribution               [Optional Manual T_amb (°C)]
(7x7 non-inplace maps + W_i overlay)   Heuristic Q10 RSL Estimate (Hours)
```

---

## 2. Research-to-Code Traceability Matrix

| Research Component | Specification | Implementation Location | Safeguards & Design Notes |
|---|---|---|---|
| **Canonical Stage Order** | Stages 0–3 (`Fresh`, `Consume Soon`, `Early Spoilage`, `Spoiled`) | `src/food_spoilage/constants.py` | Shared identically across datasets, config, checkpoints, FastAPI `/api/health`, and React UI. |
| **Food Gate & OOD Rejection** | `MobileNetV3-Small` + temperature calibration + 24 normalized food prototypes | `src/food_spoilage/validation/food_gate.py`, `scripts/curate_food_validation_dataset.py`, `scripts/train_food_validator.py` | Separates real food from documents/books, electronics, clothes/shoes, furniture, people, animals, vehicles without filename/dimension checks; stops rejected/uncertain items before 3-CNN inference. |
| **CNN Backbones** | `EfficientNetB0`, `MobileNetV2`, `DenseNet121` (`dropout=0.35`, 4 logits) | `src/food_spoilage/models/backbones.py`, `registry.py` | Non-inplace target feature activations (`SiLU`/`ReLU6`/`post_features_relu`) for safe Grad-CAM++ backward hooks; class names verified at checkpoint load. |
| **Entropy & Fusion Math** | $H(P_i) = -\sum p_{ik}\log_2 p_{ik}$, $W_i \propto 1/(H(P_i)+10^{-6})$ | `src/food_spoilage/math_utils/information_theory.py`, `ensemble/fusion.py` | Strict `float32` arithmetic (`torch.xlogy`); prevents `float16` overflow on $1/\varepsilon = 10^6$. |
| **Calibration, MC Dropout & McNemar** | Validation temperature scaling, clipped weights, MC Dropout (`MI = H - E[H]`), exact McNemar test | `src/food_spoilage/ensemble/calibration.py`, `mc_dropout.py` | Keeps BatchNorm frozen in `eval()` during stochastic Dropout passes; reports ECE/Brier/NLL and paired discordant p-values. |
| **Robustness & OOD Separation** | Perturbation stress tests & ID-vs-OOD AUROC (`Entropy`, `Neg-MSP`, `Energy`, `MC MI`) | `src/food_spoilage/evaluation/robustness.py`, `mc_dropout.py` | Evaluates lighting, Gaussian blur, 25% occlusion, rotation, scale crop, and FPR@95TPR across non-food OOD textures. |
| **Grad-CAM++, Faithfulness & Localization** | Per-backbone + $W_i$-weighted maps, Deletion/Insertion curves, box/mask IoU & Dice | `src/food_spoilage/explainability/gradcam_pp.py`, `faithfulness.py`, `localization.py` | Supports manual defect boxes & pixel masks (`Pointing Game`, `IoU`, `Dice`); never treats Grad-CAM++ as true segmentation or pathogen detection. |
| **Food-Specific RSL & Observations** | Q10 category priors, observation ledger & data-gated Ridge regressor (`MAE`, `RMSE`) | `src/food_spoilage/shelf_life/rsl.py`, `observations.py` | Retains `generic` `(168/72/24/0h, Q10=2.1)` default; requires `>= 15` real endpoint observations before fitting CV Ridge calibrator. |
| **Training, External Eval & Memory Profiling** | Controlled hparams (`sqrt_inverse`, `label_smoothing`, sampler), external zero-leakage eval, peak VRAM/RSS | `configs/default.yaml`, `training/trainer.py`, `datasets/external.py`, `evaluation/benchmark.py`, `scripts/run_hparam_experiments.py` | Verifies zero SHA-256 / dHash leakage against `FruQ-DB` `train`; profiles peak CUDA allocated/reserved MB and CPU tracemalloc/RSS MB; logs `weighted_f1`. |
| **Dataset Curation & Review Queue** | `FruQ-DB` curation + non-destructive Stage 1/2 ambiguity audit | `scripts/curate_fruq_db.py`, `src/food_spoilage/datasets/review_audit.py`, `scripts/audit_ambiguity.py` | Quarantined `.lnk` non-image, dropped 465 SHA-256 duplicates, grouped `5,182` images into `18` `dHash<=6` clusters; audit queue records human approvals/corrections separately from `splits.csv`. |
| **RGB Quality & Web UI (`v0.2.0`)** | Blur/dark/overexposure checks, batch prediction, History CSV/PDF, Localization UI, Observation logger | `src/food_spoilage/preprocessing/quality.py`, `api/server.py`, `frontend/src/` | Non-blocking warnings never alter pixels; UI renders `weighted_f1`, memory charts, per-cluster tables, MC Dropout & localization calculators. |
| **Grounded Chatbot (Phase 8)** | Grounded Ollama + deterministic offline fallback (`T = 0.1`, `/api/chat`) | `src/food_spoilage/assistant/contract.py`, `service.py`, `api/server.py`, `frontend/src/components/AssistantPanel.tsx` | Enforces strict anti-hallucination prompt rules and deterministic fallback so the assistant only explains verified CNN/ensemble/RSL backend fields without inventing metrics or safety guarantees. |
