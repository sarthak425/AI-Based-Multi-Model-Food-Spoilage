# Software-Only Architecture & Research Traceability Log

> **Scope Boundary:** This project is **100% software-only** (`RGB` webcam capture or image upload + optional manual ambient temperature entry). It includes **no hardware sensors, ESP32, Raspberry Pi, IoT devices, or physical actuators**.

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
| **CNN Backbones** | `EfficientNetB0`, `MobileNetV2`, `DenseNet121` (`dropout=0.35`, 4 logits) | `src/food_spoilage/models/backbones.py`, `registry.py` | Non-inplace target feature activations (`SiLU`/`ReLU6`/`post_features_relu`) for safe Grad-CAM++ backward hooks; class names verified at checkpoint load. |
| **Entropy & Fusion Math** | $H(P_i) = -\sum p_{ik}\log_2 p_{ik}$, $W_i \propto 1/(H(P_i)+10^{-6})$ | `src/food_spoilage/math_utils/information_theory.py`, `ensemble/fusion.py` | Strict `float32` arithmetic (`torch.xlogy`); prevents `float16` overflow on $1/\varepsilon = 10^6$. |
| **Calibration & Review Flag** | Validation temperature scaling, clipped weights, abstention threshold | `src/food_spoilage/ensemble/calibration.py` | Fits $T_i$ via L-BFGS on validation NLL; measures ECE/Brier/NLL before & after; compares clipped weighting (`H_min=0.05`); flags high-entropy inputs for manual review. |
| **Robustness & OOD** | Perturbation stress tests & non-food OOD probes | `src/food_spoilage/evaluation/robustness.py` | Evaluates lighting, Gaussian blur, 25% occlusion, rotation, scale crop, and synthetic OOD entropy rejection. |
| **Grad-CAM++ & Faithfulness** | Per-backbone + $W_i$-weighted ensemble maps + Deletion/Insertion curves & AUC | `src/food_spoilage/explainability/gradcam_pp.py`, `faithfulness.py` | Renders colormap legend (`0.0–1.0`) + original-vs-heatmap comparisons; Deletion/Insertion curves evaluate pixel sensitivity only, distinct from lesion segmentation IoU or pathogen detection. |
| **Heuristic RSL** | $\mathrm{RSL} = \mathrm{RSL}_{\text{base}}(S_{\text{pred}})(1-p_{\text{spoil}})2.1^{(4-T_{\text{amb}})/10}$ | `src/food_spoilage/shelf_life/rsl.py` | Optional manual `T_amb`; reports hours & days with explicit `HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED` badge and modeling assumptions table. |
| **Training & Class Weighting** | `AdamW(lr=1e-4, wd=1e-2)`, `CosineAnnealingLR(T_max=50, epochs=50)` + `class_weighting` | `configs/default.yaml`, `training/trainer.py`, `scripts/compare_class_weights.py` | Supports unweighted CE and balanced inverse-frequency CE `[0.5143, 1.5057, 1.4918, 0.4882]`; saves Git commit, package versions, and split hash. |
| **Dataset Curation & Review Queue** | `FruQ-DB` curation + non-destructive Stage 1/2 ambiguity audit | `scripts/curate_fruq_db.py`, `src/food_spoilage/datasets/review_audit.py`, `scripts/audit_ambiguity.py` | Quarantined `.lnk` non-image, dropped 465 SHA-256 duplicates, grouped `5,182` images into `18` `dHash<=6` clusters; audit queue records human approvals/corrections separately from `splits.csv`. |
| **RGB Quality & Web UI (`v0.2.0`)** | Blur/dark/overexposure checks, batch prediction, localStorage history, PDF export, dashboard, Credits | `src/food_spoilage/preprocessing/quality.py`, `api/server.py`, `frontend/src/` | Non-blocking warnings never alter pixels; UI provides Analyzer, Batch CSV, History, Model Evaluation Charts, Dataset & Review Dashboard, PDF export (`jsPDF`), and placeholder Credits. |
| **Future Ollama Contract (Phase 8)** | Grounded natural-language explanation scaffold (`enabled=False`) | `src/food_spoilage/assistant/contract.py`, `docs/future_ollama_assistant.md` | Enforces strict anti-hallucination prompt rules so future Ollama integration only explains verified CNN/ensemble/RSL backend fields without inventing metrics or safety guarantees. |
