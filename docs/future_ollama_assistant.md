# Phase 8 Architecture Blueprint: Local Ollama Food Spoilage Assistant

> **Status:** Architectural contract implemented (`src/food_spoilage/assistant/contract.py`); live Ollama endpoint deferred until explicit Phase 8 enablement after core model & dashboard stabilization.

## Core Design Principle
- **Visual Classification:** Strictly performed by `EfficientNetB0 + MobileNetV2 + DenseNet121` in PyTorch.
- **Ensemble & Uncertainty:** Strictly computed in `float32` by `UncertaintyAwareEnsemble` (`H(P_i)`, `W_i`, `P_fused`).
- **Shelf-Life Estimate:** Strictly computed by `shelf_life/rsl.py` using optional manual `T_amb`.
- **Ollama Assistant Role:** Purely explanatory natural-language layer consuming `extract_grounded_facts(prediction_payload)` via low-temperature (`T = 0.1`) local HTTP requests to `http://127.0.0.1:11434/api/chat`.

## Anti-Hallucination & Food-Safety Guardrails
1. Assistant never generates raw stage predictions, numerical probabilities, confidences, entropies, or RSL values not present in the verified backend payload.
2. All explanations distinguish softmax confidence from food-safety probability and label `Q10` RSL as `HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED`.
3. Grad-CAM++ attributions are framed as coarse 7×7 visual cues rather than exact spoilage boundaries or microbiological evidence.
