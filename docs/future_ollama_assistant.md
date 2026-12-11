# Phase 8 Architecture & Implementation: Local Ollama Food Spoilage Assistant

> **Status:** **Implemented (`v0.2.0`).** Grounded prompt contract ([`src/food_spoilage/assistant/contract.py`](../src/food_spoilage/assistant/contract.py)), local Ollama HTTP service with zero extra dependencies + offline deterministic grounded fallback ([`src/food_spoilage/assistant/service.py`](../src/food_spoilage/assistant/service.py)), FastAPI endpoints (`GET /api/chat/status`, `POST /api/chat`), and React chat widget ([`frontend/src/components/AssistantPanel.tsx`](../frontend/src/components/AssistantPanel.tsx)) are active and tested.

## Core Design Principle
- **Visual Classification:** Strictly performed by `EfficientNetB0 + MobileNetV2 + DenseNet121` in PyTorch.
- **Ensemble & Uncertainty:** Strictly computed in `float32` by `UncertaintyAwareEnsemble` (`H(P_i)`, `W_i`, `P_fused`, plus optional MC Dropout epistemic/aleatoric decomposition).
- **Shelf-Life Estimate:** Strictly computed by `shelf_life/rsl.py` using optional manual `T_amb`.
- **Ollama Assistant Role:** Purely explanatory natural-language layer consuming `extract_grounded_facts(prediction_payload)` via low-temperature (`T = 0.1`) local HTTP requests to `http://127.0.0.1:11434/api/chat` (`ollama serve`). When no local Ollama daemon is running, the backend deterministically formats grounded explanations directly from verified backend fields (`deterministic_grounded_fallback`).

## Local Setup (Optional Live LLM Phrasing)
```powershell
ollama serve
ollama pull llama3.1:8b
```
Without Ollama installed/running, `/api/chat` automatically uses `deterministic_grounded_fallback` and stays 100% functional without fabricating values.

## Anti-Hallucination & Food-Safety Guardrails
1. Assistant never generates raw stage predictions, numerical probabilities, confidences, entropies, or RSL values not present in the verified backend payload.
2. All explanations distinguish softmax confidence from food-safety probability and label `Q10` RSL as `HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED`.
3. Grad-CAM++ attributions are framed as coarse 7×7 visual cues rather than exact spoilage boundaries or microbiological evidence.
