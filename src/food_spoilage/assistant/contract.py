"""Phase 8 extension contract for a local Ollama Food Spoilage Explanation Assistant.

Design Rules (Section 8 of v0.2.0 Master Prompt):
- CNN models remain strictly responsible for visual classification.
- Ensemble fusion remains responsible for dynamic weights, Shannon entropy, and final class.
- RSL module remains responsible for heuristic remaining shelf-life calculation.
- The LLM assistant ONLY explains serialized backend outputs and verified project methodology;
  it is forbidden from inventing predictions, probabilities, sensor values, or safety guarantees.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from food_spoilage.exceptions import InvalidInputError

SYSTEM_GUARDRAIL_PROMPT = (
    "You are a software-only Food Spoilage Analysis Explanation Assistant.\n"
    "STRICT SCIENTIFIC RULES:\n"
    "1. NEVER invent, alter, or extrapolate class predictions, probabilities, entropies, or RSL hours.\n"
    "2. Quote numbers ONLY from the verified JSON payload provided by the backend.\n"
    "3. Explain Grad-CAM++ as coarse 7x7 gradient visualizations, never as confirmed lesion segmentation or pathogen proof.\n"
    "4. Always state that RGB image inspection cannot detect invisible bacteria or toxins and never confirms food safety.\n"
    "5. Label Q10 RSL estimates as HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED unless verified status says otherwise."
)


@dataclass
class GroundedAssistantConfig:
    """Configuration placeholder for local Ollama REST integration (Phase 8)."""

    enabled: bool = False
    base_url: str = "http://127.0.0.1:11434"
    model_name: str = "llama3.1:8b"
    temperature: float = 0.1
    timeout_seconds: float = 30.0


def extract_grounded_facts(prediction_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract compact, verified numeric and limitation fields from `/api/predict` output."""
    required = ("predicted_stage", "predicted_label", "fused_probabilities", "top_confidence", "fused_entropy_bits")
    for key in required:
        if key not in prediction_payload:
            raise InvalidInputError(f"Prediction payload missing required field '{key}' for assistant grounding.")

    return {
        "filename": prediction_payload.get("filename"),
        "models_trained": prediction_payload.get("models_trained"),
        "calibrated": prediction_payload.get("calibrated"),
        "predicted_stage": prediction_payload["predicted_stage"],
        "predicted_label": prediction_payload["predicted_label"],
        "top_confidence": prediction_payload["top_confidence"],
        "fused_entropy_bits": prediction_payload["fused_entropy_bits"],
        "normalized_uncertainty": prediction_payload.get("normalized_uncertainty"),
        "review_required": prediction_payload.get("review_required"),
        "review_reason": prediction_payload.get("review_reason"),
        "fused_probabilities": prediction_payload["fused_probabilities"],
        "dynamic_weights": prediction_payload.get("dynamic_weights"),
        "individual_predicted_stages": prediction_payload.get("individual_predicted_stages"),
        "entropies_bits": prediction_payload.get("entropies_bits"),
        "equal_weight_prediction": prediction_payload.get("equal_weight_prediction"),
        "ensemble_comparison": prediction_payload.get("ensemble_comparison"),
        "gradcam_status": prediction_payload.get("gradcam_status"),
        "faithfulness_metrics": prediction_payload.get("faithfulness_metrics"),
        "rsl_hours": prediction_payload.get("rsl_hours"),
        "rsl_days": prediction_payload.get("rsl_days"),
        "t_amb_celsius": prediction_payload.get("t_amb_celsius"),
        "rsl_assumptions": prediction_payload.get("rsl_assumptions"),
        "safety_disclaimer": prediction_payload.get("safety_disclaimer"),
    }


def build_grounded_assistant_prompt(
    prediction_payload: Mapping[str, Any],
    user_question: str,
) -> dict[str, str]:
    """Construct `(system, user)` prompt messages anchored strictly to real backend results."""
    question_clean = str(user_question).strip()
    if not question_clean:
        raise InvalidInputError("Assistant user_question cannot be empty.")

    facts = extract_grounded_facts(prediction_payload)
    user_msg = (
        "Verified Backend Analysis Payload (JSON — authoritative source of truth):\n"
        f"{json.dumps(facts, indent=2)}\n\n"
        f"User Question: {question_clean}\n\n"
        "Answer clearly, concisely, and strictly within the facts and safety rules above."
    )
    return {
        "system": SYSTEM_GUARDRAIL_PROMPT,
        "user": user_msg,
    }
