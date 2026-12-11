"""Tests for Phase 8 grounded Ollama assistant prompt contract."""

from __future__ import annotations

import pytest

from food_spoilage.assistant.contract import (
    GroundedAssistantConfig,
    build_grounded_assistant_prompt,
    extract_grounded_facts,
)
from food_spoilage.assistant.service import (
    answer_grounded_question,
    build_deterministic_grounded_reply,
)
from food_spoilage.exceptions import InvalidInputError


def test_grounded_assistant_prompt_preserves_backend_facts() -> None:
    cfg = GroundedAssistantConfig()
    assert cfg.enabled is False

    payload = {
        "filename": "sample.png",
        "predicted_stage": 1,
        "predicted_label": "Consume Soon (50-79%)",
        "fused_probabilities": {"Fresh (80-100%)": 0.2, "Consume Soon (50-79%)": 0.5, "Early Spoilage (20-49%)": 0.2, "Spoiled (<20%)": 0.1},
        "top_confidence": 0.5,
        "fused_entropy_bits": 1.76,
        "review_required": True,
        "rsl_hours": 42.0,
        "rsl_days": 1.75,
        "t_amb_celsius": 14.0,
    }
    facts = extract_grounded_facts(payload)
    assert facts["rsl_hours"] == 42.0

    prompt = build_grounded_assistant_prompt(payload, "Why was manual review flagged?")
    assert "NEVER invent" in prompt["system"]
    assert "1.76" in prompt["user"]
    assert "Consume Soon (50-79%)" in prompt["user"]

    with pytest.raises(InvalidInputError):
        build_grounded_assistant_prompt({}, "Hello")
    with pytest.raises(InvalidInputError):
        build_grounded_assistant_prompt(payload, "   ")


def test_grounded_chat_service_offline_fallback_and_mocked_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "filename": "banana.png",
        "predicted_stage": 1,
        "predicted_label": "Consume Soon (50-79%)",
        "fused_probabilities": {
            "Fresh (80-100%)": 0.2,
            "Consume Soon (50-79%)": 0.5,
            "Early Spoilage (20-49%)": 0.2,
            "Spoiled (<20%)": 0.1,
        },
        "top_confidence": 0.5,
        "fused_entropy_bits": 1.76,
        "normalized_uncertainty": 0.88,
        "dynamic_weights": {"efficientnet_b0": 0.35, "mobilenet_v2": 0.32, "densenet121": 0.33},
        "review_required": True,
        "review_reason": "fused entropy > 1.25 bits",
        "rsl_hours": 42.0,
        "rsl_days": 1.75,
        "t_amb_celsius": 14.0,
        "food_category": "banana",
    }

    offline = answer_grounded_question(
        "Explain RSL assumptions and uncertainty",
        prediction_payload=payload,
        try_ollama=False,
    )
    assert offline["source"] == "deterministic_grounded_fallback"
    assert offline["ollama_reachable"] is False
    assert "42.0 hours" in offline["reply"]
    assert "HEURISTIC ESTIMATE" in offline["reply"]

    no_payload = build_deterministic_grounded_reply(None, "How does Grad-CAM++ work?")
    assert "No image analysis result is currently selected" in no_payload

    with pytest.raises(InvalidInputError):
        answer_grounded_question("   ", prediction_payload=payload, try_ollama=False)

    # Simulate reachable Ollama daemon and model call cleanly without live daemon dependency
    import food_spoilage.assistant.service as svc

    monkeypatch.setattr(
        svc,
        "check_ollama_health",
        lambda base_url="http://127.0.0.1:11434", timeout=1.5: {
            "reachable": True,
            "base_url": base_url,
            "models": ["llama3.1:8b"],
            "error": None,
        },
    )
    monkeypatch.setattr(
        svc,
        "query_ollama_chat",
        lambda messages, cfg: f"Mocked Ollama grounded reply ({cfg.model_name}): Stage 1 confidence 0.50.",
    )
    live = answer_grounded_question(
        "Why did the ensemble predict Stage 1?",
        prediction_payload=payload,
        try_ollama=True,
    )
    assert live["source"] == "ollama_local"
    assert live["ollama_reachable"] is True
    assert live["model"] == "llama3.1:8b"
    assert "Stage 1" in live["reply"]
