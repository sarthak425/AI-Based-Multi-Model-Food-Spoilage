"""Tests for Phase 8 grounded Ollama assistant prompt contract."""

from __future__ import annotations

import pytest

from food_spoilage.assistant.contract import (
    GroundedAssistantConfig,
    build_grounded_assistant_prompt,
    extract_grounded_facts,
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
