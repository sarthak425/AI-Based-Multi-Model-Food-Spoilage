"""Ollama Food Spoilage AI Assistant grounded strictly on backend CNN/RSL payloads."""

from food_spoilage.assistant.contract import (
    GroundedAssistantConfig,
    build_grounded_assistant_prompt,
    extract_grounded_facts,
)
from food_spoilage.assistant.service import (
    answer_grounded_question,
    build_deterministic_grounded_reply,
    check_ollama_health,
)

__all__ = [
    "GroundedAssistantConfig",
    "answer_grounded_question",
    "build_deterministic_grounded_reply",
    "build_grounded_assistant_prompt",
    "check_ollama_health",
    "extract_grounded_facts",
]
