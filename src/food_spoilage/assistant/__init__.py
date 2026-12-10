"""Future Phase 8 Ollama AI Assistant architectural boundary and prompt grounding contract."""

from food_spoilage.assistant.contract import (
    GroundedAssistantConfig,
    build_grounded_assistant_prompt,
    extract_grounded_facts,
)

__all__ = [
    "GroundedAssistantConfig",
    "build_grounded_assistant_prompt",
    "extract_grounded_facts",
]
