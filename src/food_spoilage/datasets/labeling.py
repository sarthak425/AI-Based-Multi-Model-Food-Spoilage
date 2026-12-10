"""Four-stage freshness labeling protocol and canonical class definitions.

Canonical class order shared identically across datasets, training, API, and frontend:
- Stage 0: Fresh (80-100%)
- Stage 1: Consume Soon (50-79%)
- Stage 2: Early Spoilage (20-49%)
- Stage 3: Spoiled (<20%)

Important scope rule (Priority 1, Item 2 & Priority 3, Item 10):
These categories describe visible RGB surface appearance only and NEVER certify
microbiological safety ("safe" vs "unsafe" to eat).
"""

from __future__ import annotations

from food_spoilage.constants import (
    CLASS_ORDER,
    STAGE_BANDS,
    STAGE_NAMES,
    STAGE_VISUAL_RUBRICS,
    get_class_metadata,
)
from food_spoilage.exceptions import InvalidInputError


def validate_stage_label(label: int) -> int:
    """Validate that an integer stage label lies in {0, 1, 2, 3}."""
    if isinstance(label, bool) or not isinstance(label, int):
        raise InvalidInputError(f"Stage label must be an integer, got {type(label).__name__}.")
    if label not in STAGE_NAMES:
        raise InvalidInputError(f"Stage label must be in {{0, 1, 2, 3}}, got {label}.")
    return label


def freshness_percent_to_stage(freshness_pct: float) -> int:
    """Map continuous freshness percentage [0, 100] to the canonical four stages.

    Continuous half-open intervals eliminate integer-rounding gaps:
    - [80.0, 100.0] -> Stage 0 (Fresh)
    - [50.0, 80.0)  -> Stage 1 (Consume Soon)
    - [20.0, 50.0)  -> Stage 2 (Early Spoilage)
    - [0.0, 20.0)   -> Stage 3 (Spoiled)
    """
    if isinstance(freshness_pct, bool) or not isinstance(freshness_pct, (int, float)):
        raise InvalidInputError("freshness_pct must be numeric.")
    val = float(freshness_pct)
    if val < 0.0 or val > 100.0 or val != val:
        raise InvalidInputError(f"freshness_pct must lie in [0, 100], got {freshness_pct}.")
    if val >= 80.0:
        return 0
    if val >= 50.0:
        return 1
    if val >= 20.0:
        return 2
    return 3


def longitudinal_time_to_freshness_percent(
    elapsed_hours: float,
    total_spoil_hours: float,
) -> float:
    """Convert longitudinal observation age to remaining freshness percentage."""
    if total_spoil_hours <= 0.0:
        raise InvalidInputError(f"total_spoil_hours must be > 0, got {total_spoil_hours}.")
    if elapsed_hours < 0.0:
        raise InvalidInputError(f"elapsed_hours cannot be negative, got {elapsed_hours}.")
    pct = 100.0 * max(0.0, 1.0 - (elapsed_hours / total_spoil_hours))
    return min(100.0, pct)
