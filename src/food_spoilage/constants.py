"""Canonical domain constants shared identically across datasets, models, API, and frontend."""

from __future__ import annotations

CLASS_ORDER: tuple[int, ...] = (0, 1, 2, 3)

STAGE_NAMES: dict[int, str] = {
    0: "Fresh (80-100%)",
    1: "Consume Soon (50-79%)",
    2: "Early Spoilage (20-49%)",
    3: "Spoiled (<20%)",
}

STAGE_BANDS: dict[int, tuple[float, float]] = {
    0: (80.0, 100.0),
    1: (50.0, 80.0),
    2: (20.0, 50.0),
    3: (0.0, 20.0),
}

STAGE_VISUAL_RUBRICS: dict[int, str] = {
    0: "Intact natural peel/skin color and sheen, firm contour, zero visible lesions or mold.",
    1: "Early aging or mild dulling/superficial spotting (<15% surface), no soft rot or mold.",
    2: "Progressive localized bruising, dark patches, or shriveling (~15-45% surface).",
    3: "Widespread dark rot (>45% surface), visible fungal mold, exudate, or tissue collapse.",
}


def get_class_metadata() -> list[dict[str, object]]:
    """Return canonical stage metadata shared with API endpoints and frontend UI."""
    return [
        {
            "index": idx,
            "name": STAGE_NAMES[idx],
            "freshness_band_percent": list(STAGE_BANDS[idx]),
            "visual_rubric": STAGE_VISUAL_RUBRICS[idx],
        }
        for idx in CLASS_ORDER
    ]
