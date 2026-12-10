"""Temperature-aware Remaining Shelf-Life (RSL) estimation."""

from food_spoilage.shelf_life.rsl import (
    DEFAULT_Q10,
    DEFAULT_RSL_BASE_HOURS,
    DEFAULT_T_REF_C,
    RSLResult,
    compute_spoilage_probability,
    estimate_rsl_batch,
    estimate_rsl_single,
)

__all__ = [
    "DEFAULT_Q10",
    "DEFAULT_RSL_BASE_HOURS",
    "DEFAULT_T_REF_C",
    "RSLResult",
    "compute_spoilage_probability",
    "estimate_rsl_batch",
    "estimate_rsl_single",
]

