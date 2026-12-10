"""Temperature-aware Remaining Shelf-Life (RSL) estimation and validation helpers.

Implements the exact Q10 equation without silent modification:

    RSL = RSL_base(S_pred) * (1 - p_spoil) * Q10^((T_ref - T_amb) / 10)

Scope and Scientific Disclaimers (Priority 3, Items 9 & 10):
- T_amb is a manual software input (not an IoT/hardware sensor reading).
- When observed ground-truth remaining shelf-life data are absent, RSL outputs are
  explicitly labeled `heuristic_unvalidated` and must NOT be presented as a
  validated shelf-life prediction or food-safety guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch
from scipy.stats import spearmanr

from food_spoilage.exceptions import InvalidInputError

DEFAULT_RSL_BASE_HOURS: tuple[float, float, float, float] = (168.0, 72.0, 24.0, 0.0)
DEFAULT_Q10: float = 2.1
DEFAULT_T_REF_C: float = 4.0
ABSOLUTE_ZERO_C: float = -273.15

RSL_FORMULA_STR: str = "RSL = RSL_base(S_pred) * (1 - p_spoil) * Q10^((T_ref - T_amb) / 10)"
RSL_HEURISTIC_BADGE: str = "HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED"
RSL_HEURISTIC_DISCLOSURE = (
    "HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED: Uses generic baseline hours "
    "(168/72/24/0h at 4°C) and Q10=2.1 kinetics; estimates are not validated across commodities, "
    "cannot establish microbiological food safety, and are not guaranteed expiration dates."
)


def build_rsl_assumptions(
    predicted_stage: int,
    rsl_base_stage_hours: float,
    p_spoil: float,
    t_amb_celsius: float,
    temperature_factor: float,
    rsl_hours: float,
    rsl_base_hours: Sequence[float] = DEFAULT_RSL_BASE_HOURS,
    q10: float = DEFAULT_Q10,
    t_ref_celsius: float = DEFAULT_T_REF_C,
    validation_status: str = "heuristic_unvalidated",
) -> dict[str, Any]:
    """Build complete transparent assumptions & disclosure dictionary for API/UI/PDF reports."""
    return {
        "formula": RSL_FORMULA_STR,
        "heuristic_banner": (
            "Empirically Validated"
            if validation_status == "empirically_validated"
            else RSL_HEURISTIC_BADGE
        ),
        "predicted_stage": int(predicted_stage),
        "rsl_base_stage_hours": float(rsl_base_stage_hours),
        "rsl_base_hours_table": [float(v) for v in rsl_base_hours],
        "p_spoil": float(p_spoil),
        "q10": float(q10),
        "t_ref_celsius": float(t_ref_celsius),
        "t_amb_celsius": float(t_amb_celsius),
        "temperature_factor": float(temperature_factor),
        "rsl_hours": float(rsl_hours),
        "rsl_days": float(rsl_hours / 24.0),
        "temperature_input_mode": "manual_software_entry",
        "validation_status": validation_status,
        "disclosure": RSL_HEURISTIC_DISCLOSURE,
        "limitations": [
            "Stage baselines (168h, 72h, 24h, 0h at 4°C) are modeling assumptions, not commodity-specific lab measurements.",
            "Q10 = 2.1 is a configurable kinetic parameter and varies across produce species and storage atmospheres.",
            "Actual shelf life depends on humidity, packaging, cultivar, chilling injury, and microbial load.",
            "RGB images cannot detect invisible pathogens or guarantee food safety or expiration dates.",
        ],
    }


@dataclass
class RSLResult:
    """Single-sample RSL output with intermediate terms, validation status, and warnings."""

    predicted_stage: int
    rsl_base_hours: float
    p_spoil: float
    t_amb_celsius: float
    temperature_factor: float
    rsl_hours: float
    warnings: list[str]
    rsl_days: float = 0.0
    validation_status: str = "heuristic_unvalidated"
    assumptions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rsl_days = float(self.rsl_hours / 24.0)


def _validate_probabilities(fused_probs: torch.Tensor) -> torch.Tensor:
    if not isinstance(fused_probs, torch.Tensor):
        raise InvalidInputError("fused_probs must be a torch.Tensor.")
    if fused_probs.ndim not in (1, 2) or fused_probs.shape[-1] != 4:
        raise InvalidInputError(
            f"Expected fused_probs shape (4,) or (B, 4), got {tuple(fused_probs.shape)}."
        )
    if not torch.isfinite(fused_probs).all():
        raise InvalidInputError("fused_probs contains NaN or Inf values.")

    p = fused_probs.float()
    if (p < -1e-6).any() or (p > 1.0 + 1e-6).any():
        raise InvalidInputError("fused_probs values must lie within [0, 1].")
    sums = p.sum(dim=-1)
    if not torch.allclose(sums, torch.ones_like(sums), atol=1e-4):
        raise InvalidInputError("fused_probs must sum to 1.0 along class dimension.")
    return p.clamp(0.0, 1.0)


def compute_spoilage_probability(fused_probs: torch.Tensor) -> torch.Tensor:
    """Compute p_spoil = P_fused[Stage 2] + P_fused[Stage 3]."""
    p = _validate_probabilities(fused_probs)
    return (p[..., 2] + p[..., 3]).clamp(0.0, 1.0)


def _validate_temperature_tensor(
    t_amb: float | torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(t_amb, (int, float)) and not isinstance(t_amb, bool):
        temp = torch.full((batch_size,), float(t_amb), dtype=torch.float32, device=device)
    elif isinstance(t_amb, torch.Tensor):
        if t_amb.ndim == 0:
            temp = t_amb.float().to(device).repeat(batch_size)
        elif t_amb.ndim == 1 and t_amb.shape[0] == batch_size:
            temp = t_amb.float().to(device)
        else:
            raise InvalidInputError(
                f"Expected t_amb scalar or shape ({batch_size},), got {tuple(t_amb.shape)}."
            )
    else:
        raise InvalidInputError(f"Unsupported ambient temperature type: {type(t_amb).__name__}")

    if not torch.isfinite(temp).all():
        raise InvalidInputError("Ambient temperature t_amb contains NaN or Inf.")
    if (temp < ABSOLUTE_ZERO_C).any():
        raise InvalidInputError(
            f"Ambient temperature cannot be below absolute zero ({ABSOLUTE_ZERO_C} °C)."
        )
    return temp


def estimate_rsl_batch(
    fused_probs: torch.Tensor,
    predicted_stages: torch.Tensor | None = None,
    t_amb_celsius: float | torch.Tensor = DEFAULT_T_REF_C,
    rsl_base_hours: Sequence[float] = DEFAULT_RSL_BASE_HOURS,
    q10: float = DEFAULT_Q10,
    t_ref_celsius: float = DEFAULT_T_REF_C,
    biological_warning_min_c: float = 0.0,
    biological_warning_max_c: float = 50.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[list[str]]]:
    """Vectorized temperature-aware RSL estimation for a batch `(B, 4)`."""
    p = _validate_probabilities(fused_probs)
    if p.ndim == 1:
        p = p.unsqueeze(0)
    batch_size = p.shape[0]

    if len(rsl_base_hours) != 4 or any(float(v) < 0.0 for v in rsl_base_hours):
        raise InvalidInputError("rsl_base_hours must have 4 non-negative baseline values.")
    if q10 <= 0.0:
        raise InvalidInputError(f"Q10 must be strictly positive, got {q10}.")

    if predicted_stages is None:
        stages = torch.argmax(p, dim=-1)
    else:
        if not isinstance(predicted_stages, torch.Tensor):
            raise InvalidInputError("predicted_stages must be a torch.Tensor.")
        if predicted_stages.ndim == 0 and batch_size == 1:
            stages = predicted_stages.view(1).to(device=p.device, dtype=torch.long)
        elif predicted_stages.shape == (batch_size,):
            stages = predicted_stages.to(device=p.device, dtype=torch.long)
        else:
            raise InvalidInputError(
                f"predicted_stages must have shape ({batch_size},), got {tuple(predicted_stages.shape)}."
            )
        if (stages < 0).any() or (stages > 3).any():
            raise InvalidInputError("predicted_stages values must lie in {0, 1, 2, 3}.")

    temp = _validate_temperature_tensor(t_amb_celsius, batch_size=batch_size, device=p.device)
    base_lookup = torch.tensor(list(rsl_base_hours), dtype=torch.float32, device=p.device)
    rsl_base = base_lookup[stages]

    p_spoil = (p[:, 2] + p[:, 3]).clamp(0.0, 1.0)
    temp_factor = torch.pow(
        torch.tensor(float(q10), dtype=torch.float32, device=p.device),
        (float(t_ref_celsius) - temp) / 10.0,
    )
    rsl_hours = rsl_base * (1.0 - p_spoil) * temp_factor

    warnings_per_sample: list[list[str]] = []
    for i in range(batch_size):
        w: list[str] = []
        t_val = float(temp[i].item())
        base_val = float(rsl_base[i].item())
        rsl_val = float(rsl_hours[i].item())
        if t_val < biological_warning_min_c:
            w.append(
                f"Sub-zero/chilling ambient temperature ({t_val:.2f} °C < {biological_warning_min_c:.1f} °C): "
                "Q10=2.1 does not model freezing phase changes or chilling injury."
            )
        if t_val > biological_warning_max_c:
            w.append(
                f"High ambient temperature ({t_val:.2f} °C > {biological_warning_max_c:.1f} °C): "
                "Q10=2.1 kinetics may be unreliable under thermal denaturation."
            )
        if rsl_val > base_val and base_val > 0.0:
            w.append(
                f"Estimated RSL ({rsl_val:.2f} h) exceeds stage baseline ({base_val:.1f} h) because "
                f"T_amb ({t_val:.2f} °C) < T_ref ({t_ref_celsius:.1f} °C)."
            )
        warnings_per_sample.append(w)

    return rsl_hours, p_spoil, temp_factor, warnings_per_sample


def estimate_rsl_single(
    fused_probs: torch.Tensor,
    t_amb_celsius: float = DEFAULT_T_REF_C,
    predicted_stage: int | None = None,
    rsl_base_hours: Sequence[float] = DEFAULT_RSL_BASE_HOURS,
    q10: float = DEFAULT_Q10,
    t_ref_celsius: float = DEFAULT_T_REF_C,
    validation_status: str = "heuristic_unvalidated",
) -> RSLResult:
    """Estimate RSL for a single `(4,)` or `(1, 4)` fused probability distribution."""
    p = _validate_probabilities(fused_probs)
    if p.ndim == 2:
        if p.shape[0] != 1:
            raise InvalidInputError("estimate_rsl_single expects a single sample.")
        p = p.squeeze(0)

    stage_tensor = (
        None
        if predicted_stage is None
        else torch.tensor([predicted_stage], dtype=torch.long, device=p.device)
    )
    rsl_h, p_spoil, temp_factor, warns = estimate_rsl_batch(
        fused_probs=p.unsqueeze(0),
        predicted_stages=stage_tensor,
        t_amb_celsius=t_amb_celsius,
        rsl_base_hours=rsl_base_hours,
        q10=q10,
        t_ref_celsius=t_ref_celsius,
    )
    stage_idx = int(torch.argmax(p).item()) if predicted_stage is None else int(predicted_stage)
    rsl_h_val = float(rsl_h[0].item())
    p_spoil_val = float(p_spoil[0].item())
    temp_f_val = float(temp_factor[0].item())
    base_stage_val = float(rsl_base_hours[stage_idx])
    return RSLResult(
        predicted_stage=stage_idx,
        rsl_base_hours=base_stage_val,
        p_spoil=p_spoil_val,
        t_amb_celsius=float(t_amb_celsius),
        temperature_factor=temp_f_val,
        rsl_hours=rsl_h_val,
        rsl_days=float(rsl_h_val / 24.0),
        warnings=warns[0],
        validation_status=validation_status,
        assumptions=build_rsl_assumptions(
            predicted_stage=stage_idx,
            rsl_base_stage_hours=base_stage_val,
            p_spoil=p_spoil_val,
            t_amb_celsius=float(t_amb_celsius),
            temperature_factor=temp_f_val,
            rsl_hours=rsl_h_val,
            rsl_base_hours=rsl_base_hours,
            q10=q10,
            t_ref_celsius=t_ref_celsius,
            validation_status=validation_status,
        ),
    )


def evaluate_rsl_predictions(
    predicted_hours: Sequence[float] | np.ndarray,
    observed_hours: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Compute regression validation metrics (MAE, RMSE, bias, Spearman r) against observed hours."""
    pred = np.asarray(predicted_hours, dtype=np.float64)
    obs = np.asarray(observed_hours, dtype=np.float64)
    if pred.shape != obs.shape or pred.ndim != 1 or len(pred) == 0:
        raise InvalidInputError("predicted_hours and observed_hours must be non-empty 1D arrays of equal length.")
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(obs))):
        raise InvalidInputError("RSL regression inputs must be finite.")

    err = pred - obs
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    spearman_val: float | None = None
    if len(pred) >= 3 and np.std(pred) > 1e-12 and np.std(obs) > 1e-12:
        spearman_val = float(spearmanr(pred, obs).statistic)

    return {
        "n_samples": int(len(pred)),
        "mae_hours": mae,
        "rmse_hours": rmse,
        "mean_bias_hours": bias,
        "spearman_r": spearman_val,
    }
