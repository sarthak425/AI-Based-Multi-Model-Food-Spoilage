"""Tests for temperature-aware Remaining Shelf-Life (RSL) equation and boundaries."""

from __future__ import annotations

import math

import pytest
import torch

from food_spoilage.exceptions import InvalidInputError
from food_spoilage.shelf_life.rsl import (
    compute_spoilage_probability,
    estimate_rsl_batch,
    estimate_rsl_single,
)


def test_rsl_exact_research_equation_cases() -> None:
    # Stage 0, p_spoil = 0, T = 4°C -> 168.0 h (7.0 days)
    res0 = estimate_rsl_single(torch.tensor([1.0, 0.0, 0.0, 0.0]), t_amb_celsius=4.0)
    assert math.isclose(res0.rsl_hours, 168.0, rel_tol=1e-6)
    assert math.isclose(res0.rsl_days, 7.0, rel_tol=1e-6)
    assert res0.assumptions["heuristic_banner"] == "HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED"
    assert "formula" in res0.assumptions
    assert len(res0.assumptions["limitations"]) >= 3
    assert res0.warnings == []

    # Stage 0, p_spoil = 0, T = 14°C -> 168.0 * 2.1^(-1) = 80.0 h
    res0_warm = estimate_rsl_single(torch.tensor([1.0, 0.0, 0.0, 0.0]), t_amb_celsius=14.0)
    assert math.isclose(res0_warm.rsl_hours, 80.0, rel_tol=1e-5)

    # Stage 1, P=[0.1, 0.7, 0.15, 0.05], p_spoil=0.20, T=4°C -> 72 * 0.8 = 57.6 h
    res1 = estimate_rsl_single(torch.tensor([0.1, 0.7, 0.15, 0.05]), t_amb_celsius=4.0)
    assert res1.predicted_stage == 1
    assert math.isclose(res1.p_spoil, 0.20, rel_tol=1e-6)
    assert math.isclose(res1.rsl_hours, 57.6, rel_tol=1e-5)

    # Stage 2, P=[0.0, 0.1, 0.6, 0.3], p_spoil=0.9, T=24°C -> 24 * 0.1 * 2.1^(-2)
    res2 = estimate_rsl_single(torch.tensor([0.0, 0.1, 0.6, 0.3]), t_amb_celsius=24.0)
    assert res2.predicted_stage == 2
    expected2 = 24.0 * 0.1 * (2.1 ** -2.0)
    assert math.isclose(res2.rsl_hours, expected2, rel_tol=1e-5)

    # Stage 3 always returns 0 hours regardless of temperature
    res3 = estimate_rsl_single(torch.tensor([0.0, 0.0, 0.1, 0.9]), t_amb_celsius=-10.0)
    assert res3.predicted_stage == 3
    assert math.isclose(res3.rsl_hours, 0.0, abs_tol=1e-7)


def test_rsl_boundary_warnings_and_batch_mode() -> None:
    probs = torch.tensor(
        [
            [0.9, 0.1, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.9],
        ],
        dtype=torch.float32,
    )
    temps = torch.tensor([-5.0, 55.0], dtype=torch.float32)
    rsl, p_spoil, factor, warnings = estimate_rsl_batch(probs, t_amb_celsius=temps)

    assert rsl.shape == (2,)
    assert p_spoil.shape == (2,)
    assert factor.shape == (2,)
    assert rsl[0].item() > 168.0  # Unclamped Q10 equation preserved
    assert math.isclose(rsl[1].item(), 0.0, abs_tol=1e-7)
    assert any("Sub-zero" in w for w in warnings[0])
    assert any("exceeds stage baseline" in w for w in warnings[0])
    assert any("High ambient temperature" in w for w in warnings[1])


def test_rsl_invalid_inputs() -> None:
    with pytest.raises(InvalidInputError):
        compute_spoilage_probability(torch.tensor([0.5, 0.5, 0.5, 0.5]))
    with pytest.raises(InvalidInputError):
        estimate_rsl_single(torch.tensor([1.0, 0.0, 0.0, 0.0]), t_amb_celsius=math.nan)
    with pytest.raises(InvalidInputError):
        estimate_rsl_single(torch.tensor([1.0, 0.0, 0.0, 0.0]), t_amb_celsius=-300.0)

