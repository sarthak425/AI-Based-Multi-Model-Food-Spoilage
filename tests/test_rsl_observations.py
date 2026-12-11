"""Tests for food-specific RSL priors, storage observation logging, and gated regression."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from food_spoilage.exceptions import InvalidInputError
from food_spoilage.shelf_life.observations import (
    MIN_REGRESSION_OBSERVATIONS,
    load_storage_observations,
    record_storage_observation,
    summarize_storage_observations,
    train_and_evaluate_rsl_regressor,
)
from food_spoilage.shelf_life.rsl import estimate_rsl_single, list_food_rsl_profiles


def test_food_category_rsl_profiles_and_validation() -> None:
    profiles = list_food_rsl_profiles()
    assert "generic" in profiles
    assert "strawberry" in profiles
    assert "banana" in profiles
    assert "potato" in profiles

    probs = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    straw = estimate_rsl_single(probs, t_amb_celsius=4.0, food_category="strawberry")
    assert math.isclose(straw.rsl_hours, 72.0, rel_tol=1e-6)
    assert straw.validation_status == "heuristic_category_prior"
    assert straw.assumptions["food_category"] == "strawberry"

    banana = estimate_rsl_single(probs, t_amb_celsius=13.0, food_category="banana")
    assert math.isclose(banana.rsl_hours, 120.0, rel_tol=1e-6)

    with pytest.raises(InvalidInputError):
        estimate_rsl_single(probs, t_amb_celsius=4.0, food_category="nonexistent_fruit_xyz")


def test_storage_observations_data_gate_and_cv_regression(tmp_path: Path) -> None:
    json_path = tmp_path / "obs.json"
    csv_path = tmp_path / "obs.csv"
    reg_path = tmp_path / "regressor.json"

    assert load_storage_observations(json_path) == []
    empty_summary = summarize_storage_observations([])
    assert empty_summary["total_records"] == 0
    assert empty_summary["validation_status"] == "heuristic_unvalidated"

    # Log 5 observations -> strictly blocked from training empirical regressor
    for i in range(5):
        record_storage_observation(
            specimen_id=f"sp_{i}",
            food_category="tomato",
            predicted_stage=i % 3,
            p_spoil=0.05 * i,
            storage_temp_celsius=10.0 + i,
            observed_remaining_hours=120.0 - 20.0 * (i % 3),
            endpoint_definition="50% surface softness",
            json_path=json_path,
            csv_path=csv_path,
        )

    obs5 = load_storage_observations(json_path)
    assert len(obs5) == 5
    blocked = train_and_evaluate_rsl_regressor(obs5, min_samples=MIN_REGRESSION_OBSERVATIONS, output_path=reg_path)
    assert blocked["trained"] is False
    assert blocked["validation_status"] == "insufficient_ground_truth_data"
    assert not reg_path.exists()

    summary5 = summarize_storage_observations(obs5)
    assert summary5["heuristic_validation"]["mae_hours"] >= 0.0
    assert summary5["heuristic_validation"]["rmse_hours"] >= 0.0

    # Add 12 more distinct records (17 total >= 15) -> CV Ridge training activates and computes MAE/RMSE
    for j in range(12):
        stage = j % 4
        temp = 4.0 + (j % 5) * 4.0
        obs_h = max(0.0, (180.0 - 50.0 * stage) - 2.5 * temp)
        record_storage_observation(
            specimen_id=f"sp_extra_{j}",
            food_category="strawberry" if j % 2 == 0 else "apple",
            predicted_stage=stage,
            p_spoil=0.1 * stage,
            storage_temp_celsius=temp,
            observed_remaining_hours=obs_h,
            endpoint_definition="visible mold threshold",
            json_path=json_path,
            csv_path=csv_path,
        )

    obs17 = load_storage_observations(json_path)
    trained = train_and_evaluate_rsl_regressor(obs17, min_samples=15, output_path=reg_path)
    assert trained["trained"] is True
    assert trained["validation_status"] == "cross_validated_empirical_regressor"
    assert trained["cv_mae_hours"] >= 0.0
    assert trained["cv_rmse_hours"] >= trained["cv_mae_hours"]
    assert reg_path.is_file()
    assert csv_path.is_file()
