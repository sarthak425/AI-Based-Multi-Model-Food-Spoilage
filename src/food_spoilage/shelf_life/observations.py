"""Storage observation records, spoilage endpoints, and data-gated RSL regression.

Implements Section 6 of the improvement specification:
- Logs genuine observed storage endpoint durations alongside predicted stage,
  p_spoil, storage temperature, food category, and endpoint criteria.
- Computes honest MAE and RMSE comparing heuristic baselines vs. observed endpoints.
- Fits and cross-validates an empirical Ridge regression model ONLY when sufficient
  genuine observed records (`>= min_samples`, default 15) exist — never fabricates
  training rows or marks heuristic baselines as validated without observations.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from food_spoilage.exceptions import InvalidInputError
from food_spoilage.shelf_life.rsl import (
    ABSOLUTE_ZERO_C,
    evaluate_rsl_predictions,
    resolve_food_rsl_profile,
)

DEFAULT_STORAGE_OBSERVATIONS_JSON = Path("data/manifests/storage_observations.json")
DEFAULT_STORAGE_OBSERVATIONS_CSV = Path("data/manifests/storage_observations.csv")
DEFAULT_RSL_REGRESSOR_JSON = Path("outputs/shelf_life/rsl_regressor.json")
MIN_REGRESSION_OBSERVATIONS = 15


def load_storage_observations(
    json_path: str | Path = DEFAULT_STORAGE_OBSERVATIONS_JSON,
) -> list[dict[str, Any]]:
    """Load persisted storage observation records cleanly (empty list if none logged yet)."""
    p = Path(json_path)
    if not p.is_file():
        return []
    try:
        with p.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_storage_observations(
    records: list[dict[str, Any]],
    json_path: str | Path = DEFAULT_STORAGE_OBSERVATIONS_JSON,
    csv_path: str | Path = DEFAULT_STORAGE_OBSERVATIONS_CSV,
) -> None:
    """Persist storage observations cleanly to JSON and CSV ledgers."""
    jp = Path(json_path)
    cp = Path(csv_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    cp.parent.mkdir(parents=True, exist_ok=True)

    with jp.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2)

    fieldnames = [
        "observation_id",
        "specimen_id",
        "food_category",
        "predicted_stage",
        "p_spoil",
        "storage_temp_celsius",
        "predicted_heuristic_hours",
        "observed_remaining_hours",
        "endpoint_definition",
        "observer_id",
        "notes",
        "recorded_at_utc",
    ]
    with cp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k, "") for k in fieldnames})


def compute_heuristic_hours_for_record(
    food_category: str,
    predicted_stage: int,
    p_spoil: float,
    storage_temp_celsius: float,
) -> float:
    """Compute exact Q10 baseline heuristic hours matching rsl.py profile."""
    prof = resolve_food_rsl_profile(food_category)
    base_h = float(prof["rsl_base_hours"][int(predicted_stage)])
    q10 = float(prof["q10"])
    t_ref = float(prof["t_ref_celsius"])
    temp_factor = q10 ** ((t_ref - float(storage_temp_celsius)) / 10.0)
    return float(base_h * (1.0 - float(p_spoil)) * temp_factor)


def record_storage_observation(
    specimen_id: str,
    food_category: str,
    predicted_stage: int,
    p_spoil: float,
    storage_temp_celsius: float,
    observed_remaining_hours: float,
    endpoint_definition: str,
    observer_id: str = "research_observer",
    notes: str = "",
    predicted_heuristic_hours: float | None = None,
    json_path: str | Path = DEFAULT_STORAGE_OBSERVATIONS_JSON,
    csv_path: str | Path = DEFAULT_STORAGE_OBSERVATIONS_CSV,
) -> dict[str, Any]:
    """Validate and append a real longitudinal storage endpoint observation."""
    clean_specimen = str(specimen_id).strip()
    clean_endpoint = str(endpoint_definition).strip()
    if not clean_specimen:
        raise InvalidInputError("specimen_id cannot be empty.")
    if not clean_endpoint:
        raise InvalidInputError("endpoint_definition cannot be empty (e.g., '50% surface decay').")
    if predicted_stage not in (0, 1, 2, 3):
        raise InvalidInputError(f"predicted_stage must be in {{0,1,2,3}}, got {predicted_stage}.")
    if not (0.0 <= float(p_spoil) <= 1.0) or not np.isfinite(float(p_spoil)):
        raise InvalidInputError(f"p_spoil must lie in [0, 1], got {p_spoil}.")
    if not np.isfinite(float(storage_temp_celsius)) or float(storage_temp_celsius) < ABSOLUTE_ZERO_C:
        raise InvalidInputError(f"Invalid storage_temp_celsius: {storage_temp_celsius}.")
    if not np.isfinite(float(observed_remaining_hours)) or float(observed_remaining_hours) < 0.0:
        raise InvalidInputError(f"observed_remaining_hours must be finite and >= 0, got {observed_remaining_hours}.")

    prof = resolve_food_rsl_profile(food_category)
    cat_slug = str(prof["category"])
    heur_h = (
        float(predicted_heuristic_hours)
        if predicted_heuristic_hours is not None
        else compute_heuristic_hours_for_record(
            food_category=cat_slug,
            predicted_stage=int(predicted_stage),
            p_spoil=float(p_spoil),
            storage_temp_celsius=float(storage_temp_celsius),
        )
    )

    records = load_storage_observations(json_path)
    ts = datetime.now(timezone.utc)
    obs_id = f"obs_{len(records) + 1:04d}_{ts.strftime('%Y%m%d%H%M%S')}"
    record = {
        "observation_id": obs_id,
        "specimen_id": clean_specimen,
        "food_category": cat_slug,
        "predicted_stage": int(predicted_stage),
        "p_spoil": float(p_spoil),
        "storage_temp_celsius": float(storage_temp_celsius),
        "predicted_heuristic_hours": float(heur_h),
        "observed_remaining_hours": float(observed_remaining_hours),
        "endpoint_definition": clean_endpoint,
        "observer_id": str(observer_id).strip() or "research_observer",
        "notes": str(notes).strip(),
        "recorded_at_utc": ts.isoformat(),
    }
    records.append(record)
    save_storage_observations(records, json_path=json_path, csv_path=csv_path)
    return record


def summarize_storage_observations(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize logged storage endpoint records and evaluate heuristic MAE/RMSE."""
    n = len(records)
    if n == 0:
        return {
            "total_records": 0,
            "categories": {},
            "heuristic_validation": None,
            "validation_status": "heuristic_unvalidated",
            "note": (
                "No real longitudinal storage endpoint records have been logged yet; "
                "all RSL outputs remain unvalidated heuristics."
            ),
        }

    pred_h = np.array([float(r["predicted_heuristic_hours"]) for r in records], dtype=np.float64)
    obs_h = np.array([float(r["observed_remaining_hours"]) for r in records], dtype=np.float64)
    eval_metrics = evaluate_rsl_predictions(pred_h, obs_h)

    cats: dict[str, int] = {}
    for r in records:
        c = str(r.get("food_category", "generic"))
        cats[c] = cats.get(c, 0) + 1

    return {
        "total_records": int(n),
        "categories": cats,
        "mean_observed_hours": float(np.mean(obs_h)),
        "mean_heuristic_hours": float(np.mean(pred_h)),
        "heuristic_validation": eval_metrics,
        "validation_status": "preliminary_paired_records" if n < MIN_REGRESSION_OBSERVATIONS else "sufficient_for_regression",
    }


def _featurize_observations(
    records: list[dict[str, Any]],
    category_vocab: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Convert observation records into strictly numeric features + targets."""
    feature_names = [
        "predicted_stage",
        "p_spoil",
        "storage_temp_celsius",
        "heuristic_rsl_hours",
        *[f"cat_{c}" for c in category_vocab],
    ]
    rows: list[list[float]] = []
    targets: list[float] = []
    for r in records:
        cat = str(r.get("food_category", "generic"))
        row = [
            float(r["predicted_stage"]),
            float(r["p_spoil"]),
            float(r["storage_temp_celsius"]),
            float(r["predicted_heuristic_hours"]),
            *[1.0 if cat == c else 0.0 for c in category_vocab],
        ]
        rows.append(row)
        targets.append(float(r["observed_remaining_hours"]))
    return np.asarray(rows, dtype=np.float64), np.asarray(targets, dtype=np.float64), feature_names


def train_and_evaluate_rsl_regressor(
    records: list[dict[str, Any]],
    min_samples: int = MIN_REGRESSION_OBSERVATIONS,
    random_seed: int = 42,
    output_path: str | Path | None = DEFAULT_RSL_REGRESSOR_JSON,
) -> dict[str, Any]:
    """Train & cross-validate empirical Ridge RSL regressor ONLY when enough real observations exist."""
    n = len(records)
    if n < int(min_samples):
        return {
            "trained": False,
            "validation_status": "insufficient_ground_truth_data",
            "required_min_samples": int(min_samples),
            "available_samples": int(n),
            "message": (
                f"Empirical RSL regression requires at least {min_samples} genuine observed "
                f"spoilage endpoint records (currently {n}). Remaining shelf-life outputs stay labeled heuristic."
            ),
        }

    category_vocab = sorted({str(r.get("food_category", "generic")) for r in records})
    x_mat, y_vec, feat_names = _featurize_observations(records, category_vocab)
    if float(np.std(y_vec)) < 1e-8:
        return {
            "trained": False,
            "validation_status": "degenerate_constant_targets",
            "available_samples": int(n),
            "message": "Observed remaining hours show zero variance; cannot fit regression.",
        }

    n_splits = min(5, max(2, n // 3))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    oof_preds = np.zeros(n, dtype=np.float64)
    for train_idx, val_idx in kf.split(x_mat):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_mat[train_idx])
        x_va = scaler.transform(x_mat[val_idx])
        model = Ridge(alpha=1.0, random_state=random_seed)
        model.fit(x_tr, y_vec[train_idx])
        oof_preds[val_idx] = np.clip(model.predict(x_va), 0.0, None)

    cv_mae = float(mean_absolute_error(y_vec, oof_preds))
    cv_rmse = float(np.sqrt(mean_squared_error(y_vec, oof_preds)))
    cv_r2 = float(r2_score(y_vec, oof_preds))

    heur_vec = np.asarray([float(r["predicted_heuristic_hours"]) for r in records], dtype=np.float64)
    heur_mae = float(mean_absolute_error(y_vec, heur_vec))
    heur_rmse = float(np.sqrt(mean_squared_error(y_vec, heur_vec)))

    # Fit final portable linear artifact on full real observation set
    full_scaler = StandardScaler()
    x_scaled = full_scaler.fit_transform(x_mat)
    final_model = Ridge(alpha=1.0, random_state=random_seed)
    final_model.fit(x_scaled, y_vec)

    artifact = {
        "trained": True,
        "model_type": "StandardScaler+Ridge(alpha=1.0)",
        "validation_status": "cross_validated_empirical_regressor",
        "n_samples": int(n),
        "cv_folds": int(n_splits),
        "cv_mae_hours": cv_mae,
        "cv_rmse_hours": cv_rmse,
        "cv_r2": cv_r2,
        "heuristic_mae_hours": heur_mae,
        "heuristic_rmse_hours": heur_rmse,
        "feature_names": feat_names,
        "category_vocab": category_vocab,
        "scaler_mean": [float(v) for v in full_scaler.mean_],
        "scaler_scale": [float(v) for v in full_scaler.scale_],
        "coefficients": [float(v) for v in final_model.coef_],
        "intercept": float(final_model.intercept_),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as handle:
            json.dump(artifact, handle, indent=2)
    return artifact
