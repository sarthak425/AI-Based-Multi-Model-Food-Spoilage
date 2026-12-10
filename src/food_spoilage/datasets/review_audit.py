"""Non-destructive Stage 1 & Stage 2 Manual Review Queue and Ambiguity Audit utilities.

Addresses Phase 3 (Sections 3.2 & 3.3 of v0.2.0 specification):
- Never mutates `master_manifest.csv` or `splits.csv` original dataset labels.
- Maintains an independent review ledger (`manual_reviews.json` / `manual_reviews.csv`) with full
  chronological `correction_history`, reviewer attribution, and review status (`pending` | `approved` | `corrected`).
- Audits held-out splits to quantify Stage 1 vs Stage 2 confusion, high-entropy predictions,
  low-confidence predictions, inter-model disagreements, and potential dataset labeling errors.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from food_spoilage.config import AppConfig
from food_spoilage.constants import STAGE_NAMES
from food_spoilage.datasets.dataset import FoodSpoilageDataset
from food_spoilage.datasets.labeling import validate_stage_label
from food_spoilage.ensemble.calibration import apply_temperature_scaling
from food_spoilage.ensemble.fusion import UncertaintyAwareEnsemble
from food_spoilage.evaluation.metrics import compute_classification_metrics
from food_spoilage.exceptions import DatasetIntegrityError, InvalidInputError
from food_spoilage.math_utils.information_theory import compute_normalized_entropy
from food_spoilage.preprocessing.transforms import build_eval_transform
from food_spoilage.utils.device import resolve_device

DEFAULT_REVIEW_QUEUE_CSV = Path("data/manifests/manual_review_queue.csv")
DEFAULT_MANUAL_REVIEWS_JSON = Path("data/manifests/manual_reviews.json")
DEFAULT_MANUAL_REVIEWS_CSV = Path("data/manifests/manual_reviews.csv")
DEFAULT_AMBIGUITY_AUDIT_JSON = Path("outputs/evaluation/ambiguity_audit.json")


def load_manual_reviews(reviews_json: str | Path = DEFAULT_MANUAL_REVIEWS_JSON) -> dict[str, dict[str, Any]]:
    """Load persisted non-destructive review decisions keyed by `image_id`."""
    path = Path(reviews_json)
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict):
            return {}
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetIntegrityError(f"Failed to read manual review ledger {path}: {exc}") from exc


def save_manual_reviews(
    ledger: Mapping[str, Mapping[str, Any]],
    reviews_json: str | Path = DEFAULT_MANUAL_REVIEWS_JSON,
    reviews_csv: str | Path = DEFAULT_MANUAL_REVIEWS_CSV,
) -> tuple[Path, Path]:
    """Persist review decisions cleanly to separate JSON (with history) and flat CSV ledgers."""
    json_path = Path(reviews_json)
    csv_path = Path(reviews_csv)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(ledger, handle, indent=2, sort_keys=True)

    rows: list[dict[str, Any]] = []
    for image_id in sorted(ledger.keys()):
        entry = ledger[image_id]
        rows.append(
            {
                "image_id": image_id,
                "image_path": entry.get("image_path", ""),
                "raw_label": entry.get("raw_label", ""),
                "original_stage_label": entry.get("original_stage_label"),
                "original_stage_name": entry.get("original_stage_name", ""),
                "reviewed_stage_label": entry.get("reviewed_stage_label"),
                "reviewed_stage_name": entry.get("reviewed_stage_name", ""),
                "review_status": entry.get("review_status", "pending"),
                "reviewer_id": entry.get("reviewer_id", ""),
                "review_notes": entry.get("review_notes", ""),
                "reviewed_at_utc": entry.get("reviewed_at_utc", ""),
                "history_count": len(entry.get("correction_history", [])),
                "correction_history_json": json.dumps(entry.get("correction_history", [])),
            }
        )

    cols = [
        "image_id",
        "image_path",
        "raw_label",
        "original_stage_label",
        "original_stage_name",
        "reviewed_stage_label",
        "reviewed_stage_name",
        "review_status",
        "reviewer_id",
        "review_notes",
        "reviewed_at_utc",
        "history_count",
        "correction_history_json",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(csv_path, index=False)
    return json_path, csv_path


def record_manual_review(
    image_id: str,
    reviewed_stage_label: int,
    reviewer_id: str = "authorized_reviewer",
    review_notes: str = "",
    splits_path: str | Path = "data/manifests/splits.csv",
    queue_csv: str | Path = DEFAULT_REVIEW_QUEUE_CSV,
    reviews_json: str | Path = DEFAULT_MANUAL_REVIEWS_JSON,
    reviews_csv: str | Path = DEFAULT_MANUAL_REVIEWS_CSV,
) -> dict[str, Any]:
    """Approve or correct an image stage in the separate review ledger without touching original manifests."""
    validated_stage = validate_stage_label(reviewed_stage_label)
    reviewer_clean = str(reviewer_id).strip()
    if not reviewer_clean:
        raise InvalidInputError("reviewer_id must be a non-empty string.")

    splits_file = Path(splits_path)
    if not splits_file.is_file():
        raise DatasetIntegrityError(f"Splits manifest not found at {splits_file}.")
    splits_df = pd.read_csv(splits_file)
    match = splits_df[splits_df["image_id"].astype(str) == str(image_id)]
    if match.empty:
        raise InvalidInputError(f"image_id '{image_id}' was not found in dataset manifest.")

    row = match.iloc[0]
    orig_stage = int(row["stage_label"])
    orig_name = STAGE_NAMES[orig_stage]
    new_name = STAGE_NAMES[validated_stage]
    action = "approved" if validated_stage == orig_stage else "corrected"
    now_iso = datetime.now(timezone.utc).isoformat()

    ledger = load_manual_reviews(reviews_json)
    existing = ledger.get(str(image_id), {})
    history = list(existing.get("correction_history", []))
    prev_stage = existing.get("reviewed_stage_label", orig_stage)

    history.append(
        {
            "timestamp_utc": now_iso,
            "reviewer_id": reviewer_clean,
            "previous_stage_label": int(prev_stage) if prev_stage is not None else orig_stage,
            "reviewed_stage_label": validated_stage,
            "action": action,
            "notes": str(review_notes).strip(),
        }
    )

    updated = {
        "image_id": str(image_id),
        "image_path": str(row.get("image_path", "")),
        "raw_label": str(row.get("raw_label", "")),
        "original_stage_label": orig_stage,
        "original_stage_name": orig_name,
        "reviewed_stage_label": validated_stage,
        "reviewed_stage_name": new_name,
        "review_status": action,
        "reviewer_id": reviewer_clean,
        "review_notes": str(review_notes).strip(),
        "reviewed_at_utc": now_iso,
        "correction_history": history,
    }
    ledger[str(image_id)] = updated
    save_manual_reviews(ledger, reviews_json=reviews_json, reviews_csv=reviews_csv)

    # Keep cached queue CSV synchronized if it exists
    q_path = Path(queue_csv)
    if q_path.is_file():
        q_df = pd.read_csv(q_path, dtype={"reviewed_stage_name": "string", "reviewer_id": "string", "review_notes": "string", "reviewed_at_utc": "string", "correction_history_json": "string"})
        for col in ("review_status", "reviewed_stage_name", "reviewer_id", "review_notes", "reviewed_at_utc", "correction_history_json"):
            if col in q_df.columns:
                q_df[col] = q_df[col].astype("object")
        mask = q_df["image_id"].astype(str) == str(image_id)
        if mask.any():
            q_df.loc[mask, "review_status"] = action
            q_df.loc[mask, "reviewed_stage_label"] = validated_stage
            q_df.loc[mask, "reviewed_stage_name"] = new_name
            q_df.loc[mask, "reviewer_id"] = reviewer_clean
            q_df.loc[mask, "review_notes"] = updated["review_notes"]
            q_df.loc[mask, "reviewed_at_utc"] = now_iso
            q_df.loc[mask, "correction_history_json"] = json.dumps(history)
            q_df.to_csv(q_path, index=False)

    return updated


def compute_ambiguity_and_review_queue(
    models: Mapping[str, nn.Module],
    splits_df: pd.DataFrame,
    cfg: AppConfig,
    target_splits: Sequence[str] = ("val", "test"),
    temperatures: Mapping[str, float] | None = None,
    queue_csv: str | Path | None = DEFAULT_REVIEW_QUEUE_CSV,
    audit_json: str | Path | None = DEFAULT_AMBIGUITY_AUDIT_JSON,
    reviews_json: str | Path = DEFAULT_MANUAL_REVIEWS_JSON,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate trained models across specified splits to generate ambiguity audit and review queue."""
    if splits_df.empty:
        raise DatasetIntegrityError("splits_df cannot be empty.")

    sub_df = splits_df[splits_df["split"].isin(list(target_splits))].reset_index(drop=True)
    if sub_df.empty:
        raise DatasetIntegrityError(f"No records found for target_splits={list(target_splits)}.")

    device = resolve_device(cfg.project.device)
    model_names = list(cfg.models.backbones)
    ordered = {name: models[name].to(device).eval() for name in model_names}
    ensemble = UncertaintyAwareEnsemble(ordered, eps=cfg.ensemble.eps).to(device).eval()

    ds = FoodSpoilageDataset(sub_df, transform=build_eval_transform(cfg.data))
    loader = DataLoader(
        ds,
        batch_size=cfg.training.micro_batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=bool(cfg.data.pin_memory and device.type == "cuda"),
    )

    logits_buf: dict[str, list[torch.Tensor]] = {n: [] for n in model_names}
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            for n in model_names:
                logits_buf[n].append(ordered[n](images).detach().cpu())

    logits_by_model = {n: torch.cat(chunks, dim=0) for n, chunks in logits_buf.items()}
    eval_logits = (
        apply_temperature_scaling(logits_by_model, temperatures)
        if temperatures is not None
        else logits_by_model
    )
    ens_pred = ensemble.fuse_from_logits(eval_logits)

    fused_probs = ens_pred.fused_probs.numpy()
    equal_probs = ens_pred.equal_probs.numpy()
    fused_ent = compute_normalized_entropy(ens_pred.fused_probs).numpy() * math.log2(4.0)
    norm_uncert = compute_normalized_entropy(ens_pred.fused_probs).numpy()

    ledger = load_manual_reviews(reviews_json)
    ent_thresh = cfg.ensemble.abstention_entropy_threshold if cfg.ensemble.abstention_entropy_threshold is not None else 1.25
    conf_thresh = cfg.ensemble.abstention_min_confidence if cfg.ensemble.abstention_min_confidence is not None else 0.45

    y_true = sub_df["stage_label"].astype(int).to_numpy()
    y_pred = ens_pred.predicted_stages.numpy()
    y_equal = ens_pred.equal_predicted_stages.numpy()

    indiv_stages_by_model = {
        n: torch.argmax(ens_pred.probs_by_model[n], dim=-1).numpy() for n in model_names
    }
    indiv_confs_by_model = {
        n: ens_pred.probs_by_model[n].max(dim=-1).values.numpy() for n in model_names
    }

    records: list[dict[str, Any]] = []
    high_entropy_count = 0
    low_conf_count = 0
    disagreement_count = 0
    misclassified_count = 0
    stage1_or_2_count = 0
    potential_error_count = 0
    potential_errors: list[dict[str, Any]] = []

    for i in range(len(sub_df)):
        row = sub_df.iloc[i]
        img_id = str(row.get("image_id", f"idx_{i}"))
        true_lbl = int(y_true[i])
        pred_lbl = int(y_pred[i])
        eq_lbl = int(y_equal[i])
        raw_lbl = str(row.get("raw_label", ""))
        top_conf = float(np.max(fused_probs[i]))
        h_val = float(fused_ent[i])
        u_val = float(norm_uncert[i])

        per_model_stages = {n: int(indiv_stages_by_model[n][i]) for n in model_names}
        per_model_confs = {n: float(indiv_confs_by_model[n][i]) for n in model_names}
        has_disagreement = len(set(per_model_stages.values())) > 1
        is_high_entropy = h_val > ent_thresh
        is_low_conf = top_conf < conf_thresh
        is_misclassified = pred_lbl != true_lbl
        is_mild_stage = (true_lbl in (1, 2)) or (raw_lbl == "Mild")
        is_stage1_2_swap = (true_lbl in (1, 2)) and (pred_lbl in (1, 2)) and (true_lbl != pred_lbl)
        is_potential_err = is_misclassified and top_conf >= 0.70

        if is_mild_stage:
            stage1_or_2_count += 1
        if is_high_entropy:
            high_entropy_count += 1
        if is_low_conf:
            low_conf_count += 1
        if has_disagreement:
            disagreement_count += 1
        if is_misclassified:
            misclassified_count += 1

        reasons: list[str] = []
        if has_disagreement:
            reasons.append("model_disagreement")
        if is_stage1_2_swap:
            reasons.append("stage1_stage2_confusion")
        if is_misclassified:
            reasons.append("misclassified")
        if is_high_entropy:
            reasons.append("high_entropy")
        if is_low_conf:
            reasons.append("low_confidence")
        if is_mild_stage:
            reasons.append("stage1_or_stage2_reconciled")

        if is_potential_err:
            potential_error_count += 1
            if len(potential_errors) < 25:
                potential_errors.append(
                    {
                        "image_id": img_id,
                        "image_path": str(row.get("image_path", "")),
                        "raw_label": raw_lbl,
                        "original_stage_label": true_lbl,
                        "ensemble_pred_stage": pred_lbl,
                        "top_confidence": round(top_conf, 4),
                        "fused_entropy_bits": round(h_val, 4),
                    }
                )

        if not reasons:
            continue

        rev = ledger.get(img_id, {})
        priority_score = (
            (4 if has_disagreement else 0)
            + (3 if is_misclassified else 0)
            + (2 if (is_high_entropy or is_low_conf) else 0)
            + (1 if is_mild_stage else 0)
        )
        records.append(
            {
                "priority_score": priority_score,
                "image_id": img_id,
                "image_path": str(row.get("image_path", "")),
                "split": str(row.get("split", "")),
                "specimen_group_id": str(row.get("specimen_group_id", "")),
                "food_category": str(row.get("food_category", "")),
                "raw_label": raw_lbl,
                "original_stage_label": true_lbl,
                "original_stage_name": STAGE_NAMES[true_lbl],
                "progression_score": float(row.get("progression_score", 0.5)),
                "annotation_source": str(row.get("annotation_source", "")),
                "efficientnet_b0_pred": per_model_stages.get("efficientnet_b0", -1),
                "mobilenet_v2_pred": per_model_stages.get("mobilenet_v2", -1),
                "densenet121_pred": per_model_stages.get("densenet121", -1),
                "individual_predictions_json": json.dumps(
                    {
                        n: {"stage": per_model_stages[n], "confidence": round(per_model_confs[n], 4)}
                        for n in model_names
                    }
                ),
                "ensemble_pred_stage": pred_lbl,
                "ensemble_pred_label": STAGE_NAMES[pred_lbl],
                "equal_weight_pred_stage": eq_lbl,
                "top_confidence": round(top_conf, 6),
                "fused_entropy_bits": round(h_val, 6),
                "normalized_uncertainty": round(u_val, 6),
                "model_disagreement": has_disagreement,
                "priority_reasons": ";".join(reasons),
                "review_status": rev.get("review_status", "pending"),
                "reviewed_stage_label": rev.get("reviewed_stage_label", ""),
                "reviewed_stage_name": rev.get("reviewed_stage_name", ""),
                "reviewer_id": rev.get("reviewer_id", ""),
                "review_notes": rev.get("review_notes", ""),
                "reviewed_at_utc": rev.get("reviewed_at_utc", ""),
                "correction_history_json": json.dumps(rev.get("correction_history", [])),
            }
        )

    queue_df = pd.DataFrame(records)
    if not queue_df.empty:
        queue_df = queue_df.sort_values(
            by=["priority_score", "fused_entropy_bits"],
            ascending=[False, False],
        ).reset_index(drop=True)

    cls_metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=fused_probs,
        num_classes=cfg.data.num_classes,
        class_names=cfg.data.class_names,
    )
    cm = cls_metrics["confusion_matrix"]
    stage1_row = cm[1]
    stage2_row = cm[2]

    pending_cnt = int((queue_df["review_status"] == "pending").sum()) if not queue_df.empty else 0
    approved_cnt = int((queue_df["review_status"] == "approved").sum()) if not queue_df.empty else 0
    corrected_cnt = int((queue_df["review_status"] == "corrected").sum()) if not queue_df.empty else 0

    audit_report: dict[str, Any] = {
        "splits_audited": list(target_splits),
        "total_audited_samples": int(len(sub_df)),
        "calibrated": temperatures is not None,
        "confusion_matrix": cm,
        "per_class_metrics": cls_metrics["per_class"],
        "stage1_vs_stage2_confusion": {
            "stage1_true_total": int(sum(stage1_row)),
            "stage1_predicted_as": {STAGE_NAMES[c]: int(stage1_row[c]) for c in range(4)},
            "stage2_true_total": int(sum(stage2_row)),
            "stage2_predicted_as": {STAGE_NAMES[c]: int(stage2_row[c]) for c in range(4)},
            "stage1_stage2_cross_swap_count": int(stage1_row[2] + stage2_row[1]),
            "stage1_2_collapsed_to_stage0_count": int(stage1_row[0] + stage2_row[0]),
        },
        "ambiguity_statistics": {
            "stage1_and_stage2_count": stage1_or_2_count,
            "high_entropy_count": high_entropy_count,
            "high_entropy_rate": high_entropy_count / max(len(sub_df), 1),
            "low_confidence_count": low_conf_count,
            "low_confidence_rate": low_conf_count / max(len(sub_df), 1),
            "disagreement_count": disagreement_count,
            "disagreement_rate": disagreement_count / max(len(sub_df), 1),
            "misclassified_count": misclassified_count,
            "error_rate": misclassified_count / max(len(sub_df), 1),
            "potential_labeling_error_count": potential_error_count,
            "potential_labeling_errors_sample": potential_errors,
        },
        "review_summary": {
            "total_queue_candidates": int(len(queue_df)),
            "pending_count": pending_cnt,
            "approved_count": approved_cnt,
            "corrected_count": corrected_cnt,
            "non_destructive_ledger_exists": Path(reviews_json).is_file(),
        },
    }

    if queue_csv is not None:
        q_path = Path(queue_csv)
        q_path.parent.mkdir(parents=True, exist_ok=True)
        queue_df.to_csv(q_path, index=False)

    if audit_json is not None:
        a_path = Path(audit_json)
        a_path.parent.mkdir(parents=True, exist_ok=True)
        with a_path.open("w", encoding="utf-8") as handle:
            json.dump(audit_report, handle, indent=2)

    return queue_df, audit_report
