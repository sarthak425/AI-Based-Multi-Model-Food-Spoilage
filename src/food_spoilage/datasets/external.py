"""External & user-collected food dataset ingestion, leakage screening, and standalone evaluation.

Implements Section 2 (External Dataset Validation & Per-Category Evaluation) without ever
mixing external evaluation frames into FruQ-DB training splits:
- Supports class-organized directories (`stage_0..3` or `<food_category>/stage_0..3`)
  and CSV manifests (`image_path, stage_label, [food_category, raw_label]`).
- Screens exact SHA-256 hashes and 64-bit dHash Hamming distances against the primary
  `splits.csv` training set to prevent cross-dataset leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import torch
from torch.utils.data import DataLoader

from food_spoilage.config import AppConfig
from food_spoilage.datasets.dataset import FoodSpoilageDataset
from food_spoilage.datasets.ingestion import (
    DEFAULT_FOLDER_STAGE_ALIASES,
    build_manifest_from_directory,
    compute_dhash,
    compute_sha256,
    hamming_distance,
)
from food_spoilage.datasets.labeling import STAGE_NAMES, validate_stage_label
from food_spoilage.evaluation.evaluator import evaluate_ensemble_on_loader
from food_spoilage.exceptions import DatasetIntegrityError, InvalidInputError
from food_spoilage.models.registry import load_checkpoint
from food_spoilage.preprocessing.transforms import build_eval_transform
from food_spoilage.utils.device import resolve_device


def _parse_dhash(val: Any) -> int:
    if isinstance(val, int):
        return int(val)
    s = str(val).strip()
    if s.startswith(("0x", "0X")):
        return int(s, 16)
    return int(s, 16)


def screen_external_against_reference(
    external_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    hamming_threshold: int = 6,
    drop_leaked: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Detect and optionally drop exact SHA-256 or near-duplicate dHash overlap vs reference splits."""
    train_ref = (
        reference_df[reference_df["split"] == "train"]
        if "split" in reference_df.columns
        else reference_df
    )
    ref_shas = set(train_ref["sha256"].astype(str).tolist()) if "sha256" in train_ref.columns else set()
    ref_dhashes = [_parse_dhash(h) for h in train_ref["dhash"].tolist()] if "dhash" in train_ref.columns else []

    exact_matches: list[str] = []
    near_matches: list[str] = []
    keep_mask: list[bool] = []

    for _, row in external_df.iterrows():
        sha = str(row["sha256"])
        dh = _parse_dhash(row["dhash"])
        is_exact = sha in ref_shas
        is_near = False
        if not is_exact and hamming_threshold >= 0 and ref_dhashes:
            for ref_h in ref_dhashes:
                if hamming_distance(dh, ref_h) <= hamming_threshold:
                    is_near = True
                    break
        img_id = str(row.get("image_id", sha[:16]))
        if is_exact:
            exact_matches.append(img_id)
        if is_near:
            near_matches.append(img_id)
        keep_mask.append(not (is_exact or is_near))

    cleaned = (
        external_df[keep_mask].reset_index(drop=True)
        if drop_leaked
        else external_df.reset_index(drop=True)
    )
    audit = {
        "external_input_count": int(len(external_df)),
        "train_reference_count": int(len(train_ref)),
        "exact_sha256_overlap_count": len(exact_matches),
        "near_duplicate_dhash_overlap_count": len(near_matches),
        "hamming_threshold": int(hamming_threshold),
        "dropped_leaked_samples": int(len(external_df) - len(cleaned)) if drop_leaked else 0,
        "retained_external_count": int(len(cleaned)),
        "zero_leakage_verified": len(cleaned) > 0 and (drop_leaked or (len(exact_matches) == 0 and len(near_matches) == 0)),
    }
    return cleaned, audit


def load_external_manifest_from_csv(
    csv_path: str | Path,
    food_category_fallback: str = "external_custom",
) -> pd.DataFrame:
    """Validate an external CSV manifest (`image_path`, `stage_label`, optional `food_category`)."""
    p = Path(csv_path)
    if not p.is_file():
        raise DatasetIntegrityError(f"External manifest CSV does not exist: {p}")
    raw_df = pd.read_csv(p)
    if "image_path" not in raw_df.columns or "stage_label" not in raw_df.columns:
        raise InvalidInputError("External manifest CSV must contain 'image_path' and 'stage_label' columns.")

    rows: list[dict[str, Any]] = []
    for _, row in raw_df.iterrows():
        img_p = Path(str(row["image_path"]))
        if not img_p.is_file():
            raise DatasetIntegrityError(f"External image file missing: {img_p}")
        stage = int(row["stage_label"])
        validate_stage_label(stage)
        sha = str(row["sha256"]) if "sha256" in raw_df.columns else compute_sha256(img_p)
        dh = str(row["dhash"]) if "dhash" in raw_df.columns else f"{compute_dhash(img_p):016x}"
        cat = str(row["food_category"]).strip() if "food_category" in raw_df.columns else food_category_fallback
        rows.append(
            {
                "image_id": str(row.get("image_id", sha[:16])),
                "image_path": str(img_p),
                "food_category": cat or food_category_fallback,
                "raw_label": str(row.get("raw_label", STAGE_NAMES[stage])),
                "stage_label": stage,
                "stage_name": STAGE_NAMES[stage],
                "sha256": sha,
                "dhash": dh,
            }
        )
    if not rows:
        raise DatasetIntegrityError("External manifest CSV contains zero rows.")
    return pd.DataFrame(rows)


def evaluate_external_dataset(
    cfg: AppConfig,
    input_dir: str | Path | None = None,
    manifest_csv: str | Path | None = None,
    reference_splits_path: str | Path | None = None,
    checkpoint_paths: Mapping[str, str | Path] | None = None,
    output_dir: str | Path = Path("outputs/evaluation/external"),
    provenance: dict[str, Any] | None = None,
    drop_leaked: bool = True,
) -> dict[str, Any]:
    """Load, leakage-screen, and evaluate all models + ensembles on an external dataset."""
    if input_dir is None and manifest_csv is None:
        raise InvalidInputError("Provide either input_dir or manifest_csv for external evaluation.")

    if input_dir is not None:
        ext_df = build_manifest_from_directory(
            root_dir=input_dir,
            class_aliases=DEFAULT_FOLDER_STAGE_ALIASES,
            hamming_threshold=cfg.data.phash_hamming_threshold,
            drop_exact_duplicates=True,
            provenance=provenance,
        )
    else:
        assert manifest_csv is not None
        ext_df = load_external_manifest_from_csv(manifest_csv)

    leakage_audit: dict[str, Any] | None = None
    ref_path = Path(reference_splits_path) if reference_splits_path is not None else Path(cfg.data.splits_path)
    if ref_path.is_file():
        ref_df = pd.read_csv(ref_path)
        ext_df, leakage_audit = screen_external_against_reference(
            ext_df,
            ref_df,
            hamming_threshold=cfg.data.phash_hamming_threshold,
            drop_leaked=drop_leaked,
        )
    if ext_df.empty:
        raise DatasetIntegrityError("Zero valid non-leaked external images remain after screening.")

    device = resolve_device(cfg.project.device)
    base_out = Path(cfg.project.output_dir)
    models = {}
    for name in cfg.models.backbones:
        ckpt = (
            Path(checkpoint_paths[name])
            if checkpoint_paths and name in checkpoint_paths
            else (base_out / name / "checkpoints" / f"best_{name}.pt")
        )
        m, _ = load_checkpoint(ckpt, device=device, expected_backbone=name)
        models[name] = m

    ext_ds = FoodSpoilageDataset(ext_df, transform=build_eval_transform(cfg.data))
    ext_loader = DataLoader(
        ext_ds,
        batch_size=cfg.training.micro_batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ext_df.to_csv(out_path / "external_manifest.csv", index=False)

    # Evaluate independently without fitting new temperatures on external test data
    report = evaluate_ensemble_on_loader(
        models=models,
        loader=ext_loader,
        cfg=cfg,
        output_dir=out_path,
        run_benchmarks=False,
        val_loader=None,
        test_df=ext_df,
        run_robustness=False,
        run_gradcam_examples=True,
        run_mc_dropout=True,
    )
    report["external_provenance"] = provenance or {
        "dataset_name": Path(str(input_dir or manifest_csv)).name,
        "source_type": "directory" if input_dir is not None else "csv_manifest",
    }
    report["cross_dataset_leakage_audit"] = leakage_audit

    out_json = out_path / "external_evaluation_report.json"
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report
