"""Dataset indexing, corruption quarantine, metadata logging, and fast deduplication."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from food_spoilage.datasets.labeling import validate_stage_label
from food_spoilage.exceptions import DatasetIntegrityError, InvalidInputError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

DEFAULT_FOLDER_STAGE_ALIASES: dict[str, int] = {
    "0": 0,
    "stage_0": 0,
    "stage0": 0,
    "fresh": 0,
    "1": 1,
    "stage_1": 1,
    "stage1": 1,
    "consume_soon": 1,
    "consumesoon": 1,
    "2": 2,
    "stage_2": 2,
    "stage2": 2,
    "early_spoilage": 2,
    "earlyspoilage": 2,
    "3": 3,
    "stage_3": 3,
    "stage3": 3,
    "spoiled": 3,
    "rotten": 3,
}

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_sha256(file_path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    path = Path(file_path)
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(file_path: str | Path, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    if hash_size != 8:
        raise InvalidInputError("Only hash_size=8 (64-bit dHash) is currently supported.")
    path = Path(file_path)
    try:
        with Image.open(path) as img:
            gray = img.convert("L").resize(
                (hash_size + 1, hash_size),
                resample=Image.Resampling.BILINEAR,
            )
            pixels = np.asarray(gray, dtype=np.int16)
    except (UnidentifiedImageError, OSError) as exc:
        raise DatasetIntegrityError(f"Unreadable image '{path}': {exc}") from exc

    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return bit-level Hamming distance between two integer perceptual hashes."""
    return (int(hash_a) ^ int(hash_b)).bit_count()


def cluster_near_duplicates(
    records: pd.DataFrame,
    hamming_threshold: int = 6,
) -> pd.DataFrame:
    """Assign `phash_cluster_id`, `is_exact_duplicate`, and atomic `group_id`.

    Uses a vectorized byte-XOR lookup table so clustering thousands of images completes
    in fractions of a second.
    """
    if records.empty:
        raise DatasetIntegrityError("Cannot deduplicate an empty manifest.")
    if "sha256" not in records.columns or "dhash" not in records.columns:
        raise DatasetIntegrityError("Manifest must include 'sha256' and 'dhash' columns.")

    df = records.copy().reset_index(drop=True)
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # 1. Exact SHA-256 duplicates
    seen_sha: dict[str, int] = {}
    is_exact_dup: list[bool] = []
    for idx, sha in enumerate(df["sha256"].tolist()):
        if sha in seen_sha:
            union(idx, seen_sha[sha])
            is_exact_dup.append(True)
        else:
            seen_sha[sha] = idx
            is_exact_dup.append(False)
    df["is_exact_duplicate"] = is_exact_dup

    # 2. Vectorized perceptual near-duplicate clustering
    if hamming_threshold >= 0 and n > 1:
        raw_hashes = [
            int(h, 16) if isinstance(h, str) else int(h)
            for h in df["dhash"].tolist()
        ]
        u64 = np.array(raw_hashes, dtype=np.uint64)
        bytes_view = u64.view(np.uint8).reshape(n, 8)
        for i in range(n - 1):
            xor_bytes = np.bitwise_xor(bytes_view[i + 1 :], bytes_view[i])
            dists = _POPCOUNT_LUT[xor_bytes].sum(axis=1)
            matches = np.where(dists <= hamming_threshold)[0]
            for offset in matches:
                union(i, i + 1 + int(offset))

    roots = [find(i) for i in range(n)]
    unique_roots = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    df["phash_cluster_id"] = [f"cluster_{unique_roots[r]:06d}" for r in roots]

    if "specimen_group_id" in df.columns and df["specimen_group_id"].notna().any():
        spec_vals = df["specimen_group_id"].fillna("").astype(str).tolist()
        spec_map: dict[str, int] = {}
        for idx, spec in enumerate(spec_vals):
            if spec:
                if spec in spec_map:
                    union(idx, spec_map[spec])
                else:
                    spec_map[spec] = idx
        merged_roots = [find(i) for i in range(n)]
        merged_map = {r: idx for idx, r in enumerate(sorted(set(merged_roots)))}
        df["group_id"] = [f"grp_{merged_map[r]:06d}" for r in merged_roots]
    else:
        df["group_id"] = df["phash_cluster_id"]

    return df


def _resolve_stage_from_folder(folder_name: str, aliases: dict[str, int]) -> int | None:
    key = folder_name.strip().lower().replace("-", "_").replace(" ", "_")
    return aliases.get(key)


def build_manifest_from_directory(
    root_dir: str | Path,
    class_aliases: dict[str, int] | None = None,
    hamming_threshold: int = 6,
    drop_exact_duplicates: bool = True,
    output_csv: str | Path | None = None,
    metadata_out: str | Path | None = None,
    provenance: dict[str, Any] | None = None,
    allowed_extensions: Iterable[str] = IMAGE_EXTENSIONS,
) -> pd.DataFrame:
    """Scan a class-organized folder, quarantine corrupt files, deduplicate, and record metadata."""
    root = Path(root_dir)
    if not root.is_dir():
        raise DatasetIntegrityError(f"Dataset directory does not exist: {root}")

    aliases = {**DEFAULT_FOLDER_STAGE_ALIASES, **(class_aliases or {})}
    exts = {e.lower() for e in allowed_extensions}
    rows: list[dict[str, object]] = []
    corrupted_files: list[dict[str, str]] = []
    skipped_non_image: list[str] = []

    for img_path in sorted(root.rglob("*")):
        if not img_path.is_file():
            continue
        if img_path.suffix.lower() not in exts:
            skipped_non_image.append(str(img_path.name))
            continue

        rel_parts = img_path.relative_to(root).parts
        if len(rel_parts) < 2:
            continue

        stage_folder = rel_parts[-2]
        stage_label = _resolve_stage_from_folder(stage_folder, aliases)
        if stage_label is None:
            raise DatasetIntegrityError(
                f"Cannot map folder '{stage_folder}' for image '{img_path}' to stage 0..3."
            )
        validate_stage_label(stage_label)

        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                width, height = im.size
                img_mode = im.mode
            sha = compute_sha256(img_path)
            dhash = compute_dhash(img_path)
        except (UnidentifiedImageError, OSError, DatasetIntegrityError) as exc:
            corrupted_files.append({"filename": img_path.name, "error": str(exc)})
            continue

        food_cat = rel_parts[0] if len(rel_parts) >= 3 else "unspecified"
        resolved = img_path.resolve()
        try:
            stored_path = resolved.relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            stored_path = str(resolved)
        rows.append(
            {
                "image_id": sha[:16],
                "image_path": stored_path,
                "food_category": food_cat,
                "raw_label": stage_folder,
                "stage_label": int(stage_label),
                "width": int(width),
                "height": int(height),
                "color_mode": str(img_mode),
                "sha256": sha,
                "dhash": f"{dhash:016x}",
                "specimen_group_id": "",
                "source_dataset": (provenance or {}).get("dataset_name", root.name),
                "annotation_source": "folder_label",
            }
        )

    if not rows:
        raise DatasetIntegrityError(f"No valid images discovered in {root}")

    raw_df = pd.DataFrame(rows)
    clustered = cluster_near_duplicates(raw_df, hamming_threshold=hamming_threshold)
    exact_dup_count = int(clustered["is_exact_duplicate"].sum())

    if drop_exact_duplicates:
        final_df = clustered[~clustered["is_exact_duplicate"]].reset_index(drop=True)
    else:
        final_df = clustered

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        final_df.to_csv(out_path, index=False)

    if metadata_out is not None:
        meta_path = Path(metadata_out)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        dim_counts = Counter(zip(final_df["width"].tolist(), final_df["height"].tolist()))
        meta_payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance or {"dataset_name": root.name},
            "total_valid_before_dedup": int(len(raw_df)),
            "exact_duplicates_removed": exact_dup_count if drop_exact_duplicates else 0,
            "final_image_count": int(len(final_df)),
            "unique_groups": int(final_df["group_id"].nunique()),
            "unique_phash_clusters": int(final_df["phash_cluster_id"].nunique()),
            "corrupted_files_quarantined": len(corrupted_files),
            "corrupted_details": corrupted_files[:50],
            "skipped_non_image_files": len(skipped_non_image),
            "class_distribution": {
                str(k): int(v) for k, v in final_df["stage_label"].value_counts().sort_index().items()
            },
            "food_category_distribution": {
                str(k): int(v) for k, v in final_df["food_category"].value_counts().sort_index().items()
            },
            "image_dimensions_top10": [
                {"width": int(w), "height": int(h), "count": int(c)}
                for (w, h), c in dim_counts.most_common(10)
            ],
        }
        with meta_path.open("w", encoding="utf-8") as handle:
            json.dump(meta_payload, handle, indent=2)

    return final_df
