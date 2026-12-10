"""Dataset indexing, image integrity checks, and SHA-256 + dHash deduplication."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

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
    """Assign `phash_cluster_id` and `is_exact_duplicate` across a manifest DataFrame.

    Exact byte duplicates (matching `sha256`) and perceptual near-duplicates
    (dHash Hamming distance <= `hamming_threshold` within the same class or globally)
    are grouped into the same cluster via Union-Find so they never leak across splits.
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

    # 2. Perceptual near-duplicates
    hashes = [int(h) for h in df["dhash"].tolist()]
    if hamming_threshold >= 0:
        for i in range(n):
            hi = hashes[i]
            for j in range(i + 1, n):
                if (hi ^ hashes[j]).bit_count() <= hamming_threshold:
                    union(i, j)

    roots = [find(i) for i in range(n)]
    unique_roots = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    df["phash_cluster_id"] = [f"cluster_{unique_roots[r]:06d}" for r in roots]

    # Effective leakage-safe group key: preserve explicit specimen_group_id if given, and merge via cluster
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
    allowed_extensions: Iterable[str] = IMAGE_EXTENSIONS,
) -> pd.DataFrame:
    """Scan a class-organized image folder and build a verified, deduplicated manifest.

    Supports either:
    - `root_dir/<stage_folder>/*.(jpg|png|...)`
    - `root_dir/<food_type>/<stage_folder>/*.(jpg|png|...)`
    """
    root = Path(root_dir)
    if not root.is_dir():
        raise DatasetIntegrityError(f"Dataset directory does not exist: {root}")

    aliases = {**DEFAULT_FOLDER_STAGE_ALIASES, **(class_aliases or {})}
    exts = {e.lower() for e in allowed_extensions}
    rows: list[dict[str, object]] = []

    for img_path in sorted(root.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in exts:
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

        food_type = rel_parts[0] if len(rel_parts) >= 3 else "unspecified"
        sha = compute_sha256(img_path)
        dhash = compute_dhash(img_path)

        with Image.open(img_path) as im:
            width, height = im.size

        rows.append(
            {
                "image_id": sha[:16],
                "image_path": str(img_path.resolve()),
                "food_type": food_type,
                "raw_label": stage_folder,
                "stage_label": int(stage_label),
                "width": int(width),
                "height": int(height),
                "sha256": sha,
                "dhash": f"{dhash:016x}",
                "specimen_group_id": "",
            }
        )

    if not rows:
        raise DatasetIntegrityError(f"No valid images discovered in {root}")

    df = pd.DataFrame(rows)
    # Cluster using integer dhash
    int_hashes = [int(h, 16) for h in df["dhash"]]
    df_calc = df.copy()
    df_calc["dhash"] = int_hashes
    clustered = cluster_near_duplicates(df_calc, hamming_threshold=hamming_threshold)
    clustered["dhash"] = df["dhash"]

    if drop_exact_duplicates:
        clustered = clustered[~clustered["is_exact_duplicate"]].reset_index(drop=True)

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        clustered.to_csv(out_path, index=False)

    return clustered

