"""Curate a real, multi-domain Food vs. Non-Food validation dataset with zero leakage.

Downloads/extracts verified RGB photographs into `data/raw/food_validation/images/`
and writes portable manifests to `data/manifests/food_validation_splits.csv` &
`data/manifests/food_validation_metadata.json`:
  - Food (`label = 1`): FruQ-DB fresh/mild/rotten produce (from train/val ONLY) + Food-101 cooked/meat dishes + Caltech101 food items
  - Non-Food (`label = 0`): Documents & text/book pages (FUNSD + DocumentVQA), clothes & shoes (Fashion Product Images),
    electronics/mobile phones/laptops, furniture & household objects, people, animals, and vehicles (Caltech101)
Zero overlap with the 873 held-out FruQ-DB test images is enforced via SHA-256 checks.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any

import pyarrow.parquet as pq
from PIL import Image
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from food_spoilage.datasets.ingestion import compute_dhash, compute_sha256  # noqa: E402
from food_spoilage.utils.logging import get_logger  # noqa: E402
from food_spoilage.utils.reproducibility import set_seed  # noqa: E402

import pandas as pd  # noqa: E402

HF_BASE = "https://datasets-server.huggingface.co"

CALTECH_DOMAIN_MAP: dict[str, tuple[int, str]] = {
    # Explicit food inside Caltech101 (never label as non-food)
    "pizza": (1, "food_cooked_dish"),
    "strawberry": (1, "food_fresh_produce"),
    # Electronics
    "cellphone": (0, "electronics"),
    "laptop": (0, "electronics"),
    "camera": (0, "electronics"),
    "headphone": (0, "electronics"),
    "watch": (0, "electronics"),
    "gramophone": (0, "electronics"),
    "electric_guitar": (0, "electronics"),
    # Furniture & Household Objects
    "chair": (0, "furniture_household"),
    "windsor_chair": (0, "furniture_household"),
    "lamp": (0, "furniture_household"),
    "chandelier": (0, "furniture_household"),
    "ceiling_fan": (0, "furniture_household"),
    "cup": (0, "furniture_household"),
    "ewer": (0, "furniture_household"),
    "umbrella": (0, "furniture_household"),
    "stapler": (0, "furniture_household"),
    "scissors": (0, "furniture_household"),
    "wrench": (0, "furniture_household"),
    "binocular": (0, "furniture_household"),
    "wheelchair": (0, "furniture_household"),
    "barrel": (0, "furniture_household"),
    # People
    "faces": (0, "people"),
    "faces_easy": (0, "people"),
    # Animals
    "dalmatian": (0, "animals"),
    "elephant": (0, "animals"),
    "kangaroo": (0, "animals"),
    "panda": (0, "animals"),
    "leopards": (0, "animals"),
    "wild_cat": (0, "animals"),
    "llama": (0, "animals"),
    "cougar_face": (0, "animals"),
    "cougar_body": (0, "animals"),
    "hedgehog": (0, "animals"),
    "butterfly": (0, "animals"),
    "flamingo": (0, "animals"),
    "ibis": (0, "animals"),
    "pigeon": (0, "animals"),
    # Vehicles
    "airplanes": (0, "vehicles"),
    "car_side": (0, "vehicles"),
    "motorbikes": (0, "vehicles"),
    "ferry": (0, "vehicles"),
    "helicopter": (0, "vehicles"),
    "schooner": (0, "vehicles"),
    "ketch": (0, "vehicles"),
    # Paper Currency / Text Object
    "dollar_bill": (0, "doc_book_page"),
}


def _download_file(session: requests.Session, url: str, dest: Path, logger: Any) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    logger.info("Downloading %s -> %s", url.split("/datasets/")[-1], dest.name)
    tmp = dest.with_suffix(".part")
    with session.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 512):
                if chunk:
                    handle.write(chunk)
    tmp.replace(dest)
    return dest


def _get_parquet_urls(session: requests.Session, dataset: str) -> list[dict[str, Any]]:
    resp = session.get(f"{HF_BASE}/parquet?dataset={dataset}", timeout=20)
    resp.raise_for_status()
    return list(resp.json().get("parquet_files", []))


def _fetch_hf_page(
    session: requests.Session,
    dataset: str,
    split: str,
    offset: int,
    length: int = 100,
    logger: Any = None,
) -> dict[str, Any]:
    url = f"{HF_BASE}/rows?dataset={dataset}&config=default&split={split}&offset={offset}&length={length}"
    for attempt in range(6):
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code == 429:
                wait_s = float(resp.headers.get("Retry-After") or (2.5 * (attempt + 1)))
                if logger:
                    logger.warning("Rate limited on %s; waiting %.1fs...", dataset, wait_s)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            if attempt == 5:
                if logger:
                    logger.warning("Failed HF /rows fetch for %s@%d: %s", dataset, offset, exc)
                return {}
            time.sleep(1.5 * (attempt + 1))
    return {}


def _save_image_bytes(
    raw_bytes: bytes,
    out_path: Path,
    max_side: int = 384,
) -> tuple[bool, tuple[int, int] | None]:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            if max(rgb.size) > max_side:
                rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
            w, h = rgb.size
            if w < 16 or h < 16:
                return False, None
            out_path.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(out_path, format="JPEG", quality=90)
            return True, (w, h)
    except Exception:
        return False, None


def _assign_group_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    out = df.copy()
    groups = out.groupby(["domain", "group_id"])["image_id"].count().index.tolist()
    rng.shuffle(groups)

    domain_counts: dict[str, dict[str, int]] = {}
    group_split_map: dict[tuple[str, str], str] = {}

    for (dom, gid), sub in out.groupby(["domain", "group_id"]):
        hints = [h for h in sub["split_hint"].dropna().tolist() if h]
        if hints:
            chosen = hints[0]
            group_split_map[(dom, gid)] = chosen
            dc = domain_counts.setdefault(dom, {"train": 0, "val": 0, "test": 0})
            dc[chosen] = dc.get(chosen, 0) + len(sub)

    for dom, gid in groups:
        if (dom, gid) in group_split_map:
            continue
        sub_len = int(((out["domain"] == dom) & (out["group_id"] == gid)).sum())
        dc = domain_counts.setdefault(dom, {"train": 0, "val": 0, "test": 0})
        total = max(sum(dc.values()), 1)
        best_split = max(
            [
                ("train", 0.70 - dc["train"] / total),
                ("val", 0.15 - dc["val"] / total),
                ("test", 0.15 - dc["test"] / total),
            ],
            key=lambda kv: kv[1],
        )[0]
        group_split_map[(dom, gid)] = best_split
        dc[best_split] += sub_len

    out["split"] = [
        group_split_map[(str(row["domain"]), str(row["group_id"]))]
        for _, row in out.iterrows()
    ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate multi-domain Food vs Non-Food dataset.")
    parser.add_argument("--raw-dir", type=str, default="data/raw/food_validation")
    parser.add_argument("--manifests-dir", type=str, default="data/manifests")
    parser.add_argument("--fruq-splits", type=str, default="data/manifests/splits.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logger = get_logger("food_spoilage.curate_food_gate")
    set_seed(args.seed, deterministic=True)
    rng = random.Random(args.seed)

    raw_dir = Path(args.raw_dir)
    img_root = raw_dir / "images"
    cache_dir = raw_dir / "_parquet_cache"
    manifests_dir = Path(args.manifests_dir)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    fruq_df = pd.read_csv(args.fruq_splits)
    heldout_fruq_hashes = set(fruq_df[fruq_df["split"] == "test"]["sha256"].astype(str).tolist())

    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    def _register_saved(
        out_path: Path,
        dims: tuple[int, int],
        label: int,
        label_name: str,
        domain: str,
        source_dataset: str,
        original_class: str,
        group_id: str,
        split_hint: str,
    ) -> None:
        sha = compute_sha256(out_path)
        if sha in heldout_fruq_hashes or sha in seen_hashes:
            out_path.unlink(missing_ok=True)
            return
        seen_hashes.add(sha)
        dh = f"{compute_dhash(out_path):016x}"
        records.append(
            {
                "image_id": f"{label_name}_{sha[:12]}",
                "image_path": out_path.as_posix(),
                "label": int(label),
                "label_name": str(label_name),
                "domain": str(domain),
                "source_dataset": str(source_dataset),
                "original_class": str(original_class),
                "width": int(dims[0]),
                "height": int(dims[1]),
                "sha256": sha,
                "dhash": dh,
                "group_id": str(group_id),
                "split_hint": str(split_hint),
            }
        )

    # 1) Local FruQ-DB train/val ONLY (fresh + mild + rotten produce)
    fruq_tv = fruq_df[fruq_df["split"].isin(["train", "val"])].copy()
    for stage_filter, dom_name, target_n in [
        ([0], "food_fresh_produce", 320),
        ([3], "food_rotten_produce", 320),
        ([1, 2], "food_mild_produce", 120),
    ]:
        sub = fruq_tv[fruq_tv["stage_label"].isin(stage_filter)].sample(frac=1.0, random_state=args.seed)
        taken = 0
        for _, r in sub.iterrows():
            if taken >= target_n:
                break
            src_p = Path(str(r["image_path"]))
            if not src_p.is_file():
                continue
            sha = str(r["sha256"])
            if sha in heldout_fruq_hashes or sha in seen_hashes:
                continue
            dest = img_root / "food" / dom_name / f"fruq_{sha[:16]}.jpg"
            with Image.open(src_p) as im:
                rgb = im.convert("RGB")
                dest.parent.mkdir(parents=True, exist_ok=True)
                rgb.save(dest, format="JPEG", quality=92)
                dims = rgb.size
            new_sha = compute_sha256(dest)
            seen_hashes.add(sha)
            seen_hashes.add(new_sha)
            records.append(
                {
                    "image_id": f"food_fruq_{new_sha[:12]}",
                    "image_path": dest.as_posix(),
                    "label": 1,
                    "label_name": "food",
                    "domain": dom_name,
                    "source_dataset": "FruQ-DB",
                    "original_class": str(r["raw_label"]),
                    "width": int(dims[0]),
                    "height": int(dims[1]),
                    "sha256": new_sha,
                    "dhash": str(r["dhash"]),
                    "group_id": str(r["group_id"]),
                    "split_hint": str(r["split"]),
                }
            )
            taken += 1
    logger.info("Added %d FruQ-DB train/val produce samples.", len(records))

    session = requests.Session()

    # 2) FUNSD Scanned Forms & Documents (~16.6 MB Parquet total)
    funsd_files = _get_parquet_urls(session, "nielsr/funsd")
    for pf in funsd_files:
        spl = pf["split"]
        pq_path = _download_file(session, pf["url"], cache_dir / f"funsd_{spl}.parquet", logger)
        table = pq.read_table(pq_path, columns=["id", "image"])
        for i in range(table.num_rows):
            img_cell = table["image"][i].as_py()
            doc_id = str(table["id"][i].as_py())
            out_p = img_root / "non_food" / "doc_book_page" / f"funsd_{spl}_{i:04d}.jpg"
            ok, dims = _save_image_bytes(img_cell["bytes"], out_p)
            if ok and dims is not None:
                _register_saved(
                    out_p, dims, 0, "non_food", "doc_book_page",
                    "nielsr/funsd", "scanned_document", f"funsd_{spl}_{doc_id}",
                    "test" if spl == "test" else "",
                )
    logger.info("Processed FUNSD documents (total records: %d).", len(records))

    # 3) DocumentVQA validation shard 0 (book pages, tables, forms, printed sheets)
    docvqa_files = [f for f in _get_parquet_urls(session, "HuggingFaceM4/DocumentVQA") if f["split"] == "validation"]
    if docvqa_files:
        pq_path = _download_file(session, docvqa_files[0]["url"], cache_dir / "docvqa_val_0.parquet", logger)
        table = pq.read_table(pq_path, columns=["image", "ucsf_document_id"])
        indices = list(range(table.num_rows))
        rng.shuffle(indices)
        added_dv = 0
        for i in indices:
            if added_dv >= 180:
                break
            img_cell = table["image"][i].as_py()
            doc_uid = str(table["ucsf_document_id"][i].as_py())
            out_p = img_root / "non_food" / "doc_book_page" / f"docvqa_{i:05d}.jpg"
            ok, dims = _save_image_bytes(img_cell["bytes"], out_p)
            if ok and dims is not None:
                _register_saved(
                    out_p, dims, 0, "non_food", "doc_book_page",
                    "HuggingFaceM4/DocumentVQA", "document_page", f"docvqa_{doc_uid}", "",
                )
                added_dv += 1
    logger.info("Processed DocumentVQA pages (total records: %d).", len(records))

    # 4) Caltech101 (~121 MB single Parquet — Phones, Laptops, Furniture, People, Animals, Vehicles, Pizza, Strawberry)
    cal_files = _get_parquet_urls(session, "flwrlabs/caltech101")
    cal_meta = _fetch_hf_page(session, "flwrlabs/caltech101", "train", 0, 1, logger=logger)
    cal_names: list[str] = cal_meta["features"][1]["type"]["names"]
    cal_pq = _download_file(session, cal_files[0]["url"], cache_dir / "caltech101_train.parquet", logger)
    cal_table = pq.read_table(cal_pq, columns=["image", "label"])
    dom_caps = {
        "electronics": 260,
        "furniture_household": 260,
        "people": 180,
        "animals": 180,
        "vehicles": 180,
        "doc_book_page": 60,
        "food_cooked_dish": 55,
        "food_fresh_produce": 35,
    }
    dom_taken = {k: 0 for k in dom_caps}
    cal_indices = list(range(cal_table.num_rows))
    rng.shuffle(cal_indices)
    for idx_c in cal_indices:
        lbl_int = int(cal_table["label"][idx_c].as_py())
        cname = cal_names[lbl_int]
        mapped = CALTECH_DOMAIN_MAP.get(cname)
        if mapped is None:
            continue
        bin_lbl, dom = mapped
        if dom_taken[dom] >= dom_caps[dom]:
            continue
        dom_taken[dom] += 1
        img_cell = cal_table["image"][idx_c].as_py()
        l_name = "food" if bin_lbl == 1 else "non_food"
        out_p = img_root / l_name / dom / f"caltech_{idx_c:05d}.jpg"
        ok, dims = _save_image_bytes(img_cell["bytes"], out_p)
        if ok and dims is not None:
            _register_saved(
                out_p, dims, bin_lbl, l_name, dom,
                "flwrlabs/caltech101", cname, f"caltech_{cname}_{idx_c}", "",
            )
    logger.info("Processed Caltech101 multi-domain photos (total records: %d).", len(records))

    # 5) Fashion Product Images Small (Clothes & Shoes — shard 0, ~136 MB)
    fash_files = _get_parquet_urls(session, "ashraq/fashion-product-images-small")
    if fash_files:
        fash_pq = _download_file(session, fash_files[0]["url"], cache_dir / "fashion_0.parquet", logger)
        fash_table = pq.read_table(fash_pq, columns=["id", "masterCategory", "articleType", "image"])
        f_indices = list(range(fash_table.num_rows))
        rng.shuffle(f_indices)
        f_added = 0
        for idx_f in f_indices:
            if f_added >= 300:
                break
            mcat = str(fash_table["masterCategory"][idx_f].as_py())
            if mcat not in ("Apparel", "Footwear"):
                continue
            atype = str(fash_table["articleType"][idx_f].as_py())
            pid = str(fash_table["id"][idx_f].as_py())
            img_cell = fash_table["image"][idx_f].as_py()
            out_p = img_root / "non_food" / "clothes_shoes" / f"fashion_{idx_f:05d}.jpg"
            ok, dims = _save_image_bytes(img_cell["bytes"], out_p)
            if ok and dims is not None:
                _register_saved(
                    out_p, dims, 0, "non_food", "clothes_shoes",
                    "ashraq/fashion-product-images-small", f"{mcat}:{atype}",
                    f"fashion_{pid}", "",
                )
                f_added += 1
    logger.info("Processed Fashion clothes/shoes (total records: %d).", len(records))

    # 6) Food-101 cooked meals, meats & steaks (1 validation Parquet shard + 1 train Parquet shard)
    f101_files = _get_parquet_urls(session, "ethz/food101")
    f101_meta = _fetch_hf_page(session, "ethz/food101", "train", 0, 1, logger=logger)
    f101_names: list[str] = f101_meta["features"][1]["type"]["names"]
    meat_dish_keywords = (
        "steak", "rib", "pork", "beef", "chicken", "lamb", "fish", "salmon",
        "tuna", "hamburger", "pizza", "pasta", "spaghetti", "lasagna", "taco",
        "burrito", "omelette", "sandwich", "bread", "rice", "curry", "soup",
        "salad", "fries", "sushi", "cake", "pie", "pancake", "waffle", "egg",
    )
    f101_train_shards = [f for f in f101_files if f["split"] == "train"]
    f101_val_shards = [f for f in f101_files if f["split"] == "validation"]
    rng.shuffle(f101_train_shards)
    chosen_f101: list[tuple[dict[str, Any], int, str]] = []
    if len(f101_train_shards) >= 2:
        chosen_f101.append((f101_train_shards[0], 280, ""))
        chosen_f101.append((f101_train_shards[1], 260, ""))
    if f101_val_shards:
        chosen_f101.append((f101_val_shards[0], 180, "test"))

    for idx_s, (pf, cap, hint) in enumerate(chosen_f101):
        pq_path = _download_file(session, pf["url"], cache_dir / f"food101_s{idx_s}.parquet", logger)
        tbl = pq.read_table(pq_path, columns=["image", "label"])
        ind = list(range(tbl.num_rows))
        rng.shuffle(ind)
        taken = 0
        for row_i in ind:
            if taken >= cap:
                break
            cname = f101_names[int(tbl["label"][row_i].as_py())]
            dom = "food_meat_prepared" if any(k in cname for k in meat_dish_keywords) else "food_cooked_dish"
            img_cell = tbl["image"][row_i].as_py()
            out_p = img_root / "food" / dom / f"food101_{idx_s}_{row_i:05d}.jpg"
            ok, dims = _save_image_bytes(img_cell["bytes"], out_p)
            if ok and dims is not None:
                _register_saved(
                    out_p, dims, 1, "food", dom,
                    "ethz/food101", cname, f"food101_{hint or 'tr'}_{idx_s}_{row_i}", hint,
                )
                taken += 1

    df_all = pd.DataFrame(records)
    df_split = _assign_group_splits(df_all, seed=args.seed).drop(columns=["split_hint"])
    splits_csv = manifests_dir / "food_validation_splits.csv"
    meta_json = manifests_dir / "food_validation_metadata.json"
    df_split.to_csv(splits_csv, index=False)

    summary = {
        "total_images": int(len(df_split)),
        "label_distribution": df_split["label_name"].value_counts().to_dict(),
        "domain_distribution": df_split["domain"].value_counts().to_dict(),
        "split_distribution": df_split["split"].value_counts().to_dict(),
        "domain_by_split": df_split.groupby(["split", "domain"])["image_id"].count().unstack(fill_value=0).to_dict(),
        "fruq_test_hash_overlap": int(len(set(df_split["sha256"]) & heldout_fruq_hashes)),
        "sources": sorted(df_split["source_dataset"].unique().tolist()),
    }
    meta_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Completed Food Gate curation: %d total images | Domains=%s", len(df_split), summary["domain_distribution"])


if __name__ == "__main__":
    main()
