"""Dataset labeling, ingestion, deduplication, splitting, and DataLoader utilities."""

from food_spoilage.datasets.dataset import FoodSpoilageDataset, create_dataloaders
from food_spoilage.datasets.ingestion import (
    build_manifest_from_directory,
    cluster_near_duplicates,
    compute_dhash,
    compute_sha256,
    hamming_distance,
)
from food_spoilage.datasets.labeling import (
    STAGE_BANDS,
    STAGE_NAMES,
    freshness_percent_to_stage,
    longitudinal_time_to_freshness_percent,
    validate_stage_label,
)
from food_spoilage.datasets.splitting import (
    create_grouped_stratified_splits,
    verify_no_leakage,
)

__all__ = [
    "FoodSpoilageDataset",
    "STAGE_BANDS",
    "STAGE_NAMES",
    "build_manifest_from_directory",
    "cluster_near_duplicates",
    "compute_dhash",
    "compute_sha256",
    "create_dataloaders",
    "create_grouped_stratified_splits",
    "freshness_percent_to_stage",
    "hamming_distance",
    "longitudinal_time_to_freshness_percent",
    "validate_stage_label",
    "verify_no_leakage",
]

