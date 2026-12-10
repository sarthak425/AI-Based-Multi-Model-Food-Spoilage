"""PyTorch Dataset and deterministic DataLoader constructors."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
import pandas as pd
from torch.utils.data import DataLoader, Dataset

from food_spoilage.config import AppConfig
from food_spoilage.datasets.labeling import validate_stage_label
from food_spoilage.exceptions import DatasetIntegrityError
from food_spoilage.preprocessing.transforms import (
    build_eval_transform,
    build_train_transform,
    load_rgb_image,
)
from food_spoilage.utils.reproducibility import make_generator, seed_worker


class FoodSpoilageDataset(Dataset):
    """Dataset reading validated image paths and 4-stage integer freshness labels."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform: Callable | None = None,
        path_col: str = "image_path",
        label_col: str = "stage_label",
    ) -> None:
        if dataframe.empty:
            raise DatasetIntegrityError("Cannot instantiate FoodSpoilageDataset from empty DataFrame.")
        for col in (path_col, label_col):
            if col not in dataframe.columns:
                raise DatasetIntegrityError(f"Missing required column '{col}' in dataset table.")

        self.df = dataframe.reset_index(drop=True).copy()
        self.transform = transform
        self.path_col = path_col
        self.label_col = label_col

        # Validate all labels eagerly so invalid annotations fail fast
        self.labels = [validate_stage_label(int(x)) for x in self.df[self.label_col].tolist()]
        self.paths = [Path(p) for p in self.df[self.path_col].tolist()]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path = self.paths[idx]
        image = load_rgb_image(img_path)
        if self.transform is not None:
            tensor = self.transform(image)
        else:
            tensor = build_eval_transform()(image)
        return tensor, self.labels[idx]


def create_dataloaders(
    splits_df: pd.DataFrame,
    cfg: AppConfig,
    batch_size_override: int | None = None,
) -> dict[str, DataLoader]:
    """Create deterministic train, val, and test DataLoaders from a verified splits table."""
    if "split" not in splits_df.columns:
        raise DatasetIntegrityError("splits_df must contain a 'split' column.")

    train_df = splits_df[splits_df["split"] == "train"]
    val_df = splits_df[splits_df["split"] == "val"]
    test_df = splits_df[splits_df["split"] == "test"]
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        if part.empty:
            raise DatasetIntegrityError(f"Partition '{name}' is empty.")

    train_ds = FoodSpoilageDataset(train_df, transform=build_train_transform(cfg.data))
    eval_transform = build_eval_transform(cfg.data)
    val_ds = FoodSpoilageDataset(val_df, transform=eval_transform)
    test_ds = FoodSpoilageDataset(test_df, transform=eval_transform)

    batch_size = batch_size_override or cfg.training.micro_batch_size
    pin = bool(cfg.data.pin_memory and torch.cuda.is_available())
    generator = make_generator(cfg.project.seed)

    common_kwargs = {
        "batch_size": batch_size,
        "num_workers": cfg.data.num_workers,
        "pin_memory": pin,
        "worker_init_fn": seed_worker,
    }

    return {
        "train": DataLoader(train_ds, shuffle=True, generator=generator, **common_kwargs),
        "val": DataLoader(val_ds, shuffle=False, **common_kwargs),
        "test": DataLoader(test_ds, shuffle=False, **common_kwargs),
    }

