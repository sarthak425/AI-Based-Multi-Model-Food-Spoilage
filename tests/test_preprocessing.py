"""Tests for image preprocessing, ImageNet normalization, and invalid input handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from food_spoilage.config import DataConfig
from food_spoilage.exceptions import InvalidInputError
from food_spoilage.preprocessing.transforms import (
    build_train_transform,
    denormalize_tensor,
    preprocess_batch,
    preprocess_image,
)


def test_preprocess_image_shapes_and_normalization(tmp_path: Path) -> None:
    cfg = DataConfig()
    # Constant mid-gray RGB image (128, 128, 128)
    arr = np.full((300, 400, 3), 128, dtype=np.uint8)
    img_path = tmp_path / "gray.png"
    Image.fromarray(arr).save(img_path)

    tensor, aligned = preprocess_image(img_path, cfg=cfg, add_batch_dim=True)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32
    assert aligned.size == (224, 224)

    expected_val = 128.0 / 255.0
    for ch in range(3):
        expected_norm = (expected_val - cfg.imagenet_mean[ch]) / cfg.imagenet_std[ch]
        assert torch.allclose(
            tensor[0, ch],
            torch.full((224, 224), expected_norm, dtype=torch.float32),
            atol=1e-4,
        )


def test_preprocess_bgr_and_grayscale_and_roundtrip() -> None:
    cfg = DataConfig()
    # Pure red in BGR is (0, 0, 255)
    bgr = np.zeros((120, 120, 3), dtype=np.uint8)
    bgr[..., 2] = 255
    t_rgb, aligned = preprocess_image(bgr, cfg=cfg, bgr_ndarray=True)
    assert t_rgb.shape == (1, 3, 224, 224)
    assert np.asarray(aligned)[0, 0].tolist() == [255, 0, 0]

    reconstructed = denormalize_tensor(t_rgb, cfg=cfg)
    assert reconstructed.shape == (224, 224, 3)
    assert reconstructed.dtype == np.uint8
    assert reconstructed[100, 100].tolist() == [255, 0, 0]

    gray = np.full((64, 64), 200, dtype=np.uint8)
    t_gray, _ = preprocess_image(gray, cfg=cfg)
    assert t_gray.shape == (1, 3, 224, 224)


def test_preprocess_batch_and_train_transform() -> None:
    cfg = DataConfig()
    imgs = [Image.new("RGB", (256, 256), color=(10, 100, 50)) for _ in range(3)]
    batch, aligned_list = preprocess_batch(imgs, cfg=cfg)
    assert batch.shape == (3, 3, 224, 224)
    assert len(aligned_list) == 3

    train_tf = build_train_transform(cfg)
    aug_tensor = train_tf(imgs[0])
    assert aug_tensor.shape == (3, 224, 224)
    assert aug_tensor.dtype == torch.float32


def test_preprocess_invalid_inputs_raise(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError):
        preprocess_image(tmp_path / "missing.jpg")

    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"\x89PNG\r\n\x1a\nCORRUPT_BODY")
    with pytest.raises(InvalidInputError):
        preprocess_image(corrupt_path)

    unsupported_path = tmp_path / "notes.txt"
    unsupported_path.write_text("not an image", encoding="utf-8")
    with pytest.raises(InvalidInputError):
        preprocess_image(unsupported_path)

    with pytest.raises(InvalidInputError):
        preprocess_image(np.zeros((0, 0, 3), dtype=np.uint8))
    with pytest.raises(InvalidInputError):
        preprocess_image(np.full((64, 64, 3), np.nan, dtype=np.float32))
    with pytest.raises(InvalidInputError):
        preprocess_image(np.zeros((64, 64, 2), dtype=np.uint8))
    with pytest.raises(InvalidInputError):
        preprocess_batch([])

