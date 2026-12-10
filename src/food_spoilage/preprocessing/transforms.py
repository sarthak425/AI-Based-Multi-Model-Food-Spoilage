"""Image preprocessing, ImageNet normalization, and spoilage-safe augmentations.

Traces to Phase 1 Tasks 2, 4, and 5:
- Target resolution: 224 x 224 RGB
- ImageNet normalization: mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
- Hue/saturation color distortion disabled by default to preserve spoilage color cues.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from food_spoilage.config import DataConfig
from food_spoilage.exceptions import InvalidInputError

ImageInput = str | Path | Image.Image | np.ndarray


def load_rgb_image(source: ImageInput, bgr_ndarray: bool = False) -> Image.Image:
    """Load and validate an input image as an RGB PIL Image.

    Args:
        source: File path, PIL Image, or NumPy uint8/float32 array `(H, W, 3)` or `(H, W)`.
        bgr_ndarray: If True and `source` is a 3-channel NumPy array, convert BGR -> RGB.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise InvalidInputError(f"Image file does not exist: {path}")
        try:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                rgb.load()
                return rgb
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidInputError(f"Failed to decode image '{path}': {exc}") from exc

    if isinstance(source, Image.Image):
        if source.width == 0 or source.height == 0:
            raise InvalidInputError("Input PIL Image has zero width or height.")
        return source.convert("RGB")

    if isinstance(source, np.ndarray):
        if source.size == 0:
            raise InvalidInputError("Input NumPy image array is empty.")
        if source.ndim == 2:
            arr = np.stack([source, source, source], axis=-1)
        elif source.ndim == 3 and source.shape[2] in (3, 4):
            arr = source[..., :3]
            if bgr_ndarray:
                arr = arr[..., ::-1]
        else:
            raise InvalidInputError(
                f"Expected NumPy image shape (H, W) or (H, W, 3|4), got {source.shape}."
            )

        if np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)):
                raise InvalidInputError("NumPy floating image contains NaN or Inf values.")
            if arr.max() <= 1.0 and arr.min() >= 0.0:
                arr = np.round(arr * 255.0).astype(np.uint8)
            else:
                arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        return Image.fromarray(arr, mode="RGB")

    raise InvalidInputError(f"Unsupported image input type: {type(source).__name__}")


def _build_resize_op(cfg: DataConfig) -> transforms.Compose | transforms.Resize:
    if cfg.resize_strategy == "direct_bilinear":
        return transforms.Resize(
            (cfg.image_size, cfg.image_size),
            interpolation=InterpolationMode.BILINEAR,
        )
    if cfg.resize_strategy == "resize_256_center_crop":
        resize_dim = int(round(cfg.image_size * 256 / 224))
        return transforms.Compose(
            [
                transforms.Resize(resize_dim, interpolation=InterpolationMode.BILINEAR),
                transforms.CenterCrop(cfg.image_size),
            ]
        )
    raise InvalidInputError(f"Unknown resize_strategy: {cfg.resize_strategy}")


def build_eval_transform(cfg: DataConfig | None = None) -> transforms.Compose:
    """Deterministic validation, test, and inference transform producing `(3, 224, 224)` float32."""
    data_cfg = cfg or DataConfig()
    return transforms.Compose(
        [
            _build_resize_op(data_cfg),
            transforms.ToTensor(),
            transforms.Normalize(mean=data_cfg.imagenet_mean, std=data_cfg.imagenet_std),
        ]
    )


def build_train_transform(cfg: DataConfig | None = None) -> transforms.Compose:
    """Training augmentation transform designed to preserve color spoilage biomarkers."""
    data_cfg = cfg or DataConfig()
    aug = data_cfg.augmentation
    ops: list[object] = [
        transforms.RandomResizedCrop(
            size=(data_cfg.image_size, data_cfg.image_size),
            scale=tuple(aug.random_resized_crop_scale),
            interpolation=InterpolationMode.BILINEAR,
        ),
    ]
    if aug.horizontal_flip_prob > 0:
        ops.append(transforms.RandomHorizontalFlip(p=aug.horizontal_flip_prob))
    if aug.vertical_flip_prob > 0:
        ops.append(transforms.RandomVerticalFlip(p=aug.vertical_flip_prob))
    if aug.rotation_degrees > 0:
        ops.append(transforms.RandomRotation(degrees=aug.rotation_degrees))
    if any(
        val > 0
        for val in (
            aug.brightness_jitter,
            aug.contrast_jitter,
            aug.saturation_jitter,
            aug.hue_jitter,
        )
    ):
        ops.append(
            transforms.ColorJitter(
                brightness=aug.brightness_jitter,
                contrast=aug.contrast_jitter,
                saturation=aug.saturation_jitter,
                hue=aug.hue_jitter,
            )
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=data_cfg.imagenet_mean, std=data_cfg.imagenet_std),
        ]
    )
    return transforms.Compose(ops)


def preprocess_image(
    source: ImageInput,
    cfg: DataConfig | None = None,
    add_batch_dim: bool = True,
    bgr_ndarray: bool = False,
) -> tuple[torch.Tensor, Image.Image]:
    """Convert an input image into a normalized `(1, 3, 224, 224)` or `(3, 224, 224)` tensor.

    Returns both the normalized tensor and the resized RGB PIL image aligned to the tensor coordinates
    (for accurate Grad-CAM++ heatmap overlay).
    """
    data_cfg = cfg or DataConfig()
    rgb_img = load_rgb_image(source, bgr_ndarray=bgr_ndarray)
    resize_op = _build_resize_op(data_cfg)
    aligned_rgb: Image.Image = resize_op(rgb_img)
    tensor = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=data_cfg.imagenet_mean, std=data_cfg.imagenet_std),
        ]
    )(aligned_rgb)
    if add_batch_dim:
        tensor = tensor.unsqueeze(0)
    return tensor.float(), aligned_rgb


def preprocess_batch(
    sources: Sequence[ImageInput],
    cfg: DataConfig | None = None,
    bgr_ndarray: bool = False,
) -> tuple[torch.Tensor, list[Image.Image]]:
    """Preprocess a non-empty sequence of images into `(B, 3, 224, 224)` and aligned RGB images."""
    if not sources:
        raise InvalidInputError("Input image sequence cannot be empty.")
    tensors: list[torch.Tensor] = []
    aligned_images: list[Image.Image] = []
    for item in sources:
        tensor, aligned = preprocess_image(
            item, cfg=cfg, add_batch_dim=False, bgr_ndarray=bgr_ndarray
        )
        tensors.append(tensor)
        aligned_images.append(aligned)
    return torch.stack(tensors, dim=0), aligned_images


def denormalize_tensor(
    tensor: torch.Tensor,
    cfg: DataConfig | None = None,
) -> np.ndarray:
    """Convert an ImageNet-normalized `(3, H, W)` or `(1, 3, H, W)` tensor back to uint8 RGB."""
    data_cfg = cfg or DataConfig()
    if tensor.ndim == 4:
        if tensor.shape[0] != 1:
            raise InvalidInputError(
                f"Expected single image tensor (1, 3, H, W) or (3, H, W), got {tuple(tensor.shape)}."
            )
        tensor = tensor.squeeze(0)
    if tensor.ndim != 3 or tensor.shape[0] != 3:
        raise InvalidInputError(f"Expected 3-channel tensor (3, H, W), got {tuple(tensor.shape)}.")

    mean = torch.tensor(data_cfg.imagenet_mean, dtype=torch.float32, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(data_cfg.imagenet_std, dtype=torch.float32, device=tensor.device).view(3, 1, 1)
    unnorm = (tensor.detach().float() * std + mean).clamp(0.0, 1.0)
    np_img = (unnorm.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return np_img

