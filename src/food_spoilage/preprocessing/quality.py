"""Non-blocking RGB image-quality diagnostics for blur, exposure, and resolution warnings.

Warnings inform users about visual capture quality (e.g., camera motion blur, very dark
lighting, or overexposure) without silently altering pixel values sent to the CNN models.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image


def inspect_image_quality(
    rgb_image: Image.Image,
    min_recommended_dim: int = 224,
    blur_threshold: float = 50.0,
    dark_threshold: float = 45.0,
    bright_threshold: float = 225.0,
) -> dict[str, Any]:
    """Inspect decoded RGB PIL image for blur, low lighting, glare, and low resolution."""
    width, height = rgb_image.size
    arr = np.asarray(rgb_image, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Normalize spatial size to 224x224 for resolution-independent blur variance
    gray_std = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    blur_score = float(cv2.Laplacian(gray_std, cv2.CV_64F).var())
    mean_brightness = float(gray.mean())
    saturated_fraction = float(np.mean(gray >= 250))

    warnings: list[dict[str, str]] = []
    if width < min_recommended_dim or height < min_recommended_dim:
        warnings.append(
            {
                "code": "low_resolution",
                "severity": "warning",
                "message": (
                    f"Low resolution ({width}x{height} px < {min_recommended_dim}x{min_recommended_dim} px): "
                    "upsampling may obscure fine spoilage textures."
                ),
            }
        )
    if blur_score < blur_threshold:
        warnings.append(
            {
                "code": "blurry_image",
                "severity": "warning",
                "message": (
                    f"Image appears blurry (sharpness variance={blur_score:.1f} < {blur_threshold:.1f}). "
                    "Hold the camera steady and refocus for clearer surface inspection."
                ),
            }
        )
    if mean_brightness < dark_threshold:
        warnings.append(
            {
                "code": "dark_image",
                "severity": "warning",
                "message": (
                    f"Image is very dark (mean luminance={mean_brightness:.1f}/255). "
                    "Insufficient lighting may bias dark discoloration cues."
                ),
            }
        )
    if mean_brightness > bright_threshold or saturated_fraction > 0.25:
        warnings.append(
            {
                "code": "overexposed_image",
                "severity": "warning",
                "message": (
                    f"Image appears overexposed (mean luminance={mean_brightness:.1f}/255, "
                    f"highlights={saturated_fraction * 100:.1f}%). Reduce glare on the food surface."
                ),
            }
        )

    return {
        "has_warnings": bool(warnings),
        "warnings": warnings,
        "metrics": {
            "width": int(width),
            "height": int(height),
            "blur_score_laplacian_var": round(blur_score, 2),
            "mean_brightness": round(mean_brightness, 2),
            "saturated_fraction": round(saturated_fraction, 4),
        },
    }
