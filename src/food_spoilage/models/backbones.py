"""Pretrained CNN backbone wrappers for 4-stage food spoilage classification.

Implements the three paper-specified backbones (Prompt Section 1.A):
1. EfficientNetB0 (1280-D final feature map)
2. MobileNetV2 (1280-D final feature map)
3. DenseNet121 (1024-D final feature map)

Each backbone replaces the ImageNet classification head with:
    Dropout(p=0.35) -> Linear(in_features, 4)
and configures final feature activations as non-inplace for safe Grad-CAM++ hooks.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from food_spoilage.exceptions import ConfigurationError, InvalidInputError

BACKBONE_FEATURE_DIMS: dict[str, int] = {
    "efficientnet_b0": 1280,
    "mobilenet_v2": 1280,
    "densenet121": 1024,
}


def _disable_inplace_activations(module: nn.Module) -> None:
    """Recursively disable `inplace=True` on activations inside a target submodule."""
    for child in module.modules():
        if hasattr(child, "inplace") and getattr(child, "inplace") is True:
            setattr(child, "inplace", False)


class SpoilageBackbone(nn.Module):
    """Unified wrapper around EfficientNetB0, MobileNetV2, or DenseNet121."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 4,
        dropout: float = 0.35,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if backbone_name not in BACKBONE_FEATURE_DIMS:
            raise ConfigurationError(
                f"Unsupported backbone '{backbone_name}'. "
                f"Expected one of {tuple(BACKBONE_FEATURE_DIMS.keys())}."
            )
        if num_classes != 4:
            raise ConfigurationError(f"Paper defines 4 freshness classes, got {num_classes}.")
        if not (0.0 <= dropout < 1.0):
            raise ConfigurationError(f"Dropout must lie in [0, 1), got {dropout}.")

        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.dropout_rate = dropout
        self.feature_dim = BACKBONE_FEATURE_DIMS[backbone_name]
        self.pretrained = pretrained

        if backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            net.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(self.feature_dim, num_classes),
            )
            _disable_inplace_activations(net.features[-1])
            self.backbone = net
            self.post_features_relu: nn.Module | None = None
            self.gradcam_target_layer: nn.Module = self.backbone.features[-1]

        elif backbone_name == "mobilenet_v2":
            weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.mobilenet_v2(weights=weights)
            net.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(self.feature_dim, num_classes),
            )
            _disable_inplace_activations(net.features[-1])
            self.backbone = net
            self.post_features_relu = None
            self.gradcam_target_layer = self.backbone.features[-1]

        elif backbone_name == "densenet121":
            weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.densenet121(weights=weights)
            net.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(self.feature_dim, num_classes),
            )
            # DenseNet's built-in forward applies F.relu(features, inplace=True) after norm5.
            # Replacing it with an explicit non-inplace ReLU module yields clean, non-negative
            # 7x7 feature maps safe for PyTorch full backward hooks in Grad-CAM++.
            self.backbone = net
            self.post_features_relu = nn.ReLU(inplace=False)
            self.gradcam_target_layer = self.post_features_relu

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract `(B, C, 7, 7)` spatial feature maps at the Grad-CAM++ target layer."""
        if x.ndim != 4 or x.shape[1] != 3:
            raise InvalidInputError(f"Expected input tensor (B, 3, H, W), got {tuple(x.shape)}.")
        if not torch.isfinite(x).all():
            raise InvalidInputError("Input image tensor contains NaN or Inf values.")

        feats = self.backbone.features(x)
        if self.post_features_relu is not None:
            feats = self.post_features_relu(feats)
        return feats

    def forward_from_features(self, feats: torch.Tensor) -> torch.Tensor:
        """Pool spatial features `(B, C, H, W)` and return 4-class logits `(B, 4)`."""
        pooled = F.adaptive_avg_pool2d(feats, (1, 1))
        flat = torch.flatten(pooled, 1)
        return self.backbone.classifier(flat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run full forward pass returning unnormalized 4-class logits `(B, 4)`."""
        feats = self.forward_features(x)
        return self.forward_from_features(feats)

    def set_backbone_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze convolutional feature extractor parameters (keeping classifier trainable)."""
        for param in self.backbone.features.parameters():
            param.requires_grad = not frozen
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}

