"""Model factory, checkpoint serialization, and canonical class verification."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from food_spoilage.config import AppConfig
from food_spoilage.datasets.labeling import STAGE_NAMES
from food_spoilage.exceptions import CheckpointError
from food_spoilage.models.backbones import SpoilageBackbone


def build_backbone(
    backbone_name: str,
    pretrained: bool = True,
    dropout: float = 0.35,
    num_classes: int = 4,
    device: torch.device | str | None = None,
) -> SpoilageBackbone:
    """Instantiate a single SpoilageBackbone and move it to the target device."""
    model = SpoilageBackbone(
        backbone_name=backbone_name,
        num_classes=num_classes,
        dropout=dropout,
        pretrained=pretrained,
    )
    if device is not None:
        model = model.to(device)
    return model


def build_all_backbones(
    cfg: AppConfig,
    pretrained: bool | None = None,
    device: torch.device | str | None = None,
) -> dict[str, SpoilageBackbone]:
    """Instantiate all configured ensemble backbones."""
    use_pretrained = cfg.models.pretrained if pretrained is None else pretrained
    return {
        name: build_backbone(
            backbone_name=name,
            pretrained=use_pretrained,
            dropout=cfg.models.dropout,
            num_classes=cfg.models.num_classes,
            device=device,
        )
        for name in cfg.models.backbones
    }


def save_checkpoint(
    path: str | Path,
    model: SpoilageBackbone,
    epoch: int,
    metrics: dict[str, Any] | None = None,
    optimizer_state: dict[str, Any] | None = None,
    scheduler_state: dict[str, Any] | None = None,
    cfg: AppConfig | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Serialize a SpoilageBackbone state_dict, class order, and reproducibility metadata."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "backbone_name": model.backbone_name,
        "num_classes": model.num_classes,
        "class_names": dict(STAGE_NAMES),
        "dropout": model.dropout_rate,
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "metrics": metrics or {},
        "torch_version": torch.__version__,
    }
    if optimizer_state is not None:
        payload["optimizer_state_dict"] = optimizer_state
    if scheduler_state is not None:
        payload["scheduler_state_dict"] = scheduler_state
    if cfg is not None:
        payload["config"] = asdict(cfg)
    if extra_metadata:
        payload.update(extra_metadata)

    torch.save(payload, ckpt_path)
    return ckpt_path


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    expected_backbone: str | None = None,
    strict: bool = True,
) -> tuple[SpoilageBackbone, dict[str, Any]]:
    """Load a SpoilageBackbone and validate backbone name, 4-class dimension, and class order."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise CheckpointError(f"Checkpoint file not found: {ckpt_path}")

    try:
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    except Exception as exc:
        raise CheckpointError(f"Failed to deserialize checkpoint '{ckpt_path}': {exc}") from exc

    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise CheckpointError(f"Invalid checkpoint structure in '{ckpt_path}'.")

    backbone_name = payload.get("backbone_name")
    if not backbone_name:
        raise CheckpointError(f"Checkpoint '{ckpt_path}' is missing 'backbone_name' metadata.")
    if expected_backbone is not None and backbone_name != expected_backbone:
        raise CheckpointError(
            f"Expected backbone '{expected_backbone}', but checkpoint '{ckpt_path}' stores '{backbone_name}'."
        )

    num_classes = int(payload.get("num_classes", 4))
    if num_classes != 4:
        raise CheckpointError(f"Checkpoint '{ckpt_path}' has num_classes={num_classes}, expected 4.")

    ckpt_classes = payload.get("class_names")
    if ckpt_classes is not None:
        normalized_classes = {int(k): str(v) for k, v in ckpt_classes.items()}
        if normalized_classes != STAGE_NAMES:
            raise CheckpointError(
                f"Checkpoint '{ckpt_path}' class_names mismatch canonical STAGE_NAMES."
            )

    model = build_backbone(
        backbone_name=backbone_name,
        pretrained=False,
        dropout=float(payload.get("dropout", 0.35)),
        num_classes=num_classes,
        device=device,
    )
    try:
        model.load_state_dict(payload["model_state_dict"], strict=strict)
    except Exception as exc:
        raise CheckpointError(f"State dict mismatch loading '{ckpt_path}': {exc}") from exc

    model.eval()
    return model, payload
