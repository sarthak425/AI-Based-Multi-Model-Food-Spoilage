"""Compute device selection and runtime environment inspection."""

from __future__ import annotations

import os
import platform
import sys
from typing import Any

import torch

from food_spoilage.exceptions import ConfigurationError


def resolve_device(device_spec: str = "auto") -> torch.device:
    """Resolve execution device ('auto', 'cuda', or 'cpu') with safe validation."""
    normalized = device_spec.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise ConfigurationError(
                "Requested device='cuda', but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build or use device='auto'/'cpu'."
            )
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    raise ConfigurationError(f"Invalid device specifier '{device_spec}'. Use 'auto', 'cuda', or 'cpu'.")


def get_environment_metadata(device: torch.device | None = None) -> dict[str, Any]:
    """Capture hardware and software metadata for experiment reproducibility logs."""
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "selected_device": str(device) if device is not None else str(resolve_device("auto")),
    }
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_memory_mib"] = round(props.total_memory / (1024 ** 2), 1)
    return info

