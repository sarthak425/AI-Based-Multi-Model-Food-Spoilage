"""Core package for Uncertainty-Aware Multi-Model Food Spoilage Detection."""

# Load PyTorch DLLs before pandas/pyarrow on Windows to prevent WinError 1114 (c10.dll init failure).
import torch as _torch  # noqa: F401

__version__ = "0.1.0"

