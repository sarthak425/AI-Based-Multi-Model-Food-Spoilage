"""Reproducibility controls, package snapshots, and Git metadata capture."""

from __future__ import annotations

import hashlib
import os
import random
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)


def seed_worker(worker_id: int) -> None:
    """Worker initialization callback for deterministic PyTorch DataLoader workers."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Create a seeded PyTorch CPU RNG generator for DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def get_git_commit_hash(repo_root: str | Path | None = None) -> str | None:
    """Return current HEAD commit SHA if inside a git repository, else None."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        return None
    return None


def get_reproducibility_snapshot(
    seed: int,
    splits_path: str | Path | None = None,
) -> dict[str, Any]:
    """Capture git commit, seed, package versions, and dataset split manifest SHA-256."""
    packages = (
        "torch",
        "torchvision",
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "opencv-python",
        "Pillow",
        "matplotlib",
        "PyYAML",
        "fastapi",
    )
    pkg_versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            pkg_versions[pkg] = version(pkg)
        except PackageNotFoundError:
            pkg_versions[pkg] = None

    splits_sha256: str | None = None
    if splits_path is not None and Path(splits_path).is_file():
        splits_sha256 = hashlib.sha256(Path(splits_path).read_bytes()).hexdigest()

    return {
        "seed": int(seed),
        "git_commit": get_git_commit_hash(),
        "splits_sha256": splits_sha256,
        "package_versions": pkg_versions,
    }
