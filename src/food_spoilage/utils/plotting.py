"""Headless Matplotlib configuration with automatic writable cache fallback."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def configure_matplotlib() -> None:
    """Ensure a headless backend and a writable MPLCONFIGDIR before importing pyplot."""
    if "MPLCONFIGDIR" not in os.environ:
        default_dir = Path.home() / ".matplotlib"
        writable = False
        try:
            default_dir.mkdir(parents=True, exist_ok=True)
            probe = default_dir / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            writable = True
        except OSError:
            writable = False

        if not writable:
            fallback_dir = Path(tempfile.gettempdir()) / "food_spoilage_mplconfig"
            fallback_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(fallback_dir)

    import matplotlib
    matplotlib.use("Agg", force=False)

