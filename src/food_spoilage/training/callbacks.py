"""Training history tracking and curve plotting."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from food_spoilage.utils.plotting import configure_matplotlib

configure_matplotlib()
import matplotlib.pyplot as plt


@dataclass
class EpochMetrics:
    """Metrics recorded at the end of a single training epoch."""

    epoch: int
    lr: float
    train_loss: float
    train_accuracy: float
    train_macro_f1: float
    val_loss: float
    val_accuracy: float
    val_macro_f1: float


class TrainingHistoryTracker:
    """Persist per-epoch training history to CSV and JSON."""

    def __init__(self, output_dir: str | Path, backbone_name: str) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.backbone_name = backbone_name
        self.records: list[EpochMetrics] = []

    def append(self, metrics: EpochMetrics) -> None:
        self.records.append(metrics)

    def save(self) -> tuple[Path, Path]:
        csv_path = self.output_dir / f"{self.backbone_name}_history.csv"
        json_path = self.output_dir / f"{self.backbone_name}_history.json"

        rows = [asdict(r) for r in self.records]
        if rows:
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)

        return csv_path, json_path


def plot_training_curves(
    records: list[EpochMetrics],
    save_path: str | Path,
    title_prefix: str = "",
) -> Path | None:
    """Plot training/validation loss, accuracy, macro-F1, and learning rate schedules."""
    if not records:
        return None

    epochs = [r.epoch for r in records]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(epochs, [r.train_loss for r in records], label="Train Loss")
    axes[0].plot(epochs, [r.val_loss for r in records], label="Val Loss")
    axes[0].set_title(f"{title_prefix} Cross-Entropy Loss".strip())
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [r.train_accuracy for r in records], label="Train Acc")
    axes[1].plot(epochs, [r.val_accuracy for r in records], label="Val Acc")
    axes[1].plot(epochs, [r.val_macro_f1 for r in records], label="Val Macro-F1", linestyle="--")
    axes[1].set_title(f"{title_prefix} Accuracy & Macro-F1".strip())
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [r.lr for r in records], label="Learning Rate", color="tab:green")
    axes[2].set_title(f"{title_prefix} LR Schedule".strip())
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("LR")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
