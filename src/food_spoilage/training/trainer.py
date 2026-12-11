"""Independent training pipeline for EfficientNetB0, MobileNetV2, and DenseNet121.

Implements consistent single-cycle CosineAnnealingLR (`epochs == t_max`), AdamW,
gradient accumulation, AMP support with float32 loss computation, early stopping,
and full reproducibility artifact logging (config, git commit, versions, split hash).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from food_spoilage.config import AppConfig
from food_spoilage.models.backbones import SpoilageBackbone
from food_spoilage.models.registry import save_checkpoint
from food_spoilage.training.callbacks import (
    EpochMetrics,
    TrainingHistoryTracker,
    plot_training_curves,
)
from food_spoilage.utils.device import get_environment_metadata, resolve_device
from food_spoilage.utils.logging import get_logger
from food_spoilage.utils.reproducibility import get_reproducibility_snapshot, set_seed


@dataclass
class TrainResult:
    """Summary returned after training one backbone."""

    backbone_name: str
    best_epoch: int
    best_metric_name: str
    best_metric_value: float
    best_checkpoint_path: Path
    last_checkpoint_path: Path
    history_csv_path: Path
    history_json_path: Path
    curve_plot_path: Path | None


def _build_optimizer(model: SpoilageBackbone, cfg: AppConfig) -> torch.optim.AdamW:
    if not cfg.training.exclude_norm_and_bias_from_decay:
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg.training.lr,
            weight_decay=cfg.training.weight_decay,
        )

    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.training.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.training.lr,
    )


def compute_balanced_class_weights(
    labels: list[int] | tuple[int, ...],
    num_classes: int = 4,
    mode: str = "inverse_frequency",
) -> torch.Tensor:
    """Compute balanced class weights (`inverse_frequency` or dampened `sqrt_inverse`), mean=1.0."""
    counts = [0] * num_classes
    for lbl in labels:
        idx = int(lbl)
        if 0 <= idx < num_classes:
            counts[idx] += 1
    total = sum(counts)
    raw = [
        (total / (num_classes * c)) if c > 0 else 1.0
        for c in counts
    ]
    if mode == "sqrt_inverse":
        raw = [float(w ** 0.5) for w in raw]
    mean_w = sum(raw) / max(len(raw), 1)
    normed = [w / max(mean_w, 1e-8) for w in raw]
    return torch.tensor(normed, dtype=torch.float32)


class BackboneTrainer:
    """Trains a single SpoilageBackbone with reproducible checkpointing and full provenance."""

    def __init__(
        self,
        model: SpoilageBackbone,
        cfg: AppConfig,
        run_dir: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.project.device)
        self.model = model.to(self.device)

        base_out = Path(run_dir) if run_dir is not None else Path(cfg.project.output_dir) / model.backbone_name
        self.run_dir = base_out
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.logger = get_logger(
            f"food_spoilage.train.{model.backbone_name}",
            log_file=self.run_dir / "train.log",
        )
        self.class_weights_list: list[float] | None = None
        self.criterion = nn.CrossEntropyLoss()
        self.grad_accum_steps = cfg.training.batch_size // cfg.training.micro_batch_size
        self.use_amp = bool(cfg.training.use_amp and self.device.type == "cuda")

    def _run_epoch(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer | None = None,
        scaler: torch.amp.GradScaler | None = None,
    ) -> tuple[float, float, float]:
        is_train = optimizer is not None
        self.model.train(mode=is_train)

        total_loss = 0.0
        total_samples = 0
        all_preds: list[int] = []
        all_targets: list[int] = []

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        num_batches = len(loader)
        for batch_idx, (images, targets) in enumerate(loader):
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, dtype=torch.long, non_blocking=True)
            batch_n = targets.size(0)

            with torch.set_grad_enabled(is_train):
                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    logits = self.model(images)
                loss = self.criterion(logits.float(), targets)

            total_loss += float(loss.detach().item()) * batch_n
            total_samples += batch_n

            preds = torch.argmax(logits.detach(), dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

            if is_train:
                scaled_loss = loss / float(self.grad_accum_steps)
                if scaler is not None and self.use_amp:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                is_step_boundary = ((batch_idx + 1) % self.grad_accum_steps == 0) or (
                    (batch_idx + 1) == num_batches
                )
                if is_step_boundary:
                    if self.cfg.training.grad_clip_norm is not None:
                        if scaler is not None and self.use_amp:
                            scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.cfg.training.grad_clip_norm,
                        )
                    if scaler is not None and self.use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

        avg_loss = total_loss / max(total_samples, 1)
        correct = sum(int(p == t) for p, t in zip(all_preds, all_targets))
        acc = correct / max(total_samples, 1)
        macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
        return avg_loss, acc, macro_f1

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> TrainResult:
        """Execute training loop with reproducible provenance saving and early stopping."""
        set_seed(self.cfg.project.seed, deterministic=self.cfg.project.deterministic)

        cw_mode = self.cfg.training.class_weighting
        if cw_mode in ("inverse_frequency", "sqrt_inverse") and hasattr(train_loader.dataset, "labels"):
            weights_t = compute_balanced_class_weights(
                list(train_loader.dataset.labels),
                num_classes=self.cfg.data.num_classes,
                mode=cw_mode,
            )
            self.class_weights_list = [float(x) for x in weights_t.tolist()]
            self.criterion = nn.CrossEntropyLoss(
                weight=weights_t.to(self.device),
                label_smoothing=float(self.cfg.training.label_smoothing),
            )
            self.logger.info(
                "Using %s class weights (label_smoothing=%.3f): %s",
                cw_mode,
                self.cfg.training.label_smoothing,
                [round(w, 4) for w in self.class_weights_list],
            )
        else:
            self.class_weights_list = None
            self.criterion = nn.CrossEntropyLoss(
                label_smoothing=float(self.cfg.training.label_smoothing),
            )

        run_meta = {
            "environment": get_environment_metadata(self.device),
            "reproducibility": get_reproducibility_snapshot(
                seed=self.cfg.project.seed,
                splits_path=self.cfg.data.splits_path,
            ),
            "class_weights": self.class_weights_list,
            "config": asdict(self.cfg),
        }
        with (self.run_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(run_meta, handle, indent=2)

        optimizer = _build_optimizer(self.model, self.cfg)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.cfg.training.t_max,
            eta_min=self.cfg.training.eta_min,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp) if self.device.type == "cuda" else None

        tracker = TrainingHistoryTracker(self.run_dir, self.model.backbone_name)
        metric_name = self.cfg.training.checkpoint_metric
        maximize = metric_name == "val_macro_f1"
        best_score = -float("inf") if maximize else float("inf")
        best_epoch = 0
        epochs_without_improve = 0
        patience = self.cfg.training.early_stopping_patience

        best_ckpt_path = self.ckpt_dir / f"best_{self.model.backbone_name}.pt"
        last_ckpt_path = self.ckpt_dir / f"last_{self.model.backbone_name}.pt"

        final_epoch = 0
        val_loss = val_acc = val_f1 = 0.0

        for epoch in range(1, self.cfg.training.epochs + 1):
            final_epoch = epoch
            if self.cfg.models.freeze_backbone_epochs > 0:
                should_freeze = epoch <= self.cfg.models.freeze_backbone_epochs
                self.model.set_backbone_frozen(should_freeze)

            current_lr = float(optimizer.param_groups[0]["lr"])
            train_loss, train_acc, train_f1 = self._run_epoch(
                train_loader, optimizer=optimizer, scaler=scaler
            )
            val_loss, val_acc, val_f1 = self._run_epoch(val_loader, optimizer=None)
            scheduler.step()

            epoch_metrics = EpochMetrics(
                epoch=epoch,
                lr=current_lr,
                train_loss=train_loss,
                train_accuracy=train_acc,
                train_macro_f1=train_f1,
                val_loss=val_loss,
                val_accuracy=val_acc,
                val_macro_f1=val_f1,
            )
            tracker.append(epoch_metrics)

            self.logger.info(
                "Epoch %03d/%03d | lr=%.2e | train_loss=%.4f acc=%.4f f1=%.4f | "
                "val_loss=%.4f acc=%.4f f1=%.4f",
                epoch,
                self.cfg.training.epochs,
                current_lr,
                train_loss,
                train_acc,
                train_f1,
                val_loss,
                val_acc,
                val_f1,
            )

            candidate_val = val_f1 if metric_name == "val_macro_f1" else val_loss
            improved = (candidate_val > best_score) if maximize else (candidate_val < best_score)
            if improved:
                best_score = candidate_val
                best_epoch = epoch
                epochs_without_improve = 0
                save_checkpoint(
                    path=best_ckpt_path,
                    model=self.model,
                    epoch=epoch,
                    metrics={
                        "val_loss": val_loss,
                        "val_accuracy": val_acc,
                        "val_macro_f1": val_f1,
                    },
                    optimizer_state=optimizer.state_dict(),
                    scheduler_state=scheduler.state_dict(),
                    cfg=self.cfg,
                    extra_metadata={"reproducibility": run_meta["reproducibility"]},
                )
            else:
                epochs_without_improve += 1
                if patience is not None and epochs_without_improve >= patience:
                    self.logger.info(
                        "Early stopping triggered at epoch %d (patience=%d, best_epoch=%d).",
                        epoch,
                        patience,
                        best_epoch,
                    )
                    break

        save_checkpoint(
            path=last_ckpt_path,
            model=self.model,
            epoch=final_epoch,
            metrics={"val_loss": val_loss, "val_accuracy": val_acc, "val_macro_f1": val_f1},
            optimizer_state=optimizer.state_dict(),
            scheduler_state=scheduler.state_dict(),
            cfg=self.cfg,
            extra_metadata={"reproducibility": run_meta["reproducibility"]},
        )

        csv_path, json_path = tracker.save()
        curve_path = plot_training_curves(
            tracker.records,
            save_path=self.run_dir / f"{self.model.backbone_name}_curves.png",
            title_prefix=self.model.backbone_name,
        )

        return TrainResult(
            backbone_name=self.model.backbone_name,
            best_epoch=best_epoch,
            best_metric_name=metric_name,
            best_metric_value=float(best_score),
            best_checkpoint_path=best_ckpt_path,
            last_checkpoint_path=last_ckpt_path,
            history_csv_path=csv_path,
            history_json_path=json_path,
            curve_plot_path=curve_path,
        )
