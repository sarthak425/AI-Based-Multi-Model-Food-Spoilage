"""Train, calibrate, and evaluate the Food-vs-Non-Food + OOD validation classifier.

Trains MobileNetV3-Small on real multi-domain Food (fresh produce, rotten produce,
meat, cooked dishes) vs. Non-Food (documents/book pages, electronics, clothes/shoes,
furniture/household objects, people, animals, vehicles) images, fits temperature calibration
and K-means food embedding prototypes on validation split, and reports precision, recall,
F1-score, ROC-AUC, and False Acceptance Rate (FAR) on:
  1. Untouched Food-Validation held-out test split (and per-domain breakdown)
  2. Untouched FruQ-DB held-out test split (N=873, checking both Fresh and Rotten acceptance)
  3. Degraded stress tests (heavy Gaussian blur, low-light dark exposure, bright glare)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from food_spoilage.config import load_config  # noqa: E402
from food_spoilage.preprocessing.transforms import build_eval_transform  # noqa: E402
from food_spoilage.utils.device import resolve_device  # noqa: E402
from food_spoilage.utils.logging import get_logger  # noqa: E402
from food_spoilage.utils.reproducibility import seed_worker, set_seed  # noqa: E402
from food_spoilage.validation.food_gate import (  # noqa: E402
    FOOD_INDEX,
    FoodImageValidator,
    FoodValidatorNet,
    compute_binary_classification_metrics,
    evaluate_food_gate,
    fit_food_gate_calibration,
    save_food_validator_checkpoint,
)

import pandas as pd  # noqa: E402


class FoodGateDataset(Dataset):
    """Dataset returning `(image_tensor, binary_label)` for Food (1) vs Non-Food (0)."""

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose) -> None:
        self.paths = [Path(p) for p in df["image_path"].tolist()]
        self.labels = [int(y) for y in df["label"].tolist()]
        self.domains = [str(d) for d in df["domain"].tolist()]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB")
            x = self.transform(rgb)
        return x, self.labels[idx]


class DegradedFoodGateDataset(Dataset):
    """Stress-test dataset applying realistic blur or low-light degradation on held-out images."""

    def __init__(
        self,
        paths: list[str],
        labels: list[int],
        transform: transforms.Compose,
        mode: str,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        self.labels = labels
        self.transform = transform
        self.mode = mode

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB")
            if self.mode == "blur":
                rgb = rgb.filter(ImageFilter.GaussianBlur(radius=2.5))
            elif self.mode == "low_light":
                rgb = ImageEnhance.Brightness(rgb).enhance(0.28)
            elif self.mode == "bright_glare":
                rgb = ImageEnhance.Brightness(rgb).enhance(1.65)
            x = self.transform(rgb)
        return x, self.labels[idx]


@torch.no_grad()
def _collect_logits_and_features(
    model: FoodValidatorNet,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    logits_list: list[torch.Tensor] = []
    emb_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    for x, y in loader:
        x = x.to(device)
        logits, emb = model.forward_with_features(x)
        logits_list.append(logits.cpu())
        emb_list.append(emb.cpu())
        labels_list.append(y.cpu())
    return torch.cat(logits_list, dim=0), torch.cat(emb_list, dim=0), torch.cat(labels_list, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark the Food vs Non-Food Gate.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--splits", type=str, default="data/manifests/food_validation_splits.csv")
    parser.add_argument("--fruq-splits", type=str, default="data/manifests/splits.csv")
    parser.add_argument("--out-dir", type=str, default="outputs/food_validator")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("food_spoilage.train_food_validator")
    set_seed(cfg.project.seed, cfg.project.deterministic)
    device = resolve_device(cfg.project.device)

    df = pd.read_csv(args.splits)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    logger.info(
        "Food Gate Dataset loaded: train=%d val=%d test=%d (device=%s)",
        len(train_df),
        len(val_df),
        len(test_df),
        device,
    )

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                cfg.data.image_size, scale=(0.75, 1.0), ratio=(0.85, 1.18)
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.1, hue=0.02),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.3, 2.0))], p=0.20),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.data.imagenet_mean, std=cfg.data.imagenet_std),
        ]
    )
    eval_tf = build_eval_transform(cfg.data)

    g = torch.Generator().manual_seed(cfg.project.seed)
    train_loader = DataLoader(
        FoodGateDataset(train_df, train_tf),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        worker_init_fn=seed_worker,
        generator=g,
    )
    train_eval_loader = DataLoader(
        FoodGateDataset(train_df[train_df["label"] == FOOD_INDEX].reset_index(drop=True), eval_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    val_loader = DataLoader(
        FoodGateDataset(val_df, eval_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        FoodGateDataset(test_df, eval_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = FoodValidatorNet(pretrained=True, dropout=cfg.food_validation.dropout).to(device)
    counts = train_df["label"].value_counts().to_dict()
    w0 = len(train_df) / (2.0 * max(counts.get(0, 1), 1))
    w1 = len(train_df) / (2.0 * max(counts.get(1, 1), 1))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([w0, w1], dtype=torch.float32, device=device),
        label_smoothing=0.03,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_food_validator.pt"

    best_score = -1.0
    best_epoch = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * x.size(0)
            tr_correct += int((logits.argmax(dim=-1) == y).sum().item())
            tr_total += int(x.size(0))
        scheduler.step()

        v_logits, _, v_labels = _collect_logits_and_features(model, val_loader, device)
        v_loss = float(nn.functional.cross_entropy(v_logits, v_labels).item())
        v_probs = torch.softmax(v_logits, dim=-1)
        v_pred = v_probs.argmax(dim=-1)
        v_acc = float((v_pred == v_labels).float().mean().item())
        # Penalize False Accepts strongly in model selection criterion
        non_food_mask = v_labels == 0
        v_far = float((v_pred[non_food_mask] == 1).float().mean().item()) if non_food_mask.any() else 0.0
        sel_score = v_acc - 0.5 * v_far

        rec = {
            "epoch": epoch,
            "train_loss": tr_loss / max(tr_total, 1),
            "train_acc": tr_correct / max(tr_total, 1),
            "val_loss": v_loss,
            "val_acc": v_acc,
            "val_far": v_far,
        }
        history.append(rec)
        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f acc=%.4f | val_loss=%.4f acc=%.4f FAR=%.4f",
            epoch,
            args.epochs,
            rec["train_loss"],
            rec["train_acc"],
            v_loss,
            v_acc,
            v_far,
        )
        if sel_score >= best_score:
            best_score = sel_score
            best_epoch = epoch
            save_food_validator_checkpoint(model, ckpt_path, extra={"epoch": epoch, "val_acc": v_acc, "val_far": v_far})

    # Reload best weights & fit temperature + OOD prototypes strictly on train/val
    best_model = FoodValidatorNet(pretrained=False, dropout=cfg.food_validation.dropout).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    best_model.load_state_dict(payload["state_dict"], strict=True)
    best_model.eval()

    _, train_food_emb, _ = _collect_logits_and_features(best_model, train_eval_loader, device)
    v_logits, v_emb, v_labels = _collect_logits_and_features(best_model, val_loader, device)
    cal = fit_food_gate_calibration(
        val_logits=v_logits,
        val_embeddings=v_emb,
        val_labels=v_labels,
        train_food_embeddings=train_food_emb,
        num_prototypes=24,
        ood_uncertain_quantile=0.985,
        ood_reject_quantile=0.999,
    )
    save_food_validator_checkpoint(
        best_model,
        ckpt_path,
        calibration={
            "temperature": cal["temperature"],
            "ood_uncertain_distance": cal["ood_uncertain_distance"],
            "ood_reject_distance": cal["ood_reject_distance"],
            "val_food_distance_p95": cal["val_food_distance_p95"],
            "val_food_distance_max": cal["val_food_distance_max"],
        },
        food_prototypes=cal["prototypes"],
        extra={"best_epoch": best_epoch, "seed": cfg.project.seed},
    )

    validator = FoodImageValidator.from_checkpoint(ckpt_path, cfg=cfg.food_validation, device=device)

    # 1. Held-out multi-domain test evaluation
    test_eval = evaluate_food_gate(validator, test_loader, domains=test_df["domain"].tolist())

    # 2. Untouched FruQ-DB test set verification (Fresh Stage 0 vs Spoiled Stage 3 acceptance)
    fruq_eval: dict[str, Any] | None = None
    if Path(args.fruq_splits).is_file():
        fruq_df = pd.read_csv(args.fruq_splits)
        fruq_test = fruq_df[fruq_df["split"] == "test"].reset_index(drop=True)
        if not fruq_test.empty:
            f_ds_df = pd.DataFrame(
                {
                    "image_path": fruq_test["image_path"].tolist(),
                    "label": [1] * len(fruq_test),
                    "domain": [f"fruq_stage_{int(s)}" for s in fruq_test["stage_label"].tolist()],
                }
            )
            f_loader = DataLoader(FoodGateDataset(f_ds_df, eval_tf), batch_size=args.batch_size, shuffle=False)
            fruq_eval = evaluate_food_gate(validator, f_loader, domains=f_ds_df["domain"].tolist())

    # 3. Blurry, Low-Light, and Glare Stress Tests on held-out test set
    stress_results: dict[str, Any] = {}
    for mode in ("blur", "low_light", "bright_glare"):
        s_loader = DataLoader(
            DegradedFoodGateDataset(test_df["image_path"].tolist(), test_df["label"].astype(int).tolist(), eval_tf, mode),
            batch_size=args.batch_size,
            shuffle=False,
        )
        stress_results[mode] = evaluate_food_gate(validator, s_loader, domains=test_df["domain"].tolist())

    report = {
        "architecture": "mobilenet_v3_small",
        "dataset_splits_path": str(args.splits),
        "best_epoch": best_epoch,
        "calibration": {
            "temperature": cal["temperature"],
            "ood_uncertain_distance": cal["ood_uncertain_distance"],
            "ood_reject_distance": cal["ood_reject_distance"],
        },
        "training_history": history,
        "held_out_test_evaluation": test_eval,
        "unseen_fruq_test_evaluation": fruq_eval,
        "degraded_stress_evaluation": stress_results,
    }
    (out_dir / "food_validator_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save concise Markdown table for documentation & transparency
    md = [
        "# Food vs. Non-Food Gate Evaluation Report",
        "",
        f"- **Architecture:** `MobileNetV3-Small` (pretrained IMAGENET1K_V1, fine-tuned, Dropout `{cfg.food_validation.dropout}`)",
        f"- **Calibration:** Temperature `T = {cal['temperature']:.4f}`, 24 Food Embedding Prototypes (`ood_uncertain > {cal['ood_uncertain_distance']:.4f}`, `ood_reject > {cal['ood_reject_distance']:.4f}`)",
        f"- **Held-Out Test Samples:** `{test_eval['total_samples']}` (`food={test_eval['food_count']}`, `non_food={test_eval['non_food_count']}`)",
        "",
        "## Overall Test Metrics",
        "",
        "| Class / Gate Metric | Precision | Recall | F1-Score | Support | Notes |",
        "|---|---:|---:|---:|---:|---|",
        f"| **Food (Accepted)** | {test_eval['food_metrics']['precision']:.4f} | {test_eval['food_metrics']['recall']:.4f} | {test_eval['food_metrics']['f1_score']:.4f} | {test_eval['food_metrics']['support']} | Rejected: {test_eval['food_metrics']['rejected']}, Uncertain: {test_eval['food_metrics']['uncertain']} |",
        f"| **Non-Food (Blocked)** | {test_eval['non_food_metrics']['precision']:.4f} | {test_eval['non_food_metrics']['recall']:.4f} | {test_eval['non_food_metrics']['f1_score']:.4f} | {test_eval['non_food_metrics']['support']} | False Accepts: {test_eval['non_food_metrics']['accepted_false_accept']} (FAR = {test_eval['false_acceptance_rate_non_food']*100:.2f}%), Uncertain: {test_eval['non_food_metrics']['uncertain']} |",
        "",
        f"- **ROC-AUC:** `{(test_eval['roc_auc'] or 0.0):.4f}` | **Gate Accuracy:** `{test_eval['gate_accuracy']:.4f}` | **Non-Food False Acceptance Rate (FAR):** `{test_eval['false_acceptance_rate_non_food']*100:.2f}%`",
        "",
        "## Per-Domain Test Breakdown",
        "",
        "| Domain | Ground Truth | Count | Accepted | Rejected | Uncertain | Non-Food FAR / Food Recall | Mean P(food) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dom, stats in test_eval.get("per_domain", {}).items():
        key_rate = (
            f"FAR {stats['false_acceptance_rate']*100:.2f}%"
            if stats["true_label"] == "non_food"
            else f"Recall {stats['acceptance_rate']*100:.2f}%"
        )
        md.append(
            f"| `{dom}` | `{stats['true_label']}` | {stats['count']} | {stats['accepted_count']} | {stats['rejected_count']} | {stats['uncertain_count']} | {key_rate} | {stats['mean_p_food']:.4f} |"
        )
    if fruq_eval is not None:
        md += [
            "",
            "## Unseen FruQ-DB Held-Out Produce Verification",
            "",
            f"- **Total Unseen Produce:** `{fruq_eval['total_samples']}` | **Accepted Recall:** `{fruq_eval['food_metrics']['recall']*100:.2f}%` (`Uncertain={fruq_eval['food_metrics']['uncertain']}`, `Rejected={fruq_eval['food_metrics']['rejected']}`)",
        ]
        for dom, stats in fruq_eval.get("per_domain", {}).items():
            md.append(
                f"  - `{dom}` (`n={stats['count']}`): Accepted `{stats['accepted_count']}` (`{stats['acceptance_rate']*100:.2f}%`), Uncertain `{stats['uncertain_count']}`, Rejected `{stats['rejected_count']}`"
            )
    (out_dir / "food_validator_evaluation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info(
        "Food gate test complete | Acc=%.4f AUC=%.4f Non-Food FAR=%.4f | Saved to %s",
        test_eval["gate_accuracy"],
        test_eval["roc_auc"] or 0.0,
        test_eval["false_acceptance_rate_non_food"],
        out_dir,
    )


if __name__ == "__main__":
    main()
