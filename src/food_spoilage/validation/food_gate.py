"""Pretrained and fine-tuned Food-vs-Non-Food Gate with embedding OOD detection.

Sits cleanly in front of the 3-CNN freshness ensemble:
    Image Quality Validation -> Food Gate + OOD Check -> Accept / Uncertain / Reject -> Freshness Ensemble

Never uses filename, file extension, or dimensions as validation criteria; relies on visual
RGB representations learned by MobileNetV3-Small, temperature calibration, binary Shannon
entropy, and cosine distance to real food embedding prototypes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.cluster import KMeans
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from food_spoilage.config import AppConfig, FoodValidationConfig
from food_spoilage.exceptions import CheckpointError, InvalidInputError
from food_spoilage.math_utils.information_theory import compute_shannon_entropy
from food_spoilage.utils.device import resolve_device

FOOD_GATE_CLASSES: tuple[str, str] = ("non_food", "food")
NON_FOOD_INDEX = 0
FOOD_INDEX = 1

REJECTION_USER_MESSAGE = "Invalid image. Please upload or capture an image containing food."
UNCERTAIN_USER_MESSAGE = (
    "Uncertain image content. Please upload or capture a clearer photo showing food, "
    "or submit for manual verification."
)


class FoodValidatorNet(nn.Module):
    """Lightweight MobileNetV3-Small food-vs-non-food classifier exposing normalized embeddings."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.25) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise InvalidInputError(f"Food validator dropout must be in [0, 1), got {dropout}.")
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.mobilenet_v3_small(weights=weights)
        self.features = base.features
        self.avgpool = base.avgpool
        self.embedding_dim = int(base.classifier[0].out_features)
        self.feature_proj = nn.Sequential(
            base.classifier[0],
            nn.Hardswish(),
        )
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(self.embedding_dim, 2)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits_2cls, l2_normalized_embedding)`."""
        feats = self.avgpool(self.features(x))
        feats = torch.flatten(feats, 1)
        emb = self.feature_proj(feats)
        emb_norm = F.normalize(emb.float(), p=2, dim=-1)
        logits = self.classifier(self.dropout(emb))
        return logits, emb_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


@dataclass
class FoodValidationOutcome:
    """Structured per-image validation & OOD rejection result."""

    validation_status: str  # "accepted" | "rejected" | "uncertain"
    accepted: bool
    predicted_category: str  # "food" | "non_food" | "uncertain"
    food_probability: float
    non_food_probability: float
    entropy_bits: float
    free_energy: float
    ood_distance: float | None
    is_ood: bool
    user_message: str
    reason: str
    thresholds: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_food_validator_checkpoint(
    model: FoodValidatorNet,
    save_path: str | Path,
    calibration: Mapping[str, Any] | None = None,
    food_prototypes: torch.Tensor | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Serialize trained FoodValidatorNet weights, temperature, and food prototypes."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "architecture": "mobilenet_v3_small",
        "classes": list(FOOD_GATE_CLASSES),
        "dropout": float(model.dropout.p),
        "state_dict": model.state_dict(),
        "calibration": dict(calibration or {}),
        "food_prototypes": food_prototypes.detach().cpu() if food_prototypes is not None else None,
        "extra": dict(extra or {}),
    }
    torch.save(payload, out)
    return out


def load_food_validator_checkpoint(
    ckpt_path: str | Path,
    device: torch.device | str | None = None,
) -> tuple[FoodValidatorNet, dict[str, Any]]:
    """Load and validate a serialized FoodValidatorNet checkpoint."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise CheckpointError(f"Food validator checkpoint not found: {path}")
    target_device = resolve_device(str(device) if device is not None else "auto")
    payload = torch.load(path, map_location=target_device, weights_only=False)
    if not isinstance(payload, Mapping) or "state_dict" not in payload:
        raise CheckpointError(f"Invalid food validator checkpoint payload at {path}")
    if tuple(payload.get("classes", [])) != FOOD_GATE_CLASSES:
        raise CheckpointError(
            f"Food validator class mismatch at {path}: expected {FOOD_GATE_CLASSES}, got {payload.get('classes')}"
        )

    dropout = float(payload.get("dropout", 0.25))
    model = FoodValidatorNet(pretrained=False, dropout=dropout)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(target_device)
    model.eval()
    return model, dict(payload)


def fit_food_gate_calibration(
    val_logits: torch.Tensor,
    val_embeddings: torch.Tensor,
    val_labels: torch.Tensor,
    train_food_embeddings: torch.Tensor,
    num_prototypes: int = 24,
    ood_uncertain_quantile: float = 0.975,
    ood_reject_quantile: float = 0.999,
) -> dict[str, Any]:
    """Fit scalar temperature on validation logits and build normalized food embedding prototypes."""
    logits_np = val_logits.detach().cpu().float()
    labels_np = val_labels.detach().cpu().long()

    def _nll(temp: float) -> float:
        scaled = logits_np / max(float(temp), 1e-4)
        return float(F.cross_entropy(scaled, labels_np).item())

    opt = minimize_scalar(_nll, bounds=(0.25, 8.0), method="bounded")
    temperature = float(opt.x) if opt.success else 1.0

    food_emb = F.normalize(train_food_embeddings.detach().cpu().float(), p=2, dim=-1)
    if food_emb.shape[0] == 0:
        raise InvalidInputError("Cannot fit food OOD prototypes with zero food embeddings.")

    k = max(1, min(int(num_prototypes), int(food_emb.shape[0])))
    if k == 1 or food_emb.shape[0] <= 4:
        prototypes = food_emb[:k].clone()
    else:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km.fit(food_emb.numpy())
        proto_t = torch.from_numpy(km.cluster_centers_).float()
        prototypes = F.normalize(proto_t, p=2, dim=-1)

    val_emb = F.normalize(val_embeddings.detach().cpu().float(), p=2, dim=-1)
    food_mask = labels_np == FOOD_INDEX
    food_val_dists = (1.0 - torch.matmul(val_emb[food_mask], prototypes.T).max(dim=-1).values).numpy()
    if food_val_dists.size == 0:
        food_val_dists = (1.0 - torch.matmul(food_emb, prototypes.T).max(dim=-1).values).numpy()

    ood_unc_dist = float(np.quantile(food_val_dists, ood_uncertain_quantile))
    # Reject cutoff includes a clear safety margin above max in-distribution food quantile
    ood_rej_dist = float(max(np.quantile(food_val_dists, ood_reject_quantile) + 0.08, ood_unc_dist + 0.12))
    ood_rej_dist = float(min(ood_rej_dist, 1.85))

    return {
        "temperature": round(temperature, 6),
        "prototypes": prototypes,
        "ood_uncertain_distance": round(ood_unc_dist, 6),
        "ood_reject_distance": round(ood_rej_dist, 6),
        "val_food_distance_p95": round(float(np.quantile(food_val_dists, 0.95)), 6),
        "val_food_distance_max": round(float(np.max(food_val_dists)), 6),
    }


class FoodImageValidator:
    """Inference-time Food vs. Non-Food Gate with Uncertainty and OOD Protection."""

    def __init__(
        self,
        model: FoodValidatorNet,
        cfg: FoodValidationConfig | None = None,
        device: torch.device | str | None = None,
        temperature: float = 1.0,
        food_prototypes: torch.Tensor | None = None,
        ood_uncertain_distance: float | None = None,
        ood_reject_distance: float | None = None,
    ) -> None:
        self.cfg = cfg or FoodValidationConfig()
        self.device = resolve_device(str(device) if device is not None else "auto")
        self.model = model.to(self.device).eval()
        self.temperature = max(float(temperature), 1e-4)
        self.food_prototypes = (
            F.normalize(food_prototypes.detach().float().to(self.device), p=2, dim=-1)
            if food_prototypes is not None
            else None
        )
        self.ood_uncertain_distance = (
            float(ood_uncertain_distance)
            if ood_uncertain_distance is not None
            else self.cfg.ood_uncertain_distance
        )
        self.ood_reject_distance = (
            float(ood_reject_distance)
            if ood_reject_distance is not None
            else self.cfg.ood_reject_distance
        )

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        cfg: FoodValidationConfig | None = None,
        device: torch.device | str | None = None,
    ) -> "FoodImageValidator":
        resolved_device = resolve_device(str(device) if device is not None else "auto")
        model, payload = load_food_validator_checkpoint(ckpt_path, device=resolved_device)
        cal = payload.get("calibration") or {}
        prototypes = payload.get("food_prototypes")
        return cls(
            model=model,
            cfg=cfg,
            device=resolved_device,
            temperature=float(cal.get("temperature", 1.0)),
            food_prototypes=prototypes,
            ood_uncertain_distance=cal.get("ood_uncertain_distance"),
            ood_reject_distance=cal.get("ood_reject_distance"),
        )

    @torch.no_grad()
    def evaluate_batch(self, tensor: torch.Tensor) -> list[FoodValidationOutcome]:
        """Evaluate preprocessed `(B, 3, 224, 224)` RGB tensors cleanly without filesystem hints."""
        if tensor.ndim != 4:
            raise InvalidInputError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(tensor.shape)}")
        x = tensor.to(self.device)
        logits, emb_norm = self.model.forward_with_features(x)
        scaled = logits.float() / self.temperature
        probs = torch.softmax(scaled, dim=-1)
        entropies = compute_shannon_entropy(probs)
        free_energies = -(self.temperature * torch.logsumexp(scaled, dim=-1))

        ood_dists: torch.Tensor | None = None
        if self.food_prototypes is not None and self.food_prototypes.numel() > 0:
            sim = torch.matmul(emb_norm.float(), self.food_prototypes.T).max(dim=-1).values
            ood_dists = (1.0 - sim).clamp(0.0, 2.0)

        accept_th = float(self.cfg.food_accept_threshold)
        reject_th = float(self.cfg.food_reject_threshold)
        ent_th = float(self.cfg.uncertain_entropy_threshold)

        outcomes: list[FoodValidationOutcome] = []
        for idx in range(x.shape[0]):
            p_non = float(probs[idx, NON_FOOD_INDEX].item())
            p_food = float(probs[idx, FOOD_INDEX].item())
            ent = float(entropies[idx].item())
            eng = float(free_energies[idx].item())
            dist = float(ood_dists[idx].item()) if ood_dists is not None else None

            ood_unc = (
                dist is not None
                and self.ood_uncertain_distance is not None
                and dist > self.ood_uncertain_distance
            )
            ood_rej = (
                dist is not None
                and self.ood_reject_distance is not None
                and dist > self.ood_reject_distance
            )
            dist_txt = f", OOD cosine distance={dist:.3f}" if dist is not None else ""

            if p_food < reject_th:
                status = "rejected"
                accepted = False
                pred_cat = "non_food"
                msg = REJECTION_USER_MESSAGE
                reason = (
                    f"Non-food visual content detected (food confidence={p_food * 100:.1f}% "
                    f"< {reject_th * 100:.0f}% gate threshold, entropy={ent:.3f} bits{dist_txt})."
                )
            elif ood_rej and p_food < 0.90:
                status = "rejected"
                accepted = False
                pred_cat = "non_food"
                msg = REJECTION_USER_MESSAGE
                reason = (
                    f"Out-of-distribution visual embedding rejected (OOD distance={dist:.3f} "
                    f"> {self.ood_reject_distance:.3f}; food probability={p_food * 100:.1f}%)."
                )
            elif p_food < accept_th or ent > ent_th or ood_unc:
                status = "uncertain"
                accepted = False
                pred_cat = "uncertain"
                msg = UNCERTAIN_USER_MESSAGE
                reasons: list[str] = []
                if p_food < accept_th:
                    reasons.append(f"borderline food score ({p_food * 100:.1f}% < {accept_th * 100:.0f}%)")
                if ent > ent_th:
                    reasons.append(f"high gate entropy ({ent:.3f} > {ent_th:.2f} bits)")
                if ood_unc and dist is not None and self.ood_uncertain_distance is not None:
                    reasons.append(
                        f"unfamiliar food appearance (OOD distance={dist:.3f} > {self.ood_uncertain_distance:.3f})"
                    )
                reason = "Uncertain whether image shows food due to " + "; ".join(reasons) + "."
            else:
                status = "accepted"
                accepted = True
                pred_cat = "food"
                msg = f"Food content verified (P(food)={p_food * 100:.1f}%)."
                reason = f"In-distribution food visual content accepted (entropy={ent:.3f} bits{dist_txt})."

            outcomes.append(
                FoodValidationOutcome(
                    validation_status=status,
                    accepted=accepted,
                    predicted_category=pred_cat,
                    food_probability=p_food,
                    non_food_probability=p_non,
                    entropy_bits=ent,
                    free_energy=eng,
                    ood_distance=dist,
                    is_ood=bool(ood_unc or ood_rej),
                    user_message=msg,
                    reason=reason,
                    thresholds={
                        "food_accept_threshold": accept_th,
                        "food_reject_threshold": reject_th,
                        "uncertain_entropy_threshold": ent_th,
                        "ood_uncertain_distance": self.ood_uncertain_distance,
                        "ood_reject_distance": self.ood_reject_distance,
                    },
                )
            )
        return outcomes


def compute_binary_classification_metrics(
    y_true: Sequence[int],
    outcomes: Sequence[FoodValidationOutcome],
) -> dict[str, Any]:
    """Compute Food & Non-Food Precision, Recall, F1, Accuracy, ROC-AUC, and Non-Food FAR."""
    if len(y_true) != len(outcomes):
        raise InvalidInputError("Mismatched y_true and outcomes lengths.")
    y_arr = np.asarray(y_true, dtype=np.int64)
    if y_arr.size == 0:
        raise InvalidInputError("Empty evaluation targets.")

    p_food = np.asarray([o.food_probability for o in outcomes], dtype=np.float64)
    y_pred_accept = np.asarray([1 if o.accepted else 0 for o in outcomes], dtype=np.int64)
    y_pred_strict = np.asarray(
        [FOOD_INDEX if o.food_probability >= 0.5 else NON_FOOD_INDEX for o in outcomes],
        dtype=np.int64,
    )

    # Gate-enforced metrics: only accepted items pass to freshness ensemble
    acc_gate = float(np.mean(y_pred_accept == y_arr))
    prec_bin, rec_bin, f1_bin, sup_bin = precision_recall_fscore_support(
        y_arr, y_pred_accept, labels=[0, 1], zero_division=0
    )

    non_food_mask = y_arr == NON_FOOD_INDEX
    food_mask = y_arr == FOOD_INDEX
    non_food_accepted = int(np.sum([o.accepted for o, y in zip(outcomes, y_arr) if y == NON_FOOD_INDEX]))
    non_food_rejected = int(
        np.sum([o.validation_status == "rejected" for o, y in zip(outcomes, y_arr) if y == NON_FOOD_INDEX])
    )
    non_food_uncertain = int(
        np.sum([o.validation_status == "uncertain" for o, y in zip(outcomes, y_arr) if y == NON_FOOD_INDEX])
    )
    food_accepted = int(np.sum([o.accepted for o, y in zip(outcomes, y_arr) if y == FOOD_INDEX]))
    food_rejected = int(
        np.sum([o.validation_status == "rejected" for o, y in zip(outcomes, y_arr) if y == FOOD_INDEX])
    )
    food_uncertain = int(
        np.sum([o.validation_status == "uncertain" for o, y in zip(outcomes, y_arr) if y == FOOD_INDEX])
    )

    n_non = int(np.sum(non_food_mask))
    n_food = int(np.sum(food_mask))
    far_non_food = float(non_food_accepted / n_non) if n_non > 0 else 0.0

    roc_auc = None
    if np.unique(y_arr).size == 2:
        roc_auc = float(roc_auc_score(y_arr, p_food))

    # Binary forced-decision (0.5 cutoff) metrics for raw classifier reference
    p_raw, r_raw, f_raw, _ = precision_recall_fscore_support(
        y_arr, y_pred_strict, labels=[0, 1], zero_division=0
    )

    return {
        "total_samples": int(y_arr.size),
        "food_count": n_food,
        "non_food_count": n_non,
        "gate_accuracy": acc_gate,
        "roc_auc": roc_auc,
        "false_acceptance_rate_non_food": far_non_food,
        "food_metrics": {
            "precision": float(prec_bin[FOOD_INDEX]),
            "recall": float(rec_bin[FOOD_INDEX]),
            "f1_score": float(f1_bin[FOOD_INDEX]),
            "support": int(sup_bin[FOOD_INDEX]),
            "accepted": food_accepted,
            "uncertain": food_uncertain,
            "rejected": food_rejected,
        },
        "non_food_metrics": {
            "precision": float(prec_bin[NON_FOOD_INDEX]),
            "recall": float(rec_bin[NON_FOOD_INDEX]),
            "f1_score": float(f1_bin[NON_FOOD_INDEX]),
            "support": int(sup_bin[NON_FOOD_INDEX]),
            "accepted_false_accept": non_food_accepted,
            "uncertain": non_food_uncertain,
            "rejected_correctly": non_food_rejected,
        },
        "raw_binary_0_5_metrics": {
            "accuracy": float(np.mean(y_pred_strict == y_arr)),
            "food_precision": float(p_raw[FOOD_INDEX]),
            "food_recall": float(r_raw[FOOD_INDEX]),
            "food_f1": float(f_raw[FOOD_INDEX]),
            "non_food_precision": float(p_raw[NON_FOOD_INDEX]),
            "non_food_recall": float(r_raw[NON_FOOD_INDEX]),
            "non_food_f1": float(f_raw[NON_FOOD_INDEX]),
        },
    }


def evaluate_food_gate(
    validator: FoodImageValidator,
    dataloader: torch.utils.data.DataLoader,
    domains: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run FoodImageValidator across a DataLoader and break down metrics + FAR per domain."""
    all_targets: list[int] = []
    all_outcomes: list[FoodValidationOutcome] = []

    for batch in dataloader:
        images = batch[0]
        labels = batch[1]
        outcomes = validator.evaluate_batch(images)
        all_targets.extend(int(y) for y in labels.tolist())
        all_outcomes.extend(outcomes)

    summary = compute_binary_classification_metrics(all_targets, all_outcomes)
    if domains is not None and len(domains) == len(all_targets):
        per_domain: dict[str, Any] = {}
        dom_arr = np.asarray(list(domains), dtype=object)
        for dom in sorted(set(dom_arr.tolist())):
            idx = [i for i, d in enumerate(dom_arr) if d == dom]
            dom_targets = [all_targets[i] for i in idx]
            dom_outcomes = [all_outcomes[i] for i in idx]
            n = len(idx)
            accepted_n = sum(1 for o in dom_outcomes if o.accepted)
            rejected_n = sum(1 for o in dom_outcomes if o.validation_status == "rejected")
            uncertain_n = sum(1 for o in dom_outcomes if o.validation_status == "uncertain")
            is_non_food_dom = all(t == NON_FOOD_INDEX for t in dom_targets)
            per_domain[str(dom)] = {
                "count": n,
                "true_label": "non_food" if is_non_food_dom else "food",
                "accepted_count": accepted_n,
                "rejected_count": rejected_n,
                "uncertain_count": uncertain_n,
                "acceptance_rate": float(accepted_n / n) if n else 0.0,
                "rejection_rate": float(rejected_n / n) if n else 0.0,
                "uncertain_rate": float(uncertain_n / n) if n else 0.0,
                "false_acceptance_rate": float(accepted_n / n) if is_non_food_dom and n else None,
                "mean_p_food": float(np.mean([o.food_probability for o in dom_outcomes])),
            }
        summary["per_domain"] = per_domain
    return summary
