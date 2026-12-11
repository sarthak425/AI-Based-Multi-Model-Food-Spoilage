"""End-to-end inference pipeline combining ensemble classification, calibration, Grad-CAM++, and optional RSL."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from food_spoilage.config import AppConfig
from food_spoilage.datasets.labeling import STAGE_NAMES
from food_spoilage.ensemble.calibration import (
    apply_temperature_scaling,
    classify_review_decision,
)
from food_spoilage.ensemble.fusion import UncertaintyAwareEnsemble
from food_spoilage.ensemble.mc_dropout import mc_dropout_predict_ensemble
from food_spoilage.exceptions import InvalidInputError
from food_spoilage.explainability.faithfulness import compute_ensemble_deletion_insertion
from food_spoilage.explainability.gradcam_pp import (
    HEATMAP_LEGEND_INFO,
    generate_ensemble_gradcam_pp,
)
from food_spoilage.math_utils.information_theory import compute_normalized_entropy
from food_spoilage.models.registry import load_checkpoint
from food_spoilage.preprocessing.transforms import ImageInput, preprocess_batch
from food_spoilage.shelf_life.rsl import (
    RSL_HEURISTIC_DISCLOSURE,
    build_rsl_assumptions,
    estimate_rsl_batch,
    resolve_food_rsl_profile,
)
from food_spoilage.utils.device import resolve_device
from food_spoilage.utils.logging import get_logger
from food_spoilage.utils.plotting import configure_matplotlib
from food_spoilage.validation.food_gate import FoodImageValidator, FoodValidationOutcome

configure_matplotlib()
import matplotlib.pyplot as plt  # noqa: E402

FOOD_SAFETY_DISCLAIMER = (
    "Appearance-Only Decision Support: Visual RGB inspection cannot detect microscopic pathogens "
    "(e.g., Salmonella, E. coli, Listeria), invisible toxins, or internal contamination, and is NOT a food safety certificate."
)
CONFIDENCE_INTERPRETATION_NOTE = (
    "Top-class probability reflects calibrated/uncalibrated softmax affinity across the 4 trained "
    "visual classes — it is NOT microbiological food-safety probability or a verified freshness percentage."
)


@dataclass
class SamplePrediction:
    """Complete prediction payload for a single food image (or food-gate rejection)."""

    predicted_stage: int | None
    predicted_label: str | None
    fused_probabilities: dict[str, float]
    individual_probabilities: dict[str, dict[str, float]]
    individual_predicted_stages: dict[str, int]
    entropies_bits: dict[str, float]
    fused_entropy_bits: float | None
    top_confidence: float | None
    review_required: bool
    review_reason: str
    dynamic_weights: dict[str, float]
    calibrated: bool
    temperatures: dict[str, float]
    p_spoil: float | None
    t_amb_celsius: float | None
    rsl_hours: float | None
    rsl_validation_status: str
    rsl_warnings: list[str]
    rsl_days: float | None = None
    rsl_assumptions: dict[str, Any] | None = None
    normalized_uncertainty: float | None = 0.0
    equal_weight_probabilities: dict[str, float] = field(default_factory=dict)
    equal_weight_predicted_stage: int | None = 0
    equal_weight_predicted_label: str | None = ""
    ensemble_disagreement: bool = False
    equal_vs_dynamic_agree: bool = True
    model_outputs: list[dict[str, Any]] = field(default_factory=list)
    mc_dropout: dict[str, Any] | None = None
    faithfulness_metrics: dict[str, Any] | None = None
    gradcam_status: str = "skipped"
    gradcam_heatmaps: dict[str, np.ndarray] = field(default_factory=dict)
    gradcam_overlays: dict[str, np.ndarray] = field(default_factory=dict)
    gradcam_raw_heatmaps_rgb: dict[str, np.ndarray] = field(default_factory=dict)
    ensemble_heatmap: np.ndarray | None = None
    ensemble_overlay: np.ndarray | None = None
    ensemble_raw_heatmap_rgb: np.ndarray | None = None
    food_accepted: bool = True
    validation_status: str = "accepted"
    food_validation: dict[str, Any] | None = None
    safety_disclaimer: str = FOOD_SAFETY_DISCLAIMER
    confidence_note: str = CONFIDENCE_INTERPRETATION_NOTE

    def to_summary_dict(self) -> dict[str, Any]:
        """Convert non-array fields to a JSON-serializable summary dictionary."""
        eq_top_conf = max(self.equal_weight_probabilities.values()) if self.equal_weight_probabilities else 0.0
        unique_stages = sorted(set(self.individual_predicted_stages.values()))
        eq_block = (
            {
                "predicted_stage": self.equal_weight_predicted_stage,
                "predicted_label": self.equal_weight_predicted_label,
                "probabilities": self.equal_weight_probabilities,
                "top_confidence": eq_top_conf,
            }
            if self.food_accepted
            else None
        )
        ens_cmp = (
            {
                "methods_agree": self.equal_vs_dynamic_agree,
                "dynamic_stage": self.predicted_stage,
                "equal_weight_stage": self.equal_weight_predicted_stage,
                "backbone_disagreement": self.ensemble_disagreement,
                "unique_backbone_stages": unique_stages,
                "agreement_summary": (
                    "All backbones agree"
                    if not self.ensemble_disagreement
                    else f"Backbone disagreement across stages {unique_stages}"
                ),
            }
            if self.food_accepted
            else None
        )
        return {
            "food_accepted": self.food_accepted,
            "validation_status": self.validation_status,
            "food_validation": self.food_validation,
            "predicted_stage": self.predicted_stage,
            "predicted_label": self.predicted_label,
            "fused_probabilities": self.fused_probabilities,
            "individual_probabilities": self.individual_probabilities,
            "individual_predicted_stages": self.individual_predicted_stages,
            "model_outputs": self.model_outputs,
            "entropies_bits": self.entropies_bits,
            "fused_entropy_bits": self.fused_entropy_bits,
            "normalized_uncertainty": self.normalized_uncertainty,
            "top_confidence": self.top_confidence,
            "confidence_note": (
                self.confidence_note
                if self.food_accepted
                else "Freshness models were NOT executed because the image did not pass the food validation gate."
            ),
            "review_required": self.review_required,
            "review_reason": self.review_reason,
            "dynamic_weights": self.dynamic_weights,
            "equal_weight_prediction": eq_block,
            "ensemble_comparison": ens_cmp,
            "calibrated": self.calibrated,
            "temperatures": self.temperatures,
            "p_spoil": self.p_spoil,
            "t_amb_celsius": self.t_amb_celsius,
            "rsl_hours": self.rsl_hours,
            "rsl_days": self.rsl_days,
            "rsl_validation_status": self.rsl_validation_status,
            "rsl_disclosure": RSL_HEURISTIC_DISCLOSURE if (self.food_accepted and self.rsl_hours is not None) else None,
            "rsl_assumptions": self.rsl_assumptions,
            "rsl_warnings": self.rsl_warnings,
            "gradcam_status": self.gradcam_status,
            "heatmap_legend": dict(HEATMAP_LEGEND_INFO),
            "faithfulness_metrics": self.faithfulness_metrics,
            "mc_dropout": self.mc_dropout,
            "safety_disclaimer": self.safety_disclaimer,
        }


def _build_rejected_prediction(
    outcome: FoodValidationOutcome,
    calibrated: bool,
    temperatures: dict[str, float],
    validation_status_cfg: str,
) -> SamplePrediction:
    """Create a safe non-spoilage response when the food gate rejects or flags an image uncertain."""
    return SamplePrediction(
        predicted_stage=None,
        predicted_label=None,
        fused_probabilities={},
        individual_probabilities={},
        individual_predicted_stages={},
        entropies_bits={},
        fused_entropy_bits=None,
        normalized_uncertainty=None,
        top_confidence=None,
        review_required=(outcome.validation_status == "uncertain"),
        review_reason=outcome.reason,
        dynamic_weights={},
        equal_weight_probabilities={},
        equal_weight_predicted_stage=None,
        equal_weight_predicted_label=None,
        ensemble_disagreement=False,
        equal_vs_dynamic_agree=False,
        model_outputs=[],
        calibrated=calibrated,
        temperatures=dict(temperatures),
        p_spoil=None,
        t_amb_celsius=None,
        rsl_hours=None,
        rsl_days=None,
        rsl_assumptions=None,
        rsl_validation_status=validation_status_cfg,
        rsl_warnings=[],
        gradcam_status="skipped_food_gate",
        food_accepted=False,
        validation_status=outcome.validation_status,
        food_validation=outcome.to_dict(),
    )


def save_explanation_panel(
    aligned_rgb: np.ndarray,
    prediction: SamplePrediction,
    save_path: str | Path,
) -> Path:
    """Render a side-by-side panel of the input image, per-backbone Grad-CAM++, and ensemble overlay."""
    if not prediction.food_accepted:
        fig, ax = plt.subplots(1, 1, figsize=(5.2, 4.5))
        ax.imshow(aligned_rgb)
        ax.set_title(f"{prediction.validation_status.upper()}: Not Graded\n{prediction.food_validation['user_message'] if prediction.food_validation else ''}")
        ax.axis("off")
        fig.tight_layout()
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out

    cols = 2 + len(prediction.gradcam_overlays)
    fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4.2))

    axes[0].imshow(aligned_rgb)
    axes[0].set_title("Input (224x224)")
    axes[0].axis("off")

    idx = 1
    for name, overlay in prediction.gradcam_overlays.items():
        w = prediction.dynamic_weights[name]
        h = prediction.entropies_bits[name]
        axes[idx].imshow(overlay)
        axes[idx].set_title(f"{name}\nW={w:.3f}, H={h:.3f}b")
        axes[idx].axis("off")
        idx += 1

    if prediction.ensemble_overlay is not None:
        axes[idx].imshow(prediction.ensemble_overlay)
    else:
        axes[idx].imshow(aligned_rgb)
    rsl_txt = (
        f"RSL~={prediction.rsl_hours:.1f}h @ {prediction.t_amb_celsius:.1f}°C"
        if prediction.rsl_hours is not None and prediction.t_amb_celsius is not None
        else "RSL skipped (no temp)"
    )
    axes[idx].set_title(f"Ensemble: Stage {prediction.predicted_stage}\n{rsl_txt}")
    axes[idx].axis("off")

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


class FoodSpoilagePredictor:
    """End-to-end predictor orchestrating preprocessing, ensemble fusion, calibration, Grad-CAM++, and optional RSL."""

    def __init__(
        self,
        models: Mapping[str, nn.Module],
        cfg: AppConfig | None = None,
        temperatures: Mapping[str, float] | None = None,
        food_validator: FoodImageValidator | None = None,
    ) -> None:
        self.cfg = cfg or AppConfig()
        self.device = resolve_device(self.cfg.project.device)
        self.logger = get_logger("food_spoilage.inference")
        self.models = {
            name: models[name].to(self.device).eval()
            for name in self.cfg.models.backbones
        }
        self.ensemble = UncertaintyAwareEnsemble(
            self.models, eps=self.cfg.ensemble.eps
        ).to(self.device).eval()
        self.temperatures = (
            {name: float(temperatures.get(name, 1.0)) for name in self.cfg.models.backbones}
            if temperatures is not None
            else {name: 1.0 for name in self.cfg.models.backbones}
        )
        self.calibrated = temperatures is not None
        self.food_validator = food_validator

    @classmethod
    def from_checkpoints(
        cls,
        checkpoint_paths: Mapping[str, str | Path],
        cfg: AppConfig | None = None,
        temperatures: Mapping[str, float] | None = None,
        food_validator_path: str | Path | None = None,
    ) -> "FoodSpoilagePredictor":
        """Load trained backbones (and optional Food Gate validator) from checkpoints."""
        app_cfg = cfg or AppConfig()
        device = resolve_device(app_cfg.project.device)
        models: dict[str, nn.Module] = {}
        loaded_temps: dict[str, float] = {}
        has_ckpt_temps = False

        for name in app_cfg.models.backbones:
            if name not in checkpoint_paths:
                raise InvalidInputError(f"Missing checkpoint path for backbone '{name}'.")
            model, payload = load_checkpoint(
                checkpoint_paths[name], device=device, expected_backbone=name
            )
            models[name] = model
            if "temperature" in payload:
                loaded_temps[name] = float(payload["temperature"])
                has_ckpt_temps = True

        resolved_temps = temperatures or (loaded_temps if has_ckpt_temps else None)

        food_validator: FoodImageValidator | None = None
        if app_cfg.food_validation.enabled:
            candidate_path = Path(food_validator_path or app_cfg.food_validation.checkpoint_path)
            if food_validator_path is not None or candidate_path.is_file():
                food_validator = FoodImageValidator.from_checkpoint(
                    candidate_path,
                    cfg=app_cfg.food_validation,
                    device=device,
                )

        return cls(
            models=models,
            cfg=app_cfg,
            temperatures=resolved_temps,
            food_validator=food_validator,
        )

    def predict_batch(
        self,
        sources: Sequence[ImageInput],
        t_amb_celsius: float | Sequence[float] | None = None,
        explain: bool = True,
        bgr_ndarray: bool = False,
        compute_faithfulness: bool = False,
        faithfulness_steps: int = 6,
        mc_samples: int = 0,
        food_category: str | None = None,
        bypass_food_gate: bool = False,
    ) -> tuple[list[SamplePrediction], list[np.ndarray]]:
        """Run full validation + ensemble inference on a batch of images.

        Enforces the Food vs Non-Food + OOD Gate before executing the 3-CNN freshness
        ensemble whenever `food_validator` is active and `bypass_food_gate` is False.
        """
        full_tensor, aligned_pils = preprocess_batch(
            sources, cfg=self.cfg.data, bgr_ndarray=bgr_ndarray
        )
        full_tensor = full_tensor.to(self.device)
        aligned_rgbs = [np.asarray(im, dtype=np.uint8) for im in aligned_pils]
        total_batch = len(sources)

        gate_outcomes: list[FoodValidationOutcome | None] = [None] * total_batch
        if self.food_validator is not None and not bypass_food_gate:
            gate_outcomes = list(self.food_validator.evaluate_batch(full_tensor))
            accepted_indices = [
                i for i, o in enumerate(gate_outcomes) if o is not None and o.accepted
            ]
        else:
            accepted_indices = list(range(total_batch))

        if not accepted_indices:
            rejected_only: list[SamplePrediction] = []
            for o in gate_outcomes:
                assert o is not None
                rejected_only.append(
                    _build_rejected_prediction(
                        o,
                        calibrated=self.calibrated,
                        temperatures=self.temperatures,
                        validation_status_cfg=self.cfg.shelf_life.validation_status,
                    )
                )
            self.logger.info(
                "Food gate rejected/held all %d image(s); 3-CNN freshness ensemble skipped.",
                total_batch,
            )
            return rejected_only, aligned_rgbs

        tensor = full_tensor[accepted_indices]
        accepted_rgbs = [aligned_rgbs[i] for i in accepted_indices]
        batch_size = len(accepted_indices)

        with torch.no_grad():
            raw_logits = {
                name: self.models[name](tensor)
                for name in self.cfg.models.backbones
            }
            eval_logits = (
                apply_temperature_scaling(raw_logits, self.temperatures)
                if self.calibrated
                else raw_logits
            )
            ens_pred = self.ensemble.fuse_from_logits(eval_logits)

        fused_entropies, review_flags, review_reasons = classify_review_decision(
            ens_pred.fused_probs,
            entropy_threshold=self.cfg.ensemble.abstention_entropy_threshold,
            min_confidence=self.cfg.ensemble.abstention_min_confidence,
        )
        normalized_uncerts = compute_normalized_entropy(ens_pred.fused_probs)

        mc_res = None
        if mc_samples >= 2:
            mc_res = mc_dropout_predict_ensemble(
                self.models,
                tensor,
                mc_samples=mc_samples,
                eps=self.cfg.ensemble.eps,
                temperatures=self.temperatures if self.calibrated else None,
            )

        # Optional manual temperature for RSL
        resolved_t = (
            t_amb_celsius
            if t_amb_celsius is not None
            else self.cfg.shelf_life.default_t_amb_celsius
        )
        rsl_hours_list: list[float | None]
        rsl_days_list: list[float | None]
        rsl_temp_factors: list[float | None]
        warnings_list: list[list[str]]
        temp_list: list[float | None]

        resolved_profile = resolve_food_rsl_profile(food_category)
        use_custom_cat = resolved_profile["category"] != "generic"
        eff_rsl_base = (
            resolved_profile["rsl_base_hours"] if use_custom_cat else self.cfg.shelf_life.rsl_base_hours
        )
        eff_q10 = float(resolved_profile["q10"]) if use_custom_cat else self.cfg.shelf_life.q10
        eff_t_ref = float(resolved_profile["t_ref_celsius"]) if use_custom_cat else self.cfg.shelf_life.t_ref_celsius
        eff_rsl_status = (
            str(resolved_profile["source_status"])
            if (use_custom_cat and self.cfg.shelf_life.validation_status == "heuristic_unvalidated")
            else self.cfg.shelf_life.validation_status
        )

        p_spoil = (ens_pred.fused_probs[:, 2] + ens_pred.fused_probs[:, 3]).clamp(0.0, 1.0)
        if resolved_t is None:
            rsl_hours_list = [None] * batch_size
            rsl_days_list = [None] * batch_size
            rsl_temp_factors = [None] * batch_size
            warnings_list = [[] for _ in range(batch_size)]
            temp_list = [None] * batch_size
        else:
            if isinstance(resolved_t, (int, float)) and not isinstance(resolved_t, bool):
                temp_tensor: float | torch.Tensor = float(resolved_t)
                temp_list = [float(resolved_t)] * batch_size
            else:
                all_temp_vals = [float(v) for v in resolved_t]
                if len(all_temp_vals) != total_batch:
                    raise InvalidInputError(
                        f"Expected {total_batch} temperature values, got {len(all_temp_vals)}."
                    )
                temp_list = [all_temp_vals[i] for i in accepted_indices]
                temp_tensor = torch.tensor(temp_list, dtype=torch.float32, device=self.device)

            rsl_h, p_spoil, temp_factors, warnings_list = estimate_rsl_batch(
                fused_probs=ens_pred.fused_probs,
                predicted_stages=ens_pred.predicted_stages,
                t_amb_celsius=temp_tensor,
                rsl_base_hours=eff_rsl_base,
                q10=eff_q10,
                t_ref_celsius=eff_t_ref,
                biological_warning_min_c=self.cfg.shelf_life.biological_warning_min_c,
                biological_warning_max_c=self.cfg.shelf_life.biological_warning_max_c,
            )
            rsl_hours_list = [float(v) for v in rsl_h.cpu().tolist()]
            rsl_days_list = [h / 24.0 for h in rsl_hours_list]
            rsl_temp_factors = [float(v) for v in temp_factors.cpu().tolist()]

        cam_res = None
        gradcam_status = "skipped"
        if explain:
            try:
                cam_res = generate_ensemble_gradcam_pp(
                    models=self.models,
                    input_tensor=tensor,
                    ensemble_weights=ens_pred.weights,
                    ensemble_predicted_stages=ens_pred.predicted_stages,
                    rgb_images=accepted_rgbs,
                    target_mode=self.cfg.explainability.target_mode,
                    eps=self.cfg.explainability.eps,
                    alpha=self.cfg.explainability.overlay_alpha,
                    colormap=self.cfg.explainability.colormap,
                )
                gradcam_status = "ok"
            except Exception as exc:
                self.logger.warning("Grad-CAM++ generation failed gracefully: %s", exc)
                cam_res = None
                gradcam_status = "failed"

        class_names = self.cfg.data.class_names or STAGE_NAMES
        num_models = max(len(ens_pred.model_names), 1)
        predictions_accepted: list[SamplePrediction] = []
        for idx in range(batch_size):
            orig_idx = accepted_indices[idx]
            g_out = gate_outcomes[orig_idx]
            fv_dict = (
                g_out.to_dict()
                if g_out is not None
                else {
                    "validation_status": "not_loaded",
                    "accepted": True,
                    "predicted_category": "food",
                    "food_probability": None,
                    "non_food_probability": None,
                    "entropy_bits": None,
                    "free_energy": None,
                    "ood_distance": None,
                    "is_ood": False,
                    "user_message": "Food validation gate checkpoint not configured.",
                    "reason": "Direct 3-CNN inference (food gate disabled or checkpoint absent).",
                    "thresholds": {},
                }
            )
            stage_idx = int(ens_pred.predicted_stages[idx].item())
            equal_stage_idx = int(ens_pred.equal_predicted_stages[idx].item())
            fused_row = ens_pred.fused_probs[idx].cpu().tolist()
            equal_row = ens_pred.equal_probs[idx].cpu().tolist()
            fused_dict = {class_names.get(c, f"Stage {c}"): float(fused_row[c]) for c in range(4)}
            equal_dict = {class_names.get(c, f"Stage {c}"): float(equal_row[c]) for c in range(4)}

            indiv_probs: dict[str, dict[str, float]] = {}
            indiv_stages: dict[str, int] = {}
            entropies_dict: dict[str, float] = {}
            weights_dict: dict[str, float] = {}
            model_outputs: list[dict[str, Any]] = []

            for m_idx, name in enumerate(ens_pred.model_names):
                p_tensor = ens_pred.probs_by_model[name][idx]
                p_row = p_tensor.cpu().tolist()
                p_dict = {class_names.get(c, f"Stage {c}"): float(p_row[c]) for c in range(4)}
                m_stage = int(torch.argmax(p_tensor).item())
                m_ent = float(ens_pred.entropies[idx, m_idx].item())
                m_norm_u = float(compute_normalized_entropy(p_tensor).item())
                m_weight = float(ens_pred.weights[idx, m_idx].item())

                indiv_probs[name] = p_dict
                indiv_stages[name] = m_stage
                entropies_dict[name] = m_ent
                weights_dict[name] = m_weight
                model_outputs.append(
                    {
                        "backbone": name,
                        "predicted_stage": m_stage,
                        "predicted_label": class_names.get(m_stage, f"Stage {m_stage}"),
                        "probabilities": p_dict,
                        "confidence": float(max(p_row)),
                        "entropy_bits": m_ent,
                        "normalized_uncertainty": m_norm_u,
                        "dynamic_weight": m_weight,
                        "equal_weight": 1.0 / float(num_models),
                    }
                )

            heatmaps: dict[str, np.ndarray] = {}
            overlays: dict[str, np.ndarray] = {}
            raw_hm_rgbs: dict[str, np.ndarray] = {}
            ens_hm = None
            ens_ov = None
            ens_raw_rgb = None
            faith_res: dict[str, Any] | None = None

            if cam_res is not None:
                for name in ens_pred.model_names:
                    heatmaps[name] = cam_res.heatmaps_by_model[name][idx].cpu().numpy()
                    overlays[name] = cam_res.overlays_by_model[name][idx]
                    if cam_res.raw_heatmaps_rgb_by_model:
                        raw_hm_rgbs[name] = cam_res.raw_heatmaps_rgb_by_model[name][idx]
                if self.cfg.explainability.compute_ensemble_heatmap:
                    ens_hm = cam_res.ensemble_heatmap[idx].cpu().numpy()
                    ens_ov = cam_res.ensemble_overlays[idx]
                    if cam_res.ensemble_raw_heatmaps_rgb:
                        ens_raw_rgb = cam_res.ensemble_raw_heatmaps_rgb[idx]
                    if compute_faithfulness:
                        faith_res = compute_ensemble_deletion_insertion(
                            models=self.models,
                            image_tensor=tensor[idx : idx + 1],
                            heatmap=cam_res.ensemble_heatmap[idx],
                            target_class=stage_idx,
                            eps=self.cfg.ensemble.eps,
                            temperatures=self.temperatures if self.calibrated else None,
                            steps=faithfulness_steps,
                        )

            pred_obj = SamplePrediction(
                predicted_stage=stage_idx,
                predicted_label=class_names.get(stage_idx, f"Stage {stage_idx}"),
                fused_probabilities=fused_dict,
                individual_probabilities=indiv_probs,
                individual_predicted_stages=indiv_stages,
                entropies_bits=entropies_dict,
                fused_entropy_bits=float(fused_entropies[idx].item()),
                normalized_uncertainty=float(normalized_uncerts[idx].item()),
                top_confidence=float(max(fused_row)),
                review_required=bool(review_flags[idx]),
                review_reason=review_reasons[idx],
                dynamic_weights=weights_dict,
                equal_weight_probabilities=equal_dict,
                equal_weight_predicted_stage=equal_stage_idx,
                equal_weight_predicted_label=class_names.get(equal_stage_idx, f"Stage {equal_stage_idx}"),
                ensemble_disagreement=len(set(indiv_stages.values())) > 1,
                equal_vs_dynamic_agree=(stage_idx == equal_stage_idx),
                model_outputs=model_outputs,
                calibrated=self.calibrated,
                temperatures=dict(self.temperatures),
                p_spoil=float(p_spoil[idx].item()),
                t_amb_celsius=temp_list[idx],
                rsl_hours=rsl_hours_list[idx],
                rsl_days=rsl_days_list[idx],
                rsl_assumptions=(
                    build_rsl_assumptions(
                        predicted_stage=stage_idx,
                        rsl_base_stage_hours=float(eff_rsl_base[stage_idx]),
                        p_spoil=float(p_spoil[idx].item()),
                        t_amb_celsius=float(temp_list[idx]),
                        temperature_factor=float(rsl_temp_factors[idx] or 1.0),
                        rsl_hours=float(rsl_hours_list[idx] or 0.0),
                        rsl_base_hours=eff_rsl_base,
                        q10=eff_q10,
                        t_ref_celsius=eff_t_ref,
                        validation_status=eff_rsl_status,
                        food_category=str(resolved_profile["category"]),
                        profile_note=str(resolved_profile["reference_note"]),
                    )
                    if rsl_hours_list[idx] is not None and temp_list[idx] is not None
                    else None
                ),
                rsl_validation_status=eff_rsl_status,
                rsl_warnings=warnings_list[idx],
                gradcam_status=gradcam_status,
                gradcam_heatmaps=heatmaps,
                gradcam_overlays=overlays,
                gradcam_raw_heatmaps_rgb=raw_hm_rgbs,
                ensemble_heatmap=ens_hm,
                ensemble_overlay=ens_ov,
                ensemble_raw_heatmap_rgb=ens_raw_rgb,
                mc_dropout=(
                    {
                        "mc_samples": int(mc_res.mc_samples),
                        "predictive_entropy_bits": float(mc_res.fused_predictive_entropy[idx].item()),
                        "aleatoric_expected_entropy_bits": float(mc_res.fused_expected_entropy[idx].item()),
                        "epistemic_mutual_information_bits": float(mc_res.fused_mutual_information[idx].item()),
                        "mean_prob_std": float(mc_res.fused_prob_std[idx].mean().item()),
                        "per_model_mutual_information_bits": {
                            m_n: float(mc_res.mutual_information_by_model[m_n][idx].item())
                            for m_n in mc_res.model_names
                        },
                        "mc_fused_probabilities": {
                            class_names.get(c, f"Stage {c}"): float(mc_res.fused_mean_probs[idx, c].item())
                            for c in range(4)
                        },
                    }
                    if mc_res is not None
                    else None
                ),
                faithfulness_metrics=faith_res,
                food_accepted=True,
                validation_status=(g_out.validation_status if g_out is not None else "not_loaded"),
                food_validation=fv_dict,
            )
            predictions_accepted.append(pred_obj)

        # Reassemble full batch order so accepted and rejected/uncertain items stay aligned
        final_predictions: list[SamplePrediction] = []
        acc_cursor = 0
        acc_set = set(accepted_indices)
        for orig_idx in range(total_batch):
            if orig_idx in acc_set:
                final_predictions.append(predictions_accepted[acc_cursor])
                acc_cursor += 1
            else:
                o = gate_outcomes[orig_idx]
                assert o is not None
                final_predictions.append(
                    _build_rejected_prediction(
                        o,
                        calibrated=self.calibrated,
                        temperatures=self.temperatures,
                        validation_status_cfg=self.cfg.shelf_life.validation_status,
                    )
                )

        self.logger.info(
            "Inference completed for %d/%d accepted image(s) | calibrated=%s | explain=%s (%s)",
            batch_size,
            total_batch,
            self.calibrated,
            explain,
            gradcam_status,
        )
        return final_predictions, aligned_rgbs

    def predict(
        self,
        source: ImageInput,
        t_amb_celsius: float | None = None,
        explain: bool = True,
        bgr_ndarray: bool = False,
        compute_faithfulness: bool = False,
    ) -> SamplePrediction:
        """Convenience wrapper for single-image inference."""
        preds, _ = self.predict_batch(
            sources=[source],
            t_amb_celsius=t_amb_celsius,
            explain=explain,
            bgr_ndarray=bgr_ndarray,
            compute_faithfulness=compute_faithfulness,
        )
        return preds[0]
