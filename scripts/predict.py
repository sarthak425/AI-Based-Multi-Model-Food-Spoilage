"""CLI for single-image inference, Grad-CAM++ localization, and optional manual-temperature RSL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from food_spoilage.config import load_config
import numpy as np

from food_spoilage.inference.predictor import FoodSpoilagePredictor, save_explanation_panel
from food_spoilage.utils.logging import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict food freshness stage, uncertainty, Grad-CAM++, and optional manual RSL."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--t-amb",
        type=float,
        default=None,
        help="Optional manual ambient temperature (°C). Omit for visual classification only.",
    )
    parser.add_argument("--effnet-ckpt", type=Path, default=None)
    parser.add_argument("--mobilenet-ckpt", type=Path, default=None)
    parser.add_argument("--densenet-ckpt", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/predictions"))
    parser.add_argument("--no-explain", action="store_true")
    parser.add_argument("--mc-samples", type=int, default=0, help="Enable MC Dropout (e.g. 10).")
    parser.add_argument("--food-category", type=str, default="generic", help="Optional heuristic food category profile.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("food_spoilage.predict")
    base_out = Path(cfg.project.output_dir)

    predictor = FoodSpoilagePredictor.from_checkpoints(
        checkpoint_paths={
            "efficientnet_b0": args.effnet_ckpt
            or (base_out / "efficientnet_b0" / "checkpoints" / "best_efficientnet_b0.pt"),
            "mobilenet_v2": args.mobilenet_ckpt
            or (base_out / "mobilenet_v2" / "checkpoints" / "best_mobilenet_v2.pt"),
            "densenet121": args.densenet_ckpt
            or (base_out / "densenet121" / "checkpoints" / "best_densenet121.pt"),
        },
        cfg=cfg,
    )

    preds, aligned_rgbs = predictor.predict_batch(
        sources=[args.image],
        t_amb_celsius=args.t_amb,
        explain=not args.no_explain,
        mc_samples=args.mc_samples,
        food_category=args.food_category,
    )
    pred = preds[0]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    json_out = args.output_dir / f"{stem}_prediction.json"
    with json_out.open("w", encoding="utf-8") as handle:
        json.dump(pred.to_summary_dict(), handle, indent=2)

    if not args.no_explain and pred.gradcam_status == "ok":
        panel_out = args.output_dir / f"{stem}_gradcam_panel.png"
        save_explanation_panel(
            aligned_rgb=np.asarray(aligned_rgbs[0], dtype=np.uint8),
            prediction=pred,
            save_path=panel_out,
        )
        logger.info("Saved Grad-CAM++ panel to %s", panel_out)

    if not pred.food_accepted:
        fv = pred.food_validation or {}
        logger.warning(
            "Image %s (%s): %s | Reason: %s | Summary=%s",
            str(pred.validation_status).upper(),
            fv.get("predicted_category"),
            fv.get("user_message"),
            fv.get("reason"),
            json_out,
        )
        return

    rsl_msg = (
        f"RSL~={pred.rsl_hours:.2f} h @ {pred.t_amb_celsius:.1f}°C ({pred.rsl_validation_status})"
        if pred.rsl_hours is not None and pred.t_amb_celsius is not None
        else "RSL skipped (no manual temperature)"
    )
    logger.info(
        "Stage %d (%s) | conf=%.3f H=%.3f bits | review=%s | %s | Summary=%s",
        pred.predicted_stage,
        pred.predicted_label,
        pred.top_confidence,
        pred.fused_entropy_bits,
        pred.review_required,
        rsl_msg,
        json_out,
    )


if __name__ == "__main__":
    main()
