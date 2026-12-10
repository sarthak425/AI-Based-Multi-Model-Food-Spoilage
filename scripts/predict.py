"""CLI for single-image inference, Grad-CAM++ localization, and RSL estimation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from food_spoilage.config import load_config
from food_spoilage.inference.predictor import FoodSpoilagePredictor, save_explanation_panel
from food_spoilage.utils.logging import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict food freshness stage, Grad-CAM++ heatmaps, and RSL."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--t-amb", type=float, default=None, help="Ambient temperature (°C).")
    parser.add_argument("--effnet-ckpt", type=Path, required=True)
    parser.add_argument("--mobilenet-ckpt", type=Path, required=True)
    parser.add_argument("--densenet-ckpt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/predictions"))
    parser.add_argument("--no-explain", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger("food_spoilage.predict")

    predictor = FoodSpoilagePredictor.from_checkpoints(
        checkpoint_paths={
            "efficientnet_b0": args.effnet_ckpt,
            "mobilenet_v2": args.mobilenet_ckpt,
            "densenet121": args.densenet_ckpt,
        },
        cfg=cfg,
    )

    preds, aligned_rgbs = predictor.predict_batch(
        sources=[args.image],
        t_amb_celsius=args.t_amb,
        explain=not args.no_explain,
    )
    pred = preds[0]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    json_out = args.output_dir / f"{stem}_prediction.json"
    with json_out.open("w", encoding="utf-8") as handle:
        json.dump(pred.to_summary_dict(), handle, indent=2)

    if not args.no_explain:
        panel_out = args.output_dir / f"{stem}_gradcam_panel.png"
        save_explanation_panel(
            aligned_rgb=np.asarray(aligned_rgbs[0], dtype=np.uint8),
            prediction=pred,
            save_path=panel_out,
        )
        logger.info("Saved Grad-CAM++ panel to %s", panel_out)

    logger.info(
        "Prediction: Stage %d (%s) | RSL=%.2f h @ %.1f°C | Summary=%s",
        pred.predicted_stage,
        pred.predicted_label,
        pred.rsl_hours,
        pred.t_amb_celsius,
        json_out,
    )


if __name__ == "__main__":
    main()

