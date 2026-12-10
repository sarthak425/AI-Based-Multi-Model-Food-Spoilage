"""End-to-end food spoilage, Grad-CAM++, and shelf-life inference pipeline."""

from food_spoilage.inference.predictor import (
    FOOD_SAFETY_DISCLAIMER,
    FoodSpoilagePredictor,
    SamplePrediction,
    save_explanation_panel,
)

__all__ = [
    "FOOD_SAFETY_DISCLAIMER",
    "FoodSpoilagePredictor",
    "SamplePrediction",
    "save_explanation_panel",
]

