"""Food-versus-non-food image validation and out-of-distribution rejection module."""

from food_spoilage.validation.food_gate import (
    FOOD_GATE_CLASSES,
    FOOD_INDEX,
    NON_FOOD_INDEX,
    REJECTION_USER_MESSAGE,
    UNCERTAIN_USER_MESSAGE,
    FoodImageValidator,
    FoodValidationOutcome,
    FoodValidatorNet,
    compute_binary_classification_metrics,
    evaluate_food_gate,
    fit_food_gate_calibration,
    load_food_validator_checkpoint,
    save_food_validator_checkpoint,
)

__all__ = [
    "FOOD_GATE_CLASSES",
    "FOOD_INDEX",
    "NON_FOOD_INDEX",
    "REJECTION_USER_MESSAGE",
    "UNCERTAIN_USER_MESSAGE",
    "FoodImageValidator",
    "FoodValidationOutcome",
    "FoodValidatorNet",
    "compute_binary_classification_metrics",
    "evaluate_food_gate",
    "fit_food_gate_calibration",
    "load_food_validator_checkpoint",
    "save_food_validator_checkpoint",
]
