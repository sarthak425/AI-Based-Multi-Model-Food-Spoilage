"""Domain-specific exceptions for the food spoilage detection framework."""


class FoodSpoilageError(Exception):
    """Base exception for all errors raised by food_spoilage."""


class ConfigurationError(FoodSpoilageError):
    """Raised when configuration YAML values fail schema or scientific validation."""


class InvalidInputError(FoodSpoilageError):
    """Raised when an image, tensor, temperature, or probability input is invalid."""


class DatasetIntegrityError(FoodSpoilageError):
    """Raised when dataset manifests, splits, or image-label integrity checks fail."""


class CheckpointError(FoodSpoilageError):
    """Raised when saving, loading, or validating model checkpoints fails."""

