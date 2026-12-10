"""FastAPI service exposing multi-model food spoilage inference and evaluation status."""

from food_spoilage.api.server import create_app

__all__ = ["create_app"]
