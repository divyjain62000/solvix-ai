from functools import lru_cache

from frontend.api.base_client import BaseAPIClient
from frontend.api.local_client import LocalAPIClient
from frontend.config.settings import settings
from frontend.services.dataset_service import DatasetService


@lru_cache(maxsize=1)
def get_api_client() -> BaseAPIClient:
    """Return the configured API client."""

    if settings.api_mode == "local":
        return LocalAPIClient()

    raise ValueError(f"Unsupported API mode: {settings.api_mode}")


@lru_cache(maxsize=1)
def get_dataset_service() -> DatasetService:
    """Return the shared dataset service."""

    return DatasetService(api_client=get_api_client())
