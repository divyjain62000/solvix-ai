
from pathlib import Path
from typing import Any

from frontend.api.base_client import BaseAPIClient


class DatasetService:
    """Provide dataset operations to frontend pages."""

    def __init__(self, api_client: BaseAPIClient) -> None:
        self.api_client = api_client

    async def upload_dataset(
        self,
        file_path: Path,
    ) -> dict[str, Any]:
        """Upload and ingest a dataset."""

        return await self.api_client.ingest_dataset(file_path)
