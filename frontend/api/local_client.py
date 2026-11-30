from pathlib import Path
from typing import Any

from backend.application.dataset_ingestion_service import (
    DatasetIngestionService,
)

from frontend.api.base_client import BaseAPIClient


class LocalAPIClient(BaseAPIClient):
    """Communicate with backend application services locally."""

    def __init__(
        self,
        ingestion_service: DatasetIngestionService | None = None,
    ) -> None:
        self.ingestion_service = ingestion_service or DatasetIngestionService()

    async def ingest_dataset(
        self,
        file_path: Path,
    ) -> dict[str, Any]:
        metadata = await self.ingestion_service.ingest(file_path)

        return {
            "dataset_id": metadata.dataset_id,
            "filename": metadata.filename,
            "active_version_id": metadata.active_version_id,
            "file_size_bytes": metadata.file_size_bytes,
            "processing_mode": metadata.processing_mode,
        }