"""Backend workflow for dataset ingestion."""

from pathlib import Path

from backend.application.dataset_ingestion_service import (
    DatasetIngestionService,
)
from backend.core.ingestion.models import PersistentDatasetMetadata
from backend.infrastructure.database.mongodb import mongodb


async def ingest_dataset(
    file_path: Path | str,
) -> PersistentDatasetMetadata:
    """Execute ingestion within a single MongoDB event loop."""

    try:
        await mongodb.connect()

        ingestion_service = DatasetIngestionService()

        return await ingestion_service.ingest(file_path)

    finally:
        await mongodb.disconnect()
