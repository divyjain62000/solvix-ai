"""Application workflows for dataset export."""

import io

from backend.core.ingestion.models import PersistentDatasetMetadata
from backend.core.versioning.models import DatasetVersion
from backend.infrastructure.database.mongodb import mongodb
from backend.infrastructure.database.repositories.dataset_metadata_repository import (
    DatasetMetadataRepository,
)
from backend.infrastructure.database.repositories.version_repository import (
    VersionRepository,
)
from backend.infrastructure.storage.dataset_repository import DatasetRepository


async def get_dataset_export_context(
    dataset_id: str,
) -> tuple[PersistentDatasetMetadata | None, list[DatasetVersion]]:
    """Retrieve dataset metadata and its version history."""

    if not dataset_id or not dataset_id.strip():
        raise ValueError("Dataset ID cannot be empty.")

    try:
        await mongodb.connect()

        metadata_repository = DatasetMetadataRepository()
        version_repository = VersionRepository()

        metadata = await metadata_repository.get_by_id(dataset_id)

        if metadata is None:
            return None, []

        versions = await version_repository.get_history(dataset_id)

        return metadata, versions

    finally:
        await mongodb.disconnect()


def create_csv_export(
    dataset_id: str,
    version_id: str,
    processing_mode: str,
    chunk_size: int = 100_000,
) -> bytes:
    """Generate a CSV download from a stored dataset version."""

    if not dataset_id or not dataset_id.strip():
        raise ValueError("Dataset ID cannot be empty.")

    if not version_id or not version_id.strip():
        raise ValueError("Version ID cannot be empty.")

    repository = DatasetRepository()
    csv_buffer = io.StringIO()

    if processing_mode == "in_memory":
        dataframe = repository.load_dataframe(
            dataset_id=dataset_id,
            version_id=version_id,
        )

        if len(dataframe.columns) == 0:
            raise ValueError("The selected dataset has no columns.")

        dataframe.to_csv(
            csv_buffer,
            index=False,
        )

    elif processing_mode == "chunked":
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("Chunk size must be a positive integer.")

        chunks = repository.load_chunks(
            dataset_id=dataset_id,
            version_id=version_id,
            chunk_size=chunk_size,
        )

        has_written_data = False

        for chunk in chunks:
            if len(chunk.columns) == 0:
                raise ValueError("The selected dataset has no columns.")

            chunk.to_csv(
                csv_buffer,
                index=False,
                header=not has_written_data,
            )

            has_written_data = True

        if not has_written_data:
            raise ValueError("The selected dataset version is empty.")

    else:
        raise ValueError(f"Unsupported processing mode: {processing_mode}")

    return csv_buffer.getvalue().encode("utf-8-sig")
