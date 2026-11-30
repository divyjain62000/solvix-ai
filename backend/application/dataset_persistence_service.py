
"""Coordinate dataset persistence across storage and database."""

from dataclasses import asdict

from backend.core.ingestion.models import (
    IngestionConfig,
    IngestionResult,
    PersistentDatasetMetadata,
)
from backend.core.versioning.models import DatasetVersion
from backend.infrastructure.database.repositories.dataset_metadata_repository import (
    DatasetMetadataRepository,
)
from backend.infrastructure.database.repositories.version_repository import (
    VersionRepository,
)
from backend.infrastructure.storage.dataset_repository import DatasetRepository


class DatasetPersistenceService:
    """Coordinate dataset persistence across storage and database."""

    def __init__(
        self,
        dataset_repository: DatasetRepository | None = None,
        metadata_repository: DatasetMetadataRepository | None = None,
        version_repository: VersionRepository | None = None,
    ) -> None:
        self.dataset_repository = (
            dataset_repository or DatasetRepository()
        )
        self.metadata_repository = (
            metadata_repository or DatasetMetadataRepository()
        )
        self.version_repository = (
            version_repository or VersionRepository()
        )

    async def persist(
        self,
        result: IngestionResult,
        config: IngestionConfig,
    ) -> PersistentDatasetMetadata:
        """Persist original dataset, initial version, and metadata."""

        original_saved = False
        version_file_saved = False
        version_metadata_saved = False

        version_id = "v1"

        try:
            # 1. Persist immutable original CSV.
            original_file_key = self.dataset_repository.save_original(
                source_path=result.file_path,
                dataset_id=result.dataset_id,
            )
            original_saved = True

            # 2. Persist initial dataset version as Parquet.
            if result.dataframe is not None:
                self.dataset_repository.save_version(
                    dataframe=result.dataframe,
                    dataset_id=result.dataset_id,
                    version_id=version_id,
                )

            elif result.chunks is not None:
                self.dataset_repository.save_version_from_chunks(
                    chunks=result.chunks,
                    dataset_id=result.dataset_id,
                    version_id=version_id,
                )

            else:
                raise ValueError(
                    "IngestionResult contains no dataset data"
                )

            version_file_saved = True

            # 3. Register initial version in version history.
            initial_version = DatasetVersion(
                version_id=version_id,
                dataset_id=result.dataset_id,
                version_number=1,
                parent_version_id=None,
                operation_id=None,
                checkpoint_reference=None,
                description="Initial dataset version",
            )

            await self.version_repository.save(initial_version)
            version_metadata_saved = True

            # 4. Prepare persistent ingestion configuration.
            ingestion_config = asdict(config)
            ingestion_config["storage_dir"] = str(
                ingestion_config["storage_dir"]
            )

            # 5. Persist dataset metadata.
            metadata = PersistentDatasetMetadata(
                dataset_id=result.dataset_id,
                filename=result.filename,
                original_file_key=original_file_key,
                file_size_bytes=result.metadata.file_size_bytes,
                processing_mode=result.metadata.processing_mode,
                ingestion_config=ingestion_config,
                active_version_id=version_id,
            )

            await self.metadata_repository.save(metadata)

            return metadata

        except Exception as persistence_error:
            # Roll back version metadata if it was saved.
            if version_metadata_saved:
                try:
                    await self.version_repository.delete_by_id(
                        result.dataset_id,
                        version_id,
                    )
                except Exception as cleanup_error:
                    persistence_error.add_note(
                        "Failed to clean up initial version metadata: "
                        f"{cleanup_error}"
                    )

            # Roll back the Parquet version file.
            if version_file_saved:
                try:
                    self.dataset_repository.delete_version(
                        result.dataset_id,
                        version_id,
                    )
                except Exception as cleanup_error:
                    persistence_error.add_note(
                        "Failed to clean up initial version file: "
                        f"{cleanup_error}"
                    )

            # Roll back the original CSV.
            if original_saved:
                try:
                    self.dataset_repository.delete_original(
                        result.dataset_id
                    )
                except Exception as cleanup_error:
                    persistence_error.add_note(
                        "Failed to clean up original dataset: "
                        f"{cleanup_error}"
                    )

            raise
