"""Coordinate dataset cleaning, versioning, and profile persistence."""

from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pandas as pd

from backend.application.dataset_profiling_service import (
    DatasetProfilingService,
)
from backend.core.cleaning.models import (
    CleaningConfig,
    CleaningResult,
)
from backend.core.cleaning.service import CleaningService
from backend.core.ingestion.models import (
    DatasetMetadata,
    IngestionResult,
    PersistentDatasetMetadata,
)
from backend.core.profiling.models import DatasetProfile
from backend.core.versioning.models import DatasetVersion
from backend.infrastructure.database.repositories.dataset_metadata_repository import (
    DatasetMetadataRepository,
)
from backend.infrastructure.database.repositories.profile_repository import (
    ProfileRepository,
)
from backend.infrastructure.database.repositories.version_repository import (
    VersionRepository,
)
from backend.infrastructure.storage.dataset_repository import (
    DatasetRepository,
)


class DatasetCleaningService:
    """Coordinate dataset cleaning, persistence, and profiling."""

    def __init__(
        self,
        cleaning_service: CleaningService | None = None,
        dataset_repository: DatasetRepository | None = None,
        metadata_repository: DatasetMetadataRepository | None = None,
        version_repository: VersionRepository | None = None,
        profile_repository: ProfileRepository | None = None,
        profiling_service: DatasetProfilingService | None = None,
    ) -> None:

        self.cleaning_service = (
            cleaning_service if cleaning_service is not None else CleaningService()
        )

        self.dataset_repository = (
            dataset_repository
            if dataset_repository is not None
            else DatasetRepository()
        )

        self.metadata_repository = (
            metadata_repository
            if metadata_repository is not None
            else DatasetMetadataRepository()
        )

        self.version_repository = (
            version_repository
            if version_repository is not None
            else VersionRepository()
        )

        self.profile_repository = (
            profile_repository
            if profile_repository is not None
            else ProfileRepository()
        )

        self.profiling_service = (
            profiling_service
            if profiling_service is not None
            else DatasetProfilingService()
        )

    async def clean_dataset(
        self,
        dataset_id: str,
        cleaning_config: CleaningConfig,
    ) -> CleaningResult:
        """Clean the active dataset and persist it as a new version."""

        # 1. Retrieve active dataset context.
        metadata, parent_version_id, profile = await self._get_active_dataset_context(
            dataset_id
        )

        # 2. Load the active dataset.
        dataframe, chunks = self._load_dataset(
            metadata,
            dataset_id,
            parent_version_id,
        )

        # 3. Reconstruct ingestion result.
        ingestion_result = self._build_ingestion_result(
            metadata,
            dataset_id,
            dataframe,
            chunks,
        )

        # 4. Execute cleaning.
        cleaning_result = self.cleaning_service.clean(
            ingestion_result,
            profile,
            cleaning_config,
        )

        # 5. Generate new version identifiers.
        latest_version = await self.version_repository.get_latest(dataset_id)

        if latest_version is None:
            raise ValueError(f"Version metadata not found for dataset: {dataset_id}")

        next_version_number = latest_version.version_number + 1
        new_version_id = str(uuid4())
        operation_id = str(uuid4())

        new_version = DatasetVersion(
            version_id=new_version_id,
            dataset_id=dataset_id,
            version_number=next_version_number,
            parent_version_id=parent_version_id,
            operation_id=operation_id,
            description="Dataset cleaned",
        )

        # 6. Persist the new version.
        await self._persist_cleaned_version(
            cleaning_result=cleaning_result,
            metadata=metadata,
            version=new_version,
            previous_version_id=parent_version_id,
        )

        cleaning_result.version_id = new_version_id

        return cleaning_result

    async def _get_active_dataset_context(
        self,
        dataset_id: str,
    ) -> tuple[PersistentDatasetMetadata, str, DatasetProfile]:
        """Retrieve metadata, active version, and its profile."""

        if not dataset_id or not dataset_id.strip():
            raise ValueError("Dataset ID cannot be empty.")

        metadata = await self.metadata_repository.get_by_id(dataset_id)

        if metadata is None:
            raise ValueError(f"Dataset not found: {dataset_id}")

        version_id = metadata.active_version_id

        if not version_id or not version_id.strip():
            raise ValueError("Active dataset version ID cannot be empty.")

        if not self.dataset_repository.version_exists(
            dataset_id,
            version_id,
        ):
            raise FileNotFoundError(
                f"Dataset version not found: {dataset_id}/{version_id}"
            )

        profile = await self.profile_repository.get_by_version(
            dataset_id,
            version_id,
        )

        if profile is None:
            raise ValueError(
                f"Profile not found for dataset version: " f"{dataset_id}/{version_id}"
            )

        return metadata, version_id, profile

    def _load_dataset(
        self,
        metadata: PersistentDatasetMetadata,
        dataset_id: str,
        version_id: str,
    ) -> tuple[pd.DataFrame | None, Iterator[pd.DataFrame] | None]:
        """Load a dataset version according to its processing mode."""

        if metadata.processing_mode == "in_memory":
            dataframe = self.dataset_repository.load_dataframe(
                dataset_id,
                version_id,
            )

            if dataframe is None:
                raise ValueError("Loaded dataset is empty or unavailable.")

            return dataframe, None

        if metadata.processing_mode == "chunked":
            chunk_size = metadata.ingestion_config.get(
                "chunk_size",
                100_000,
            )

            if type(chunk_size) is not int or chunk_size <= 0:
                raise ValueError("Invalid chunk_size in ingestion configuration.")

            chunks = self.dataset_repository.load_chunks(
                dataset_id,
                version_id,
                chunk_size,
            )

            return None, chunks

        raise ValueError(f"Unsupported processing mode: {metadata.processing_mode}")

    @staticmethod
    def _build_ingestion_result(
        metadata: PersistentDatasetMetadata,
        dataset_id: str,
        dataframe: pd.DataFrame | None,
        chunks: Iterator[pd.DataFrame] | None,
    ) -> IngestionResult:
        """Reconstruct an IngestionResult for the cleaning engine."""

        ingestion_metadata = DatasetMetadata(
            filename=metadata.filename,
            file_size_bytes=metadata.file_size_bytes,
            processing_mode=metadata.processing_mode,
        )

        return IngestionResult(
            dataset_id=dataset_id,
            filename=metadata.filename,
            file_path=Path(metadata.filename),
            metadata=ingestion_metadata,
            dataframe=dataframe,
            chunks=chunks,
        )

    async def _persist_cleaned_version(
        self,
        cleaning_result: CleaningResult,
        metadata: PersistentDatasetMetadata,
        version: DatasetVersion,
        previous_version_id: str,
    ) -> None:
        """Persist a cleaned version with rollback on failure."""

        dataset_id = version.dataset_id
        version_id = version.version_id

        dataset_save_attempted = False
        version_saved = False

        try:
            # 1. Save the cleaned dataset.
            dataset_save_attempted = True

            if cleaning_result.dataframe is not None:
                self.dataset_repository.save_version(
                    cleaning_result.dataframe,
                    dataset_id,
                    version_id,
                )

            elif cleaning_result.chunks is not None:
                self.dataset_repository.save_version_from_chunks(
                    cleaning_result.chunks,
                    dataset_id,
                    version_id,
                )

                # The original lazy iterator has been consumed.
                # Reopen the saved version for the returned result.
                chunk_size = metadata.ingestion_config.get(
                    "chunk_size",
                    100_000,
                )

                cleaning_result.chunks = self.dataset_repository.load_chunks(
                    dataset_id,
                    version_id,
                    chunk_size,
                )

            else:
                raise ValueError("CleaningResult contains no dataset data.")

            # 2. Save version metadata.
            await self.version_repository.save(version)
            version_saved = True

            # 3. Generate and persist the new version's profile.
            await self.profiling_service.profile_dataset(
                dataset_id=dataset_id,
                version_id=version_id,
            )

            # 4. Activate the new version only after successful profiling.
            updated_metadata = await self.metadata_repository.update_active_version(
                dataset_id,
                version_id,
            )

            if updated_metadata is None:
                raise ValueError("Failed to update the active dataset version.")

        except Exception:
            # Roll back any artifacts created for this version.
            try:
                await self.profile_repository.delete_by_version(
                    dataset_id,
                    version_id,
                )
            except Exception:
                pass

            if version_saved:
                try:
                    await self.version_repository.delete_by_id(
                        dataset_id,
                        version_id,
                    )
                except Exception:
                    pass

            if dataset_save_attempted:
                try:
                    self.dataset_repository.delete_version(
                        dataset_id,
                        version_id,
                    )
                except Exception:
                    pass

            raise
