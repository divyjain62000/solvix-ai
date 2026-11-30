"""Coordinate dataset version management."""

from backend.core.versioning.models import DatasetVersion
from backend.infrastructure.database.repositories.dataset_metadata_repository import (
    DatasetMetadataRepository,
)
from backend.infrastructure.database.repositories.version_repository import (
    VersionRepository,
)
from backend.infrastructure.storage.dataset_repository import DatasetRepository


class DatasetVersionService:
    """Manage dataset version history and active versions."""

    def __init__(
        self,
        version_repository: VersionRepository | None = None,
        metadata_repository: DatasetMetadataRepository | None = None,
        dataset_repository: DatasetRepository | None = None,
    ):
        self.version_repository = version_repository or VersionRepository()
        self.metadata_repository = metadata_repository or DatasetMetadataRepository()
        self.dataset_repository = dataset_repository or DatasetRepository()

    async def get_version_history(
        self,
        dataset_id: str,
    ) -> list[DatasetVersion]:
        """Retrieve all versions of a dataset."""
        if not dataset_id:
            raise ValueError("Dataset ID is required.")

        return await self.version_repository.get_history(dataset_id)

    async def get_version(
        self,
        dataset_id: str,
        version_id: str,
    ) -> DatasetVersion | None:
        """Retrieve a specific dataset version."""
        if not dataset_id:
            raise ValueError("Dataset ID is required.")

        if not version_id:
            raise ValueError("Version ID is required.")

        return await self.version_repository.get_by_id(
            dataset_id,
            version_id,
        )

    async def get_latest_version(
        self,
        dataset_id: str,
    ) -> DatasetVersion | None:
        """Retrieve the latest version of a dataset."""
        if not dataset_id:
            raise ValueError("Dataset ID is required.")

        return await self.version_repository.get_latest(dataset_id)

    async def switch_active_version(
        self,
        dataset_id: str,
        version_id: str,
    ) -> DatasetVersion:
        """Switch the active dataset version."""
        if not dataset_id:
            raise ValueError("Dataset ID is required.")

        if not version_id:
            raise ValueError("Version ID is required.")

        metadata = await self.metadata_repository.get_by_id(dataset_id)

        if metadata is None:
            raise ValueError(f"Dataset '{dataset_id}' was not found.")

        version = await self.version_repository.get_by_id(
            dataset_id,
            version_id,
        )

        if version is None:
            raise ValueError(
                f"Version '{version_id}' was not found for dataset '{dataset_id}'."
            )

        if not self.dataset_repository.version_exists(
            dataset_id,
            version_id,
        ):
            raise FileNotFoundError(
                f"Dataset version file '{version_id}' does not exist."
            )

        updated_metadata = await self.metadata_repository.update_active_version(
            dataset_id,
            version_id,
        )

        if updated_metadata is None:
            raise RuntimeError("Failed to update the active dataset version.")

        return version
