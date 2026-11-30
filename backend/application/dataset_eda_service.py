"""Coordinate dataset EDA execution."""

from backend.core.eda.models import EDAResult
from backend.core.eda.service import EDAService
from backend.infrastructure.database.repositories.dataset_metadata_repository import (
    DatasetMetadataRepository,
)
from backend.infrastructure.database.repositories.profile_repository import (
    ProfileRepository,
)
from backend.infrastructure.storage.dataset_repository import (
    DatasetRepository,
)


class DatasetEDAService:
    """Load a dataset version and execute exploratory data analysis."""

    def __init__(
        self,
        eda_service: EDAService | None = None,
        dataset_repository: DatasetRepository | None = None,
        metadata_repository: DatasetMetadataRepository | None = None,
        profile_repository: ProfileRepository | None = None,
    ) -> None:
        self.eda_service = eda_service or EDAService()

        self.dataset_repository = dataset_repository or DatasetRepository()

        self.metadata_repository = metadata_repository or DatasetMetadataRepository()

        self.profile_repository = profile_repository or ProfileRepository()

    async def analyze_dataset(
        self,
        dataset_id: str,
        version_id: str | None = None,
        method: str = "pearson",
        bins: int = 10,
        distribution_columns: list[str] | None = None,
        relationship_pairs: list[tuple[str, str]] | None = None,
        max_relationship_pairs: int = 100,
    ) -> EDAResult:
        """Analyze a specific dataset version."""

        # 1. Validate dataset ID
        if not dataset_id or not dataset_id.strip():
            raise ValueError("Dataset ID is required.")

        # 2. Retrieve dataset metadata
        metadata = await self.metadata_repository.get_by_id(dataset_id)

        if metadata is None:
            raise ValueError(f"Dataset not found: {dataset_id}")

        # 3. Resolve target version
        target_version_id = (
            version_id if version_id is not None else metadata.active_version_id
        )

        if not target_version_id or not target_version_id.strip():
            raise ValueError("Dataset version ID cannot be empty.")

        # 4. Verify version exists
        if not self.dataset_repository.version_exists(
            dataset_id,
            target_version_id,
        ):
            raise FileNotFoundError(
                f"Dataset version not found: " f"{dataset_id}/{target_version_id}"
            )

        # 5. Retrieve the saved profile for this exact version
        profile = await self.profile_repository.get_by_version(
            dataset_id,
            target_version_id,
        )

        if profile is None:
            raise ValueError(
                f"Dataset profile not found for version: "
                f"{dataset_id}/{target_version_id}. "
                "Profile the dataset before running EDA."
            )

        # 6. Load and analyze according to processing mode
        if metadata.processing_mode == "in_memory":

            dataframe = self.dataset_repository.load_dataframe(
                dataset_id,
                target_version_id,
            )

            result = self.eda_service.analyze(
                dataframe=dataframe,
                dataset_profile=profile,
                version_id=target_version_id,
                method=method,
                bins=bins,
                distribution_columns=distribution_columns,
                relationship_pairs=relationship_pairs,
                max_relationship_pairs=max_relationship_pairs,
            )

        elif metadata.processing_mode == "chunked":

            chunk_size = metadata.ingestion_config.get(
                "chunk_size",
                100_000,
            )

            if type(chunk_size) is not int or chunk_size <= 0:
                raise ValueError("Invalid chunk_size in ingestion configuration.")

            def chunks_factory():
                return self.dataset_repository.load_chunks(
                    dataset_id,
                    target_version_id,
                    chunk_size,
                )

            result = self.eda_service.analyze_chunks(
                chunks_factory=chunks_factory,
                dataset_profile=profile,
                version_id=target_version_id,
                method=method,
                bins=bins,
                distribution_columns=distribution_columns,
                relationship_pairs=relationship_pairs,
                max_relationship_pairs=max_relationship_pairs,
            )

        else:
            raise ValueError(
                f"Unsupported processing mode: " f"{metadata.processing_mode}"
            )

        return result
