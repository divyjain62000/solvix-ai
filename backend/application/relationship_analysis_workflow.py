"""Backend workflow for analyzing relationships between dataset columns."""

from backend.core.eda.analyzers.relationship_analyzer import RelationshipAnalyzer
from backend.core.eda.models import RelationshipResult

from backend.infrastructure.database.mongodb import mongodb
from backend.infrastructure.database.repositories.dataset_metadata_repository import (
    DatasetMetadataRepository,
)
from backend.infrastructure.database.repositories.profile_repository import (
    ProfileRepository,
)
from backend.infrastructure.storage.dataset_repository import (
    DatasetRepository,
)

DEFAULT_CHUNK_SIZE = 100_000


async def analyze_dataset_relationship(
    dataset_id: str,
    column1: str,
    column2: str,
    method: str = "pearson",
) -> RelationshipResult | None:
    """Analyze the relationship between two columns of a dataset.

    The processing strategy is determined by the dataset's persistent
    ingestion metadata.

    Returns None if the dataset metadata or profile cannot be found.
    """

    try:
        await mongodb.connect()

        # Retrieve persistent dataset metadata.
        metadata_repository = DatasetMetadataRepository()

        metadata = await metadata_repository.get_by_id(
            dataset_id=dataset_id,
        )

        if metadata is None:
            return None

        version_id = metadata.active_version_id

        # Retrieve the profile associated with the active version.
        profile_repository = ProfileRepository()

        dataset_profile = await profile_repository.get_by_version(
            dataset_id=dataset_id,
            version_id=version_id,
        )

        if dataset_profile is None:
            return None

        # Initialize the existing analysis components.
        dataset_repository = DatasetRepository()
        relationship_analyzer = RelationshipAnalyzer()

        # Select processing strategy using persistent ingestion metadata.
        if metadata.processing_mode == "in_memory":

            dataframe = dataset_repository.load_dataframe(
                dataset_id=dataset_id,
                version_id=version_id,
            )

            return relationship_analyzer.analyze(
                dataframe=dataframe,
                dataset_profile=dataset_profile,
                column1=column1,
                column2=column2,
                method=method,
            )

        if metadata.processing_mode == "chunked":

            chunk_size = int(
                metadata.ingestion_config.get(
                    "chunk_size",
                    DEFAULT_CHUNK_SIZE,
                )
            )

            if chunk_size <= 0:
                raise ValueError("Configured chunk_size must be greater than zero.")

            chunks = dataset_repository.load_chunks(
                dataset_id=dataset_id,
                version_id=version_id,
                chunk_size=chunk_size,
            )

            return relationship_analyzer.analyze_chunks(
                chunks=chunks,
                dataset_profile=dataset_profile,
                column1=column1,
                column2=column2,
                method=method,
            )

        raise ValueError(f"Unsupported processing mode: {metadata.processing_mode}")

    finally:
        await mongodb.disconnect()
