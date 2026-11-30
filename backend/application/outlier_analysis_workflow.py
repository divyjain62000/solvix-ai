"""Application workflow for dataset outlier analysis."""

from backend.core.cleaning.handlers.outlier_handler import OutlierHandler
from backend.core.cleaning.models import (
    CleaningConfig,
    OutlierAnalysisResult,
)
from backend.infrastructure.database.mongodb import mongodb
from backend.infrastructure.database.repositories.dataset_metadata_repository import (
    DatasetMetadataRepository,
)
from backend.infrastructure.database.repositories.profile_repository import (
    ProfileRepository,
)
from backend.infrastructure.storage.dataset_repository import DatasetRepository


async def analyze_dataset_outliers(
    dataset_id: str,
    version_id: str,
    method: str = "iqr",
    columns: list[str] | None = None,
) -> OutlierAnalysisResult:
    """Analyze outliers in a dataset version."""

    try:
        await mongodb.connect()

        metadata_repository = DatasetMetadataRepository()
        profile_repository = ProfileRepository()
        dataset_repository = DatasetRepository()

        metadata = await metadata_repository.get_by_id(dataset_id)

        if metadata is None:
            raise ValueError("Dataset metadata not found.")

        profile = await profile_repository.get_by_version(
            dataset_id=dataset_id,
            version_id=version_id,
        )

        if profile is None:
            raise ValueError("Dataset profile not found for this version.")

        config = CleaningConfig(
            handle_missing_values=False,
            remove_duplicates=False,
            handle_outliers=False,
            outlier_method=method,
            columns_to_clean=columns,
        )

        handler = OutlierHandler()

        if metadata.processing_mode == "in_memory":
            dataframe = dataset_repository.load_dataframe(
                dataset_id=dataset_id,
                version_id=version_id,
            )

            return handler.analyze(
                dataframe=dataframe,
                profile=profile,
                config=config,
            )

        chunk_size = metadata.ingestion_config.get(
            "chunk_size",
            100_000,
        )

        chunks = dataset_repository.load_chunks(
            dataset_id=dataset_id,
            version_id=version_id,
            chunk_size=chunk_size,
        )

        return handler.analyze_chunks(
            chunks=chunks,
            profile=profile,
            config=config,
        )

    finally:
        await mongodb.disconnect()
