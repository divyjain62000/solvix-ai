
"""Application workflow for dataset cleaning and preview."""

from pathlib import Path

import pandas as pd

from backend.core.cleaning.models import (
    CleaningConfig,
    CleaningResult,
)
from backend.core.cleaning.service import CleaningService
from backend.core.ingestion.models import (
    DatasetMetadata as IngestionDatasetMetadata,
    IngestionResult,
)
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


async def get_dataset_cleaning_preview(
    dataset_id: str,
    version_id: str,
    limit: int = 10,
) -> pd.DataFrame:
    """Retrieve a limited sample of the original dataset."""

    if not dataset_id or not dataset_id.strip():
        raise ValueError("Dataset ID cannot be empty.")

    if not version_id or not version_id.strip():
        raise ValueError("Version ID cannot be empty.")

    if type(limit) is not int or limit <= 0:
        raise ValueError("Preview limit must be a positive integer.")

    try:
        await mongodb.connect()

        metadata_repository = DatasetMetadataRepository()
        dataset_repository = DatasetRepository()

        metadata = await metadata_repository.get_by_id(dataset_id)

        if metadata is None:
            raise ValueError("Dataset metadata not found.")

        if metadata.active_version_id != version_id:
            raise ValueError(
                "The requested version is not active. "
                "Refresh the dataset before previewing."
            )

        if metadata.processing_mode == "in_memory":
            dataframe = dataset_repository.load_dataframe(
                dataset_id=dataset_id,
                version_id=version_id,
            )

            return dataframe.head(limit).copy()

        if metadata.processing_mode == "chunked":
            chunk_size = (metadata.ingestion_config or {}).get(
                "chunk_size",
                100_000,
            )

            if type(chunk_size) is not int or chunk_size <= 0:
                raise ValueError("Invalid chunk_size in ingestion configuration.")

            chunks = dataset_repository.load_chunks(
                dataset_id=dataset_id,
                version_id=version_id,
                chunk_size=chunk_size,
            )

            preview_chunks: list[pd.DataFrame] = []
            collected_rows = 0

            try:
                for chunk in chunks:
                    if not isinstance(chunk, pd.DataFrame):
                        raise TypeError(
                            "Every dataset chunk must be a pandas DataFrame."
                        )

                    remaining_rows = limit - collected_rows

                    if remaining_rows <= 0:
                        break

                    sample = chunk.head(remaining_rows)

                    if not sample.empty:
                        preview_chunks.append(sample.copy())
                        collected_rows += len(sample)

                    if collected_rows >= limit:
                        break

            finally:
                close_chunks = getattr(chunks, "close", None)

                if callable(close_chunks):
                    close_chunks()

            if not preview_chunks:
                return pd.DataFrame()

            return pd.concat(preview_chunks, axis=0)

        raise ValueError(
            f"Unsupported processing mode: {metadata.processing_mode}"
        )

    finally:
        await mongodb.disconnect()


async def prepare_dataset_cleaning(
    dataset_id: str,
    version_id: str,
    *,
    handle_missing_values: bool = False,
    missing_value_strategy: str = "median",
    missing_value_constant: object = None,
    remove_duplicates: bool = False,
    duplicate_keep: str | None = "first",
    handle_outliers: bool = False,
    outlier_method: str = "iqr",
    outlier_action: str = "cap",
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
    columns_to_clean: list[str] | None = None,
) -> CleaningResult:
    """Prepare a cleaning result without saving a new dataset version."""

    if not dataset_id or not dataset_id.strip():
        raise ValueError("Dataset ID cannot be empty.")

    if not version_id or not version_id.strip():
        raise ValueError("Version ID cannot be empty.")

    if not any(
        [
            handle_missing_values,
            remove_duplicates,
            handle_outliers,
        ]
    ):
        raise ValueError("At least one cleaning operation must be enabled.")

    try:
        await mongodb.connect()

        metadata_repository = DatasetMetadataRepository()
        profile_repository = ProfileRepository()
        dataset_repository = DatasetRepository()

        persistent_metadata = await metadata_repository.get_by_id(dataset_id)

        if persistent_metadata is None:
            raise ValueError("Dataset metadata not found.")

        if persistent_metadata.active_version_id != version_id:
            raise ValueError(
                "The requested version is not active. "
                "Refresh the dataset before cleaning."
            )

        profile = await profile_repository.get_by_version(
            dataset_id=dataset_id,
            version_id=version_id,
        )

        if profile is None:
            raise ValueError("Dataset profile not found for the requested version.")

        cleaning_config = CleaningConfig(
            handle_missing_values=handle_missing_values,
            missing_value_strategy=missing_value_strategy,
            missing_value_constant=missing_value_constant,
            remove_duplicates=remove_duplicates,
            duplicate_keep=duplicate_keep,
            handle_outliers=handle_outliers,
            outlier_method=outlier_method,
            outlier_action=outlier_action,
            iqr_multiplier=iqr_multiplier,
            zscore_threshold=zscore_threshold,
            columns_to_clean=columns_to_clean,
        )

        ingestion_metadata = IngestionDatasetMetadata(
            filename=persistent_metadata.filename,
            file_size_bytes=persistent_metadata.file_size_bytes,
            column_count=profile.total_columns,
            columns=[column.name for column in profile.columns],
            processing_mode=persistent_metadata.processing_mode,
        )

        common_ingestion_args = {
            "dataset_id": dataset_id,
            "filename": persistent_metadata.filename,
            "file_path": Path(persistent_metadata.filename),
            "metadata": ingestion_metadata,
        }

        if persistent_metadata.processing_mode == "in_memory":
            dataframe = dataset_repository.load_dataframe(
                dataset_id=dataset_id,
                version_id=version_id,
            )

            ingestion_result = IngestionResult(
                **common_ingestion_args,
                dataframe=dataframe,
            )

        elif persistent_metadata.processing_mode == "chunked":
            chunk_size = (persistent_metadata.ingestion_config or {}).get(
                "chunk_size",
                100_000,
            )

            if type(chunk_size) is not int or chunk_size <= 0:
                raise ValueError("Invalid chunk_size in ingestion configuration.")

            chunks = dataset_repository.load_chunks(
                dataset_id=dataset_id,
                version_id=version_id,
                chunk_size=chunk_size,
            )

            ingestion_result = IngestionResult(
                **common_ingestion_args,
                chunks=chunks,
            )

        else:
            raise ValueError(
                "Unsupported processing mode: "
                f"{persistent_metadata.processing_mode}"
            )

        cleaning_service = CleaningService()

        return cleaning_service.clean(
            ingestion_result=ingestion_result,
            dataset_profile=profile,
            cleaning_config=cleaning_config,
        )

    finally:
        await mongodb.disconnect()
