"""Application workflow for persisting cleaned dataset versions."""

from pathlib import Path

from backend.core.cleaning.models import CleaningResult
from backend.core.ingestion.models import (
    DatasetMetadata as IngestionDatasetMetadata,
    IngestionResult,
)
from backend.core.profiling.service import ProfilingService
from backend.core.versioning.models import DatasetVersion
from backend.infrastructure.database.mongodb import mongodb
from backend.infrastructure.database.repositories.dataset_metadata_repository import (
    DatasetMetadataRepository,
)
from backend.infrastructure.database.repositories.profile_repository import (
    ProfileRepository,
)
from backend.infrastructure.database.repositories.version_repository import (
    VersionRepository,
)
from backend.infrastructure.storage.dataset_repository import DatasetRepository


async def persist_cleaning_result(
    cleaning_result: CleaningResult,
    parent_version_id: str,
    description: str = "Dataset cleaning",
) -> CleaningResult:
    """Persist a cleaning result as a new profiled dataset version."""

    if not isinstance(cleaning_result, CleaningResult):
        raise TypeError("cleaning_result must be a CleaningResult")

    if not parent_version_id or not parent_version_id.strip():
        raise ValueError("parent_version_id cannot be empty")

    dataset_id = cleaning_result.dataset_id

    if not dataset_id or not dataset_id.strip():
        raise ValueError("Dataset ID cannot be empty")

    await mongodb.connect()

    dataset_repository = DatasetRepository()
    metadata_repository = DatasetMetadataRepository()
    version_repository = VersionRepository()
    profile_repository = ProfileRepository()

    new_version_id: str | None = None
    saved_file = False
    saved_version_metadata = False
    saved_profile = False

    try:
        # 1. Retrieve and validate dataset metadata.
        metadata = await metadata_repository.get_by_id(dataset_id)

        if metadata is None:
            raise ValueError("Dataset metadata not found.")

        if metadata.active_version_id != parent_version_id:
            raise ValueError(
                "The requested parent version is not active. "
                "Refresh the dataset before applying changes."
            )

        # 2. Validate parent version.
        parent_version = await version_repository.get_by_id(
            dataset_id=dataset_id,
            version_id=parent_version_id,
        )

        if parent_version is None:
            raise ValueError("Parent dataset version not found.")

        latest_version = await version_repository.get_latest(dataset_id)

        if latest_version is None:
            raise ValueError("No existing dataset versions found.")

        # Retrieve parent profile for column metadata.
        parent_profile = await profile_repository.get_by_version(
            dataset_id=dataset_id,
            version_id=parent_version_id,
        )

        if parent_profile is None:
            raise ValueError("Parent dataset profile not found.")

        # 3. Determine the next version.
        next_version_number = latest_version.version_number + 1
        new_version_id = f"v{next_version_number}"

        if dataset_repository.version_exists(dataset_id, new_version_id):
            raise ValueError(f"Dataset version already exists: {new_version_id}")

        # 4. Save cleaned dataset.
        if cleaning_result.dataframe is not None:
            storage_key = dataset_repository.save_version(
                dataframe=cleaning_result.dataframe,
                dataset_id=dataset_id,
                version_id=new_version_id,
            )

        elif cleaning_result.chunks is not None:
            storage_key = dataset_repository.save_version_from_chunks(
                chunks=cleaning_result.chunks,
                dataset_id=dataset_id,
                version_id=new_version_id,
            )

        else:
            raise ValueError("Cleaning result contains no dataset data.")

        saved_file = True

        # 5. Save version metadata.
        operation_id = None

        if cleaning_result.summary.operation_results:
            operation_id = cleaning_result.summary.operation_results[0].operation_id

        version = DatasetVersion(
            version_id=new_version_id,
            dataset_id=dataset_id,
            version_number=next_version_number,
            parent_version_id=parent_version_id,
            operation_id=operation_id,
            checkpoint_reference=storage_key,
            description=description,
        )

        await version_repository.save(version)
        saved_version_metadata = True

        # 6. Reconstruct ingestion metadata.
        ingestion_metadata = IngestionDatasetMetadata(
            filename=metadata.filename,
            file_size_bytes=metadata.file_size_bytes,
            column_count=parent_profile.total_columns,
            columns=[column.name for column in parent_profile.columns],
            processing_mode=metadata.processing_mode,
        )

        common_ingestion_args = {
            "dataset_id": dataset_id,
            "filename": metadata.filename,
            "file_path": Path(metadata.filename),
            "metadata": ingestion_metadata,
        }

        # 7. Load the newly saved version for profiling.
        if metadata.processing_mode == "in_memory":

            dataframe = dataset_repository.load_dataframe(
                dataset_id=dataset_id,
                version_id=new_version_id,
            )

            ingestion_result = IngestionResult(
                **common_ingestion_args,
                dataframe=dataframe,
            )

        elif metadata.processing_mode == "chunked":

            chunk_size = (metadata.ingestion_config or {}).get(
                "chunk_size",
                100_000,
            )

            if type(chunk_size) is not int or chunk_size <= 0:
                raise ValueError("Invalid chunk_size in ingestion configuration.")

            chunks = dataset_repository.load_chunks(
                dataset_id=dataset_id,
                version_id=new_version_id,
                chunk_size=chunk_size,
            )

            ingestion_result = IngestionResult(
                **common_ingestion_args,
                chunks=chunks,
            )

        else:
            raise ValueError(f"Unsupported processing mode: {metadata.processing_mode}")

        # 8. Generate the new version's profile.
        profiling_service = ProfilingService()

        new_profile = profiling_service.profile(
            ingestion_result=ingestion_result,
        )

        # 9. Persist the generated profile.
        await profile_repository.save(
            profile=new_profile,
            version_id=new_version_id,
        )

        saved_profile = True

        # 10. Activate the new version only after profiling succeeds.
        updated_metadata = await metadata_repository.update_active_version(
            dataset_id=dataset_id,
            version_id=new_version_id,
        )

        if updated_metadata is None:
            raise RuntimeError("Failed to update the active dataset version.")

        cleaning_result.version_id = new_version_id

        return cleaning_result

    except Exception:

        # Roll back resources created by this operation.
        if new_version_id is not None:

            if saved_profile:
                try:
                    await profile_repository.delete_by_version(
                        dataset_id=dataset_id,
                        version_id=new_version_id,
                    )
                except Exception:
                    pass

            if saved_version_metadata:
                try:
                    await version_repository.delete_by_id(
                        dataset_id=dataset_id,
                        version_id=new_version_id,
                    )
                except Exception:
                    pass

            if saved_file:
                try:
                    dataset_repository.delete_version(
                        dataset_id=dataset_id,
                        version_id=new_version_id,
                    )
                except Exception:
                    pass

        raise

    finally:
        await mongodb.disconnect()
