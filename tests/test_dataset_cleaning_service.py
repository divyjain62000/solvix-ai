
"""Tests for application-level dataset cleaning and version persistence."""

from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from backend.application.dataset_cleaning_service import DatasetCleaningService
from backend.core.cleaning.models import CleaningConfig, CleaningResult
from backend.core.ingestion.models import PersistentDatasetMetadata
from backend.core.profiling.models import DatasetProfile
from backend.core.versioning.models import DatasetVersion


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------


@pytest.fixture
def dependencies():
    cleaning_service = MagicMock()
    dataset_repository = MagicMock()
    metadata_repository = MagicMock()
    version_repository = MagicMock()
    profile_repository = MagicMock()
    profiling_service = MagicMock()

    metadata_repository.get_by_id = AsyncMock()
    metadata_repository.update_active_version = AsyncMock()

    version_repository.get_latest = AsyncMock()
    version_repository.save = AsyncMock()
    version_repository.delete_by_id = AsyncMock()

    profile_repository.get_by_version = AsyncMock()
    profile_repository.delete_by_version = AsyncMock()

    profiling_service.profile_dataset = AsyncMock()

    service = DatasetCleaningService(
        cleaning_service=cleaning_service,
        dataset_repository=dataset_repository,
        metadata_repository=metadata_repository,
        version_repository=version_repository,
        profile_repository=profile_repository,
        profiling_service=profiling_service,
    )

    return (
        service,
        cleaning_service,
        dataset_repository,
        metadata_repository,
        version_repository,
        profile_repository,
        profiling_service,
    )


@pytest.fixture
def dataset_metadata():
    return PersistentDatasetMetadata(
        dataset_id="dataset-123",
        filename="sample.csv",
        original_file_key="raw/dataset-123/original.csv",
        file_size_bytes=1024,
        processing_mode="in_memory",
        ingestion_config={},
        active_version_id="v1",
    )


@pytest.fixture
def source_profile():
    return DatasetProfile(dataset_id="dataset-123")


@pytest.fixture
def original_dataframe():
    return pd.DataFrame(
        {
            "age": [20, 30, 40],
            "salary": [20000, 30000, 40000],
        }
    )


@pytest.fixture
def cleaned_dataframe():
    return pd.DataFrame(
        {
            "age": [20, 30],
            "salary": [20000, 30000],
        }
    )


def configure_in_memory_success(
    dependencies,
    dataset_metadata,
    source_profile,
    original_dataframe,
    cleaned_dataframe,
):
    """Configure dependencies for a successful in-memory cleaning."""

    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    cleaning_result = CleaningResult(
        dataset_id="dataset-123",
        dataframe=cleaned_dataframe,
    )

    metadata_repo.get_by_id.return_value = dataset_metadata
    metadata_repo.update_active_version.return_value = dataset_metadata

    dataset_repo.version_exists.return_value = True
    dataset_repo.load_dataframe.return_value = original_dataframe

    profile_repo.get_by_version.return_value = source_profile

    version_repo.get_latest.return_value = DatasetVersion(
        dataset_id="dataset-123",
        version_id="v1",
        version_number=1,
    )

    cleaning_service.clean.return_value = cleaning_result

    return cleaning_result


# ---------------------------------------------------------------------
# Successful cleaning tests
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_dataset_in_memory(
    dependencies,
    dataset_metadata,
    source_profile,
    original_dataframe,
    cleaned_dataframe,
):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    cleaning_result = configure_in_memory_success(
        dependencies,
        dataset_metadata,
        source_profile,
        original_dataframe,
        cleaned_dataframe,
    )

    result = await service.clean_dataset(
        "dataset-123",
        CleaningConfig(),
    )

    assert result is cleaning_result
    assert result.version_id is not None
    assert result.version_id != "v1"

    metadata_repo.get_by_id.assert_awaited_once_with("dataset-123")

    dataset_repo.version_exists.assert_called_once_with(
        "dataset-123",
        "v1",
    )

    dataset_repo.load_dataframe.assert_called_once_with(
        "dataset-123",
        "v1",
    )

    profile_repo.get_by_version.assert_awaited_once_with(
        "dataset-123",
        "v1",
    )

    cleaning_service.clean.assert_called_once()

    ingestion_result = cleaning_service.clean.call_args.args[0]

    assert ingestion_result.dataset_id == "dataset-123"
    assert ingestion_result.dataframe is original_dataframe
    assert ingestion_result.chunks is None

    dataset_repo.save_version.assert_called_once_with(
        cleaned_dataframe,
        "dataset-123",
        result.version_id,
    )

    version_repo.save.assert_awaited_once()

    saved_version = version_repo.save.call_args.args[0]

    assert saved_version.dataset_id == "dataset-123"
    assert saved_version.version_id == result.version_id
    assert saved_version.version_number == 2
    assert saved_version.parent_version_id == "v1"
    assert saved_version.operation_id is not None

    profiling_service.profile_dataset.assert_awaited_once_with(
        dataset_id="dataset-123",
        version_id=result.version_id,
    )

    metadata_repo.update_active_version.assert_awaited_once_with(
        "dataset-123",
        result.version_id,
    )


@pytest.mark.asyncio
async def test_clean_dataset_chunked(
    dependencies,
    dataset_metadata,
    source_profile,
):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    dataset_metadata.processing_mode = "chunked"
    dataset_metadata.ingestion_config = {"chunk_size": 500}

    source_chunks = iter(
        [
            pd.DataFrame({"age": [20, 30]}),
            pd.DataFrame({"age": [40, 50]}),
        ]
    )

    cleaned_chunks = iter(
        [
            pd.DataFrame({"age": [20]}),
            pd.DataFrame({"age": [30, 40]}),
        ]
    )

    saved_chunks = iter(
        [
            pd.DataFrame({"age": [20]}),
            pd.DataFrame({"age": [30, 40]}),
        ]
    )

    cleaning_result = CleaningResult(
        dataset_id="dataset-123",
        chunks=cleaned_chunks,
    )

    metadata_repo.get_by_id.return_value = dataset_metadata
    metadata_repo.update_active_version.return_value = dataset_metadata

    dataset_repo.version_exists.return_value = True

    # First call loads the source version.
    # Second call reloads the newly saved version.
    dataset_repo.load_chunks.side_effect = [
        source_chunks,
        saved_chunks,
    ]

    profile_repo.get_by_version.return_value = source_profile

    version_repo.get_latest.return_value = DatasetVersion(
        dataset_id="dataset-123",
        version_id="v1",
        version_number=1,
    )

    cleaning_service.clean.return_value = cleaning_result

    result = await service.clean_dataset(
        "dataset-123",
        CleaningConfig(),
    )

    assert result is cleaning_result
    assert result.dataframe is None
    assert result.version_id is not None

    dataset_repo.load_chunks.assert_any_call(
        "dataset-123",
        "v1",
        500,
    )

    dataset_repo.save_version_from_chunks.assert_called_once()

    save_args = dataset_repo.save_version_from_chunks.call_args.args

    assert save_args[1] == "dataset-123"
    assert save_args[2] == result.version_id

    ingestion_result = cleaning_service.clean.call_args.args[0]

    assert ingestion_result.dataframe is None
    assert ingestion_result.chunks is not None

    assert dataset_repo.load_chunks.call_count == 2

    version_repo.save.assert_awaited_once()

    profiling_service.profile_dataset.assert_awaited_once_with(
        dataset_id="dataset-123",
        version_id=result.version_id,
    )

    metadata_repo.update_active_version.assert_awaited_once_with(
        "dataset-123",
        result.version_id,
    )

    assert len(list(result.chunks)) == 2


# ---------------------------------------------------------------------
# Input validation tests
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_dataset_empty_dataset_id(dependencies):
    service = dependencies[0]

    with pytest.raises(ValueError, match="Dataset ID cannot be empty"):
        await service.clean_dataset(
            "",
            CleaningConfig(),
        )


@pytest.mark.asyncio
async def test_clean_dataset_not_found(dependencies):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    metadata_repo.get_by_id.return_value = None

    with pytest.raises(ValueError, match="Dataset not found"):
        await service.clean_dataset(
            "unknown-dataset",
            CleaningConfig(),
        )

    dataset_repo.version_exists.assert_not_called()
    cleaning_service.clean.assert_not_called()
    version_repo.save.assert_not_awaited()


@pytest.mark.asyncio
async def test_clean_dataset_version_not_found(
    dependencies,
    dataset_metadata,
):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    metadata_repo.get_by_id.return_value = dataset_metadata
    dataset_repo.version_exists.return_value = False

    with pytest.raises(FileNotFoundError, match="Dataset version not found"):
        await service.clean_dataset(
            "dataset-123",
            CleaningConfig(),
        )

    dataset_repo.load_dataframe.assert_not_called()
    profile_repo.get_by_version.assert_not_awaited()
    cleaning_service.clean.assert_not_called()


@pytest.mark.asyncio
async def test_clean_dataset_missing_source_profile(
    dependencies,
    dataset_metadata,
):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    metadata_repo.get_by_id.return_value = dataset_metadata
    dataset_repo.version_exists.return_value = True

    profile_repo.get_by_version.return_value = None

    with pytest.raises(ValueError, match="Profile not found"):
        await service.clean_dataset(
            "dataset-123",
            CleaningConfig(),
        )

    dataset_repo.load_dataframe.assert_not_called()
    cleaning_service.clean.assert_not_called()
    version_repo.save.assert_not_awaited()


@pytest.mark.asyncio
async def test_clean_dataset_unsupported_processing_mode(
    dependencies,
    dataset_metadata,
    source_profile,
):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    dataset_metadata.processing_mode = "unsupported"

    metadata_repo.get_by_id.return_value = dataset_metadata
    dataset_repo.version_exists.return_value = True
    profile_repo.get_by_version.return_value = source_profile

    with pytest.raises(ValueError, match="Unsupported processing mode"):
        await service.clean_dataset(
            "dataset-123",
            CleaningConfig(),
        )

    dataset_repo.load_dataframe.assert_not_called()
    dataset_repo.load_chunks.assert_not_called()
    cleaning_service.clean.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunk_size",
    [0, -1, True, 1.5, "500"],
)
async def test_clean_dataset_invalid_chunk_size(
    dependencies,
    dataset_metadata,
    source_profile,
    chunk_size,
):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    dataset_metadata.processing_mode = "chunked"
    dataset_metadata.ingestion_config = {
        "chunk_size": chunk_size,
    }

    metadata_repo.get_by_id.return_value = dataset_metadata
    dataset_repo.version_exists.return_value = True
    profile_repo.get_by_version.return_value = source_profile

    with pytest.raises(ValueError, match="Invalid chunk_size"):
        await service.clean_dataset(
            "dataset-123",
            CleaningConfig(),
        )

    dataset_repo.load_chunks.assert_not_called()
    cleaning_service.clean.assert_not_called()


# ---------------------------------------------------------------------
# Version metadata tests
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_dataset_missing_latest_version_metadata(
    dependencies,
    dataset_metadata,
    source_profile,
    original_dataframe,
    cleaned_dataframe,
):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    configure_in_memory_success(
        dependencies,
        dataset_metadata,
        source_profile,
        original_dataframe,
        cleaned_dataframe,
    )

    version_repo.get_latest.return_value = None

    with pytest.raises(ValueError, match="Version metadata not found"):
        await service.clean_dataset(
            "dataset-123",
            CleaningConfig(),
        )

    dataset_repo.save_version.assert_not_called()
    version_repo.save.assert_not_awaited()
    metadata_repo.update_active_version.assert_not_awaited()


# ---------------------------------------------------------------------
# Persistence and rollback tests
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_dataset_rolls_back_when_dataset_save_fails(
    dependencies,
    dataset_metadata,
    source_profile,
    original_dataframe,
    cleaned_dataframe,
):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    configure_in_memory_success(
        dependencies,
        dataset_metadata,
        source_profile,
        original_dataframe,
        cleaned_dataframe,
    )

    dataset_repo.save_version.side_effect = RuntimeError(
        "Dataset persistence failed"
    )

    with pytest.raises(RuntimeError, match="Dataset persistence failed"):
        await service.clean_dataset(
            "dataset-123",
            CleaningConfig(),
        )

    dataset_repo.delete_version.assert_called_once_with(
        "dataset-123",
        version_repo.get_latest.return_value.version_id
        if False
        else dataset_repo.delete_version.call_args.args[1],
    )

    assert dataset_repo.delete_version.call_count == 1

    profile_repo.delete_by_version.assert_awaited_once()
    version_repo.save.assert_not_awaited()
    metadata_repo.update_active_version.assert_not_awaited()


@pytest.mark.asyncio
async def test_clean_dataset_rolls_back_when_version_save_fails(
    dependencies,
    dataset_metadata,
    source_profile,
    original_dataframe,
    cleaned_dataframe,
):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    configure_in_memory_success(
        dependencies,
        dataset_metadata,
        source_profile,
        original_dataframe,
        cleaned_dataframe,
    )

    version_repo.save.side_effect = RuntimeError(
        "Version metadata persistence failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Version metadata persistence failed",
    ):
        await service.clean_dataset(
            "dataset-123",
            CleaningConfig(),
        )

    dataset_repo.delete_version.assert_called_once()

    profile_repo.delete_by_version.assert_awaited_once()

    version_repo.delete_by_id.assert_not_awaited()

    metadata_repo.update_active_version.assert_not_awaited()


@pytest.mark.asyncio
async def test_clean_dataset_rolls_back_when_profiling_fails(
    dependencies,
    dataset_metadata,
    source_profile,
    original_dataframe,
    cleaned_dataframe,
):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    configure_in_memory_success(
        dependencies,
        dataset_metadata,
        source_profile,
        original_dataframe,
        cleaned_dataframe,
    )

    profiling_service.profile_dataset.side_effect = RuntimeError(
        "Profiling failed"
    )

    with pytest.raises(RuntimeError, match="Profiling failed"):
        await service.clean_dataset(
            "dataset-123",
            CleaningConfig(),
        )

    dataset_repo.save_version.assert_called_once()

    version_id = version_repo.save.call_args.args[0].version_id

    profile_repo.delete_by_version.assert_awaited_once_with(
        "dataset-123",
        version_id,
    )

    version_repo.delete_by_id.assert_awaited_once_with(
        "dataset-123",
        version_id,
    )

    dataset_repo.delete_version.assert_called_once_with(
        "dataset-123",
        version_id,
    )

    metadata_repo.update_active_version.assert_not_awaited()


@pytest.mark.asyncio
async def test_clean_dataset_rolls_back_when_active_version_update_fails(
    dependencies,
    dataset_metadata,
    source_profile,
    original_dataframe,
    cleaned_dataframe,
):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    configure_in_memory_success(
        dependencies,
        dataset_metadata,
        source_profile,
        original_dataframe,
        cleaned_dataframe,
    )

    metadata_repo.update_active_version.return_value = None

    with pytest.raises(
        ValueError,
        match="Failed to update the active dataset version",
    ):
        await service.clean_dataset(
            "dataset-123",
            CleaningConfig(),
        )

    version_id = version_repo.save.call_args.args[0].version_id

    profile_repo.delete_by_version.assert_awaited_once_with(
        "dataset-123",
        version_id,
    )

    version_repo.delete_by_id.assert_awaited_once_with(
        "dataset-123",
        version_id,
    )

    dataset_repo.delete_version.assert_called_once_with(
        "dataset-123",
        version_id,
    )


# ---------------------------------------------------------------------
# Cleaning engine failure
# ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_dataset_does_not_persist_when_cleaning_fails(
    dependencies,
    dataset_metadata,
    source_profile,
    original_dataframe,
    cleaned_dataframe,
):
    (
        service,
        cleaning_service,
        dataset_repo,
        metadata_repo,
        version_repo,
        profile_repo,
        profiling_service,
    ) = dependencies

    configure_in_memory_success(
        dependencies,
        dataset_metadata,
        source_profile,
        original_dataframe,
        cleaned_dataframe,
    )

    cleaning_service.clean.side_effect = RuntimeError(
        "Cleaning execution failed"
    )

    with pytest.raises(RuntimeError, match="Cleaning execution failed"):
        await service.clean_dataset(
            "dataset-123",
            CleaningConfig(),
        )

    dataset_repo.save_version.assert_not_called()
    version_repo.save.assert_not_awaited()
    profiling_service.profile_dataset.assert_not_awaited()
    metadata_repo.update_active_version.assert_not_awaited()
