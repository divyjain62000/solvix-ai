
"""Tests for dataset persistence service."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from backend.application.dataset_persistence_service import (
    DatasetPersistenceService,
)
from backend.core.ingestion.models import (
    DatasetMetadata,
    IngestionConfig,
    IngestionResult,
    PersistentDatasetMetadata,
)
from backend.core.versioning.models import DatasetVersion


@pytest.fixture
def dataframe():
    """Provide a sample dataset."""

    return pd.DataFrame(
        {
            "name": ["Alice", "Bob", "Charlie"],
            "age": [20, 30, 40],
        }
    )


@pytest.fixture
def ingestion_result(tmp_path, dataframe):
    """Provide an in-memory ingestion result."""

    file_path = tmp_path / "sample.csv"
    dataframe.to_csv(file_path, index=False)

    metadata = DatasetMetadata(
        filename="sample.csv",
        file_size_bytes=file_path.stat().st_size,
        row_count=3,
        column_count=2,
        columns=["name", "age"],
        data_types={
            "name": "object",
            "age": "int64",
        },
        processing_mode="in_memory",
    )

    return IngestionResult(
        dataset_id="dataset-123",
        filename="sample.csv",
        file_path=file_path,
        metadata=metadata,
        dataframe=dataframe,
    )


@pytest.fixture
def config():
    """Provide ingestion configuration."""

    return IngestionConfig(
        mode="in_memory",
        storage_dir=Path("data/raw"),
    )


@pytest.fixture
def repositories():
    """Provide mocked persistence repositories."""

    dataset_repository = MagicMock()

    dataset_repository.save_original.return_value = (
        "raw/dataset-123/original.csv"
    )

    dataset_repository.save_version.return_value = (
        "processed/dataset-123/v1/data.parquet"
    )

    metadata_repository = MagicMock()

    metadata_repository.save = AsyncMock(
        return_value="dataset-123"
    )

    version_repository = MagicMock()

    version_repository.save = AsyncMock(
        return_value="dataset-123:v1"
    )

    version_repository.delete_by_id = AsyncMock(
        return_value=True
    )

    return (
        dataset_repository,
        metadata_repository,
        version_repository,
    )


@pytest.fixture
def persistence_service(repositories):
    """Provide a configured persistence service."""

    (
        dataset_repository,
        metadata_repository,
        version_repository,
    ) = repositories

    return DatasetPersistenceService(
        dataset_repository=dataset_repository,
        metadata_repository=metadata_repository,
        version_repository=version_repository,
    )


@pytest.mark.asyncio
async def test_persist_saves_original_version_and_metadata(
    ingestion_result,
    config,
    repositories,
    persistence_service,
):
    """Persist original file, initial version, and metadata."""

    (
        dataset_repository,
        metadata_repository,
        version_repository,
    ) = repositories

    result = await persistence_service.persist(
        ingestion_result,
        config,
    )

    # Original dataset.
    dataset_repository.save_original.assert_called_once_with(
        source_path=ingestion_result.file_path,
        dataset_id="dataset-123",
    )

    # Initial Parquet version.
    dataset_repository.save_version.assert_called_once_with(
        dataframe=ingestion_result.dataframe,
        dataset_id="dataset-123",
        version_id="v1",
    )

    # Initial version metadata.
    version_repository.save.assert_awaited_once()

    saved_version = version_repository.save.await_args.args[0]

    assert isinstance(saved_version, DatasetVersion)
    assert saved_version.dataset_id == "dataset-123"
    assert saved_version.version_id == "v1"
    assert saved_version.version_number == 1
    assert saved_version.parent_version_id is None
    assert saved_version.operation_id is None
    assert saved_version.checkpoint_reference is None
    assert saved_version.description == "Initial dataset version"

    # Dataset metadata.
    metadata_repository.save.assert_awaited_once()

    saved_metadata = metadata_repository.save.await_args.args[0]

    assert isinstance(saved_metadata, PersistentDatasetMetadata)
    assert saved_metadata.dataset_id == "dataset-123"
    assert saved_metadata.active_version_id == "v1"
    assert (
        saved_metadata.original_file_key
        == "raw/dataset-123/original.csv"
    )


@pytest.mark.asyncio
async def test_persist_saves_chunked_dataset(
    ingestion_result,
    config,
    repositories,
):
    """Persist a chunked dataset and register its initial version."""

    (
        dataset_repository,
        metadata_repository,
        version_repository,
    ) = repositories

    ingestion_result.dataframe = None
    ingestion_result.chunks = iter(
        [
            pd.DataFrame(
                {
                    "name": ["Alice", "Bob"],
                    "age": [20, 30],
                }
            ),
            pd.DataFrame(
                {
                    "name": ["Charlie"],
                    "age": [40],
                }
            ),
        ]
    )

    ingestion_result.metadata.processing_mode = "chunked"
    config.mode = "chunked"

    service = DatasetPersistenceService(
        dataset_repository=dataset_repository,
        metadata_repository=metadata_repository,
        version_repository=version_repository,
    )

    result = await service.persist(
        ingestion_result,
        config,
    )

    dataset_repository.save_version_from_chunks.assert_called_once()

    version_repository.save.assert_awaited_once()

    saved_version = version_repository.save.await_args.args[0]

    assert saved_version.dataset_id == "dataset-123"
    assert saved_version.version_id == "v1"
    assert saved_version.version_number == 1

    assert result.processing_mode == "chunked"
    assert result.active_version_id == "v1"

    metadata_repository.save.assert_awaited_once()


@pytest.mark.asyncio
async def test_persist_rolls_back_files_when_metadata_save_fails(
    ingestion_result,
    config,
    repositories,
):
    """Roll back persisted files and version metadata on failure."""

    (
        dataset_repository,
        metadata_repository,
        version_repository,
    ) = repositories

    metadata_repository.save.side_effect = RuntimeError(
        "MongoDB metadata insert failed"
    )

    service = DatasetPersistenceService(
        dataset_repository=dataset_repository,
        metadata_repository=metadata_repository,
        version_repository=version_repository,
    )

    with pytest.raises(
        RuntimeError,
        match="MongoDB metadata insert failed",
    ):
        await service.persist(
            ingestion_result,
            config,
        )

    # Version metadata was successfully saved, so remove it.
    version_repository.save.assert_awaited_once()

    version_repository.delete_by_id.assert_awaited_once_with(
        "dataset-123",
        "v1",
    )

    # Remove the Parquet version and original CSV.
    dataset_repository.delete_version.assert_called_once_with(
        "dataset-123",
        "v1",
    )

    dataset_repository.delete_original.assert_called_once_with(
        "dataset-123",
    )


@pytest.mark.asyncio
async def test_persist_rolls_back_original_when_version_save_fails(
    ingestion_result,
    config,
    repositories,
):
    """Roll back original file when Parquet version saving fails."""

    (
        dataset_repository,
        metadata_repository,
        version_repository,
    ) = repositories

    dataset_repository.save_version.side_effect = RuntimeError(
        "Parquet save failed"
    )

    service = DatasetPersistenceService(
        dataset_repository=dataset_repository,
        metadata_repository=metadata_repository,
        version_repository=version_repository,
    )

    with pytest.raises(
        RuntimeError,
        match="Parquet save failed",
    ):
        await service.persist(
            ingestion_result,
            config,
        )

    dataset_repository.delete_original.assert_called_once_with(
        "dataset-123",
    )

    dataset_repository.delete_version.assert_not_called()

    version_repository.save.assert_not_awaited()
    version_repository.delete_by_id.assert_not_awaited()

    metadata_repository.save.assert_not_awaited()


@pytest.mark.asyncio
async def test_persist_rolls_back_original_when_version_is_empty(
    ingestion_result,
    config,
    repositories,
):
    """Roll back original file when ingestion result has no data."""

    (
        dataset_repository,
        metadata_repository,
        version_repository,
    ) = repositories

    ingestion_result.dataframe = None
    ingestion_result.chunks = None

    service = DatasetPersistenceService(
        dataset_repository=dataset_repository,
        metadata_repository=metadata_repository,
        version_repository=version_repository,
    )

    with pytest.raises(
        ValueError,
        match="no dataset data",
    ):
        await service.persist(
            ingestion_result,
            config,
        )

    dataset_repository.delete_original.assert_called_once_with(
        "dataset-123",
    )

    dataset_repository.delete_version.assert_not_called()

    version_repository.save.assert_not_awaited()
    version_repository.delete_by_id.assert_not_awaited()

    metadata_repository.save.assert_not_awaited()


@pytest.mark.asyncio
async def test_persist_rolls_back_version_metadata_when_metadata_save_fails(
    ingestion_result,
    config,
    repositories,
):
    """Remove the initial version record if dataset metadata fails."""

    (
        dataset_repository,
        metadata_repository,
        version_repository,
    ) = repositories

    metadata_repository.save.side_effect = RuntimeError(
        "MongoDB metadata insert failed"
    )

    service = DatasetPersistenceService(
        dataset_repository=dataset_repository,
        metadata_repository=metadata_repository,
        version_repository=version_repository,
    )

    with pytest.raises(
        RuntimeError,
        match="MongoDB metadata insert failed",
    ):
        await service.persist(
            ingestion_result,
            config,
        )

    version_repository.save.assert_awaited_once()

    version_repository.delete_by_id.assert_awaited_once_with(
        "dataset-123",
        "v1",
    )

    dataset_repository.delete_version.assert_called_once_with(
        "dataset-123",
        "v1",
    )

    dataset_repository.delete_original.assert_called_once_with(
        "dataset-123",
    )


@pytest.mark.asyncio
async def test_persist_rolls_back_files_when_version_metadata_save_fails(
    ingestion_result,
    config,
    repositories,
):
    """Remove persisted files if initial version registration fails."""

    (
        dataset_repository,
        metadata_repository,
        version_repository,
    ) = repositories

    version_repository.save.side_effect = RuntimeError(
        "Version metadata insert failed"
    )

    service = DatasetPersistenceService(
        dataset_repository=dataset_repository,
        metadata_repository=metadata_repository,
        version_repository=version_repository,
    )

    with pytest.raises(
        RuntimeError,
        match="Version metadata insert failed",
    ):
        await service.persist(
            ingestion_result,
            config,
        )

    version_repository.save.assert_awaited_once()

    # Registration failed, so no version metadata was created
    # successfully by this service call.
    version_repository.delete_by_id.assert_not_awaited()

    dataset_repository.delete_version.assert_called_once_with(
        "dataset-123",
        "v1",
    )

    dataset_repository.delete_original.assert_called_once_with(
        "dataset-123",
    )

    metadata_repository.save.assert_not_awaited()
