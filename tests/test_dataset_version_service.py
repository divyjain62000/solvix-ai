from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.application.dataset_version_service import DatasetVersionService
from backend.core.ingestion.models import PersistentDatasetMetadata
from backend.core.versioning.models import DatasetVersion


@pytest.fixture
def dependencies():
    version_repository = MagicMock()
    metadata_repository = MagicMock()
    dataset_repository = MagicMock()

    version_repository.get_history = AsyncMock()
    version_repository.get_by_id = AsyncMock()
    version_repository.get_latest = AsyncMock()

    metadata_repository.get_by_id = AsyncMock()
    metadata_repository.update_active_version = AsyncMock()

    dataset_repository.version_exists = MagicMock()

    service = DatasetVersionService(
        version_repository=version_repository,
        metadata_repository=metadata_repository,
        dataset_repository=dataset_repository,
    )

    return (
        service,
        version_repository,
        metadata_repository,
        dataset_repository,
    )


@pytest.fixture
def sample_version():
    return DatasetVersion(
        version_id="v1",
        dataset_id="dataset-123",
        version_number=1,
        parent_version_id=None,
        description="Initial dataset version",
    )


@pytest.fixture
def sample_metadata():
    return PersistentDatasetMetadata(
        dataset_id="dataset-123",
        filename="sample.csv",
        original_file_key="raw/dataset-123/original.csv",
        file_size_bytes=1024,
        processing_mode="in_memory",
        ingestion_config={},
        active_version_id="v1",
    )


# ---------------------------------------------------------
# Initialization
# ---------------------------------------------------------


def test_initialization_with_dependencies(dependencies):
    service, version_repo, metadata_repo, dataset_repo = dependencies

    assert service.version_repository is version_repo
    assert service.metadata_repository is metadata_repo
    assert service.dataset_repository is dataset_repo


# ---------------------------------------------------------
# Get version history
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_get_version_history(dependencies, sample_version):
    service, version_repo, _, _ = dependencies

    version_repo.get_history.return_value = [sample_version]

    result = await service.get_version_history("dataset-123")

    assert result == [sample_version]
    version_repo.get_history.assert_awaited_once_with("dataset-123")


@pytest.mark.asyncio
async def test_get_version_history_empty(dependencies):
    service, version_repo, _, _ = dependencies

    version_repo.get_history.return_value = []

    result = await service.get_version_history("dataset-123")

    assert result == []


@pytest.mark.asyncio
async def test_get_version_history_invalid_dataset_id(dependencies):
    service, version_repo, _, _ = dependencies

    with pytest.raises(ValueError, match="Dataset ID is required"):
        await service.get_version_history("")

    version_repo.get_history.assert_not_awaited()


# ---------------------------------------------------------
# Get specific version
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_get_version(dependencies, sample_version):
    service, version_repo, _, _ = dependencies

    version_repo.get_by_id.return_value = sample_version

    result = await service.get_version("dataset-123", "v1")

    assert result == sample_version

    version_repo.get_by_id.assert_awaited_once_with(
        "dataset-123",
        "v1",
    )


@pytest.mark.asyncio
async def test_get_version_not_found(dependencies):
    service, version_repo, _, _ = dependencies

    version_repo.get_by_id.return_value = None

    result = await service.get_version("dataset-123", "v99")

    assert result is None


@pytest.mark.asyncio
async def test_get_version_invalid_dataset_id(dependencies):
    service, version_repo, _, _ = dependencies

    with pytest.raises(ValueError, match="Dataset ID is required"):
        await service.get_version("", "v1")

    version_repo.get_by_id.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_version_invalid_version_id(dependencies):
    service, version_repo, _, _ = dependencies

    with pytest.raises(ValueError, match="Version ID is required"):
        await service.get_version("dataset-123", "")

    version_repo.get_by_id.assert_not_awaited()


# ---------------------------------------------------------
# Get latest version
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_get_latest_version(dependencies, sample_version):
    service, version_repo, _, _ = dependencies

    version_repo.get_latest.return_value = sample_version

    result = await service.get_latest_version("dataset-123")

    assert result == sample_version

    version_repo.get_latest.assert_awaited_once_with("dataset-123")


@pytest.mark.asyncio
async def test_get_latest_version_not_found(dependencies):
    service, version_repo, _, _ = dependencies

    version_repo.get_latest.return_value = None

    result = await service.get_latest_version("dataset-123")

    assert result is None


@pytest.mark.asyncio
async def test_get_latest_version_invalid_dataset_id(dependencies):
    service, version_repo, _, _ = dependencies

    with pytest.raises(ValueError, match="Dataset ID is required"):
        await service.get_latest_version("")

    version_repo.get_latest.assert_not_awaited()


# ---------------------------------------------------------
# Switch active version
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_switch_active_version(
    dependencies,
    sample_version,
    sample_metadata,
):
    service, version_repo, metadata_repo, dataset_repo = dependencies

    metadata_repo.get_by_id.return_value = sample_metadata
    version_repo.get_by_id.return_value = sample_version
    dataset_repo.version_exists.return_value = True
    metadata_repo.update_active_version.return_value = sample_metadata

    result = await service.switch_active_version(
        "dataset-123",
        "v1",
    )

    assert result == sample_version

    metadata_repo.get_by_id.assert_awaited_once_with("dataset-123")

    version_repo.get_by_id.assert_awaited_once_with(
        "dataset-123",
        "v1",
    )

    dataset_repo.version_exists.assert_called_once_with(
        "dataset-123",
        "v1",
    )

    metadata_repo.update_active_version.assert_awaited_once_with(
        "dataset-123",
        "v1",
    )


@pytest.mark.asyncio
async def test_switch_active_version_dataset_not_found(dependencies):
    service, version_repo, metadata_repo, dataset_repo = dependencies

    metadata_repo.get_by_id.return_value = None

    with pytest.raises(ValueError, match="was not found"):
        await service.switch_active_version("dataset-123", "v1")

    version_repo.get_by_id.assert_not_awaited()
    dataset_repo.version_exists.assert_not_called()


@pytest.mark.asyncio
async def test_switch_active_version_version_not_found(
    dependencies,
    sample_metadata,
):
    service, version_repo, metadata_repo, dataset_repo = dependencies

    metadata_repo.get_by_id.return_value = sample_metadata
    version_repo.get_by_id.return_value = None

    with pytest.raises(ValueError, match="Version.*was not found"):
        await service.switch_active_version("dataset-123", "v99")

    dataset_repo.version_exists.assert_not_called()
    metadata_repo.update_active_version.assert_not_awaited()


@pytest.mark.asyncio
async def test_switch_active_version_file_not_found(
    dependencies,
    sample_metadata,
    sample_version,
):
    service, version_repo, metadata_repo, dataset_repo = dependencies

    metadata_repo.get_by_id.return_value = sample_metadata
    version_repo.get_by_id.return_value = sample_version
    dataset_repo.version_exists.return_value = False

    with pytest.raises(FileNotFoundError, match="does not exist"):
        await service.switch_active_version("dataset-123", "v1")

    metadata_repo.update_active_version.assert_not_awaited()


@pytest.mark.asyncio
async def test_switch_active_version_update_fails(
    dependencies,
    sample_metadata,
    sample_version,
):
    service, version_repo, metadata_repo, dataset_repo = dependencies

    metadata_repo.get_by_id.return_value = sample_metadata
    version_repo.get_by_id.return_value = sample_version
    dataset_repo.version_exists.return_value = True
    metadata_repo.update_active_version.return_value = None

    with pytest.raises(RuntimeError, match="Failed to update"):
        await service.switch_active_version("dataset-123", "v1")


@pytest.mark.asyncio
async def test_switch_active_version_invalid_dataset_id(dependencies):
    service, version_repo, metadata_repo, dataset_repo = dependencies

    with pytest.raises(ValueError, match="Dataset ID is required"):
        await service.switch_active_version("", "v1")

    metadata_repo.get_by_id.assert_not_awaited()


@pytest.mark.asyncio
async def test_switch_active_version_invalid_version_id(dependencies):
    service, version_repo, metadata_repo, dataset_repo = dependencies

    with pytest.raises(ValueError, match="Version ID is required"):
        await service.switch_active_version("dataset-123", "")

    metadata_repo.get_by_id.assert_not_awaited()
