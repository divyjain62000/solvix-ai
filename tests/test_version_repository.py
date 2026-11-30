
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.core.versioning.models import DatasetVersion
from backend.infrastructure.database.base_repository import BaseRepository
from backend.infrastructure.database.repositories.version_repository import (
    VersionRepository,
)


@pytest.fixture
def version():
    return DatasetVersion(
        version_id="v1",
        dataset_id="dataset-123",
        version_number=1,
        parent_version_id=None,
        operation_id=None,
        checkpoint_reference="checkpoint-v1",
        created_at=datetime(2026, 11, 23, 10, 0, 0),
        description="Initial dataset version",
    )


@pytest.fixture
def repository():
    collection = MagicMock()
    collection.insert_one = AsyncMock()
    collection.find_one = AsyncMock()
    collection.delete_one = AsyncMock()

    cursor = MagicMock()
    cursor.sort.return_value = cursor
    cursor.to_list = AsyncMock(return_value=[])

    collection.find.return_value = cursor

    repo = object.__new__(VersionRepository)
    BaseRepository.__init__(repo, collection)

    return repo, collection, cursor


def test_to_document(version):
    document = VersionRepository._to_document(version)

    assert document["_id"] == "dataset-123:v1"
    assert document["dataset_id"] == "dataset-123"
    assert document["version_id"] == "v1"
    assert document["version_number"] == 1
    assert document["checkpoint_reference"] == "checkpoint-v1"


def test_from_document(version):
    document = VersionRepository._to_document(version)

    result = VersionRepository._from_document(document)

    assert isinstance(result, DatasetVersion)
    assert result.dataset_id == version.dataset_id
    assert result.version_id == version.version_id
    assert result.version_number == version.version_number
    assert result.created_at == version.created_at
    assert result.description == version.description


@pytest.mark.asyncio
async def test_save(version, repository):
    repo, collection, _ = repository

    collection.insert_one.return_value = MagicMock(
        inserted_id="dataset-123:v1"
    )

    result = await repo.save(version)

    assert result == "dataset-123:v1"
    collection.insert_one.assert_awaited_once()

    document = collection.insert_one.call_args.args[0]

    assert document["_id"] == "dataset-123:v1"
    assert document["dataset_id"] == "dataset-123"
    assert document["version_id"] == "v1"


@pytest.mark.asyncio
async def test_get_by_id_returns_version(version, repository):
    repo, collection, _ = repository

    document = VersionRepository._to_document(version)
    collection.find_one.return_value = document

    result = await repo.get_by_id("dataset-123", "v1")

    collection.find_one.assert_awaited_once_with(
        {"_id": "dataset-123:v1"}
    )

    assert isinstance(result, DatasetVersion)
    assert result.version_id == "v1"


@pytest.mark.asyncio
async def test_get_by_id_returns_none_when_missing(repository):
    repo, collection, _ = repository
    collection.find_one.return_value = None

    result = await repo.get_by_id("dataset-123", "v1")

    assert result is None


@pytest.mark.asyncio
async def test_get_latest_returns_version(version, repository):
    repo, collection, _ = repository

    document = VersionRepository._to_document(version)
    collection.find_one.return_value = document

    result = await repo.get_latest("dataset-123")

    collection.find_one.assert_awaited_once_with(
        {"dataset_id": "dataset-123"},
        sort=[("version_number", -1)],
    )

    assert isinstance(result, DatasetVersion)
    assert result.version_number == 1


@pytest.mark.asyncio
async def test_get_latest_returns_none_when_missing(repository):
    repo, collection, _ = repository
    collection.find_one.return_value = None

    result = await repo.get_latest("dataset-123")

    assert result is None


@pytest.mark.asyncio
async def test_get_history(version, repository):
    repo, collection, cursor = repository

    document = VersionRepository._to_document(version)
    cursor.to_list.return_value = [document]

    result = await repo.get_history("dataset-123")

    collection.find.assert_called_once_with(
        {"dataset_id": "dataset-123"}
    )
    cursor.sort.assert_called_once_with("version_number", 1)

    assert len(result) == 1
    assert isinstance(result[0], DatasetVersion)
    assert result[0].version_id == "v1"


@pytest.mark.asyncio
async def test_get_history_returns_empty_list(repository):
    repo, _, cursor = repository
    cursor.to_list.return_value = []

    result = await repo.get_history("dataset-123")

    assert result == []


@pytest.mark.asyncio
async def test_delete_by_id(repository):
    repo, collection, _ = repository

    collection.delete_one.return_value = MagicMock(deleted_count=1)

    result = await repo.delete_by_id("dataset-123", "v1")

    assert result is True
    collection.delete_one.assert_awaited_once_with(
        {"_id": "dataset-123:v1"}
    )


@pytest.mark.asyncio
async def test_delete_by_id_returns_false_when_missing(repository):
    repo, collection, _ = repository

    collection.delete_one.return_value = MagicMock(deleted_count=0)

    result = await repo.delete_by_id("dataset-123", "v1")

    assert result is False


@pytest.mark.asyncio
async def test_save_rejects_empty_dataset_id(version, repository):
    repo, collection, _ = repository
    version.dataset_id = ""

    with pytest.raises(ValueError, match="dataset_id"):
        await repo.save(version)

    collection.insert_one.assert_not_awaited()


@pytest.mark.asyncio
async def test_save_rejects_empty_version_id(version, repository):
    repo, collection, _ = repository
    version.version_id = ""

    with pytest.raises(ValueError, match="version_id"):
        await repo.save(version)

    collection.insert_one.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_by_id_rejects_empty_dataset_id(repository):
    repo, collection, _ = repository

    with pytest.raises(ValueError, match="dataset_id"):
        await repo.get_by_id("", "v1")

    collection.find_one.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_by_id_rejects_empty_version_id(repository):
    repo, collection, _ = repository

    with pytest.raises(ValueError, match="version_id"):
        await repo.get_by_id("dataset-123", "")

    collection.find_one.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_history_rejects_empty_dataset_id(repository):
    repo, collection, _ = repository

    with pytest.raises(ValueError, match="dataset_id"):
        await repo.get_history("")

    collection.find.assert_not_called()
