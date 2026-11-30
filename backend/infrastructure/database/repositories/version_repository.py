
"""Repository for persistent dataset version metadata."""

from dataclasses import asdict

from backend.core.versioning.models import DatasetVersion
from backend.infrastructure.database.base_repository import BaseRepository
from backend.infrastructure.database.mongodb import mongodb


class VersionRepository(BaseRepository):
    """Manage persistent dataset version metadata."""

    def __init__(self) -> None:
        database = mongodb.get_database()
        super().__init__(database["dataset_versions"])

    async def save(
        self,
        version: DatasetVersion,
    ) -> str:
        """Persist dataset version metadata in MongoDB."""

        if not version.dataset_id:
            raise ValueError("dataset_id cannot be empty")

        if not version.version_id:
            raise ValueError("version_id cannot be empty")

        document = self._to_document(version)

        return await self.insert_one(document)

    async def get_by_id(
        self,
        dataset_id: str,
        version_id: str,
    ) -> DatasetVersion | None:
        """Retrieve a dataset version by its ID."""

        if not dataset_id:
            raise ValueError("dataset_id cannot be empty")

        if not version_id:
            raise ValueError("version_id cannot be empty")

        document = await self.find_one(
            {
                "_id": f"{dataset_id}:{version_id}",
            }
        )

        if document is None:
            return None

        return self._from_document(document)

    async def get_latest(
        self,
        dataset_id: str,
    ) -> DatasetVersion | None:
        """Retrieve the latest version of a dataset."""

        if not dataset_id:
            raise ValueError("dataset_id cannot be empty")

        document = await self.collection.find_one(
            {"dataset_id": dataset_id},
            sort=[("version_number", -1)],
        )

        if document is None:
            return None

        return self._from_document(document)

    async def get_history(
        self,
        dataset_id: str,
    ) -> list[DatasetVersion]:
        """Retrieve all versions of a dataset in ascending order."""

        if not dataset_id:
            raise ValueError("dataset_id cannot be empty")

        cursor = (
            self.collection.find({"dataset_id": dataset_id})
            .sort("version_number", 1)
        )

        documents = await cursor.to_list()

        return [
            self._from_document(document)
            for document in documents
        ]

    async def delete_by_id(
        self,
        dataset_id: str,
        version_id: str,
    ) -> bool:
        """Delete dataset version metadata by its ID."""

        if not dataset_id:
            raise ValueError("dataset_id cannot be empty")

        if not version_id:
            raise ValueError("version_id cannot be empty")

        return await self.delete_one(
            {"_id": f"{dataset_id}:{version_id}"}
        )

    @staticmethod
    def _to_document(
        version: DatasetVersion,
    ) -> dict:
        """Convert dataset version into a MongoDB document."""

        document = asdict(version)

        document["_id"] = (
            f"{version.dataset_id}:{version.version_id}"
        )

        return document

    @staticmethod
    def _from_document(
        document: dict,
    ) -> DatasetVersion:
        """Convert a MongoDB document into a DatasetVersion."""

        document = document.copy()
        document.pop("_id", None)

        return DatasetVersion(**document)
