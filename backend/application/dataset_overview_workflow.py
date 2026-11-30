"""Backend workflow for retrieving dataset overview information."""

from backend.core.profiling.models import DatasetProfile
from backend.infrastructure.database.mongodb import mongodb
from backend.infrastructure.database.repositories.profile_repository import (
    ProfileRepository,
)


async def get_dataset_profile(
    dataset_id: str,
    version_id: str,
) -> DatasetProfile | None:
    """Retrieve the profile for a specific dataset version."""

    try:
        await mongodb.connect()

        profile_repository = ProfileRepository()

        return await profile_repository.get_by_version(
            dataset_id=dataset_id,
            version_id=version_id,
        )

    finally:
        await mongodb.disconnect()
