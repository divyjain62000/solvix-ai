
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseAPIClient(ABC):
    """Interface for communicating with the SolvixAI backend."""

    @abstractmethod
    async def ingest_dataset(self, file_path: Path) -> dict[str, Any]:
        """Ingest a dataset and return its metadata."""
        raise NotImplementedError
