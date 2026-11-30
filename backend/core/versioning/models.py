
"""Data models for dataset versioning."""

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class DatasetVersion:
    """Immutable reference to a dataset version."""

    version_id: str
    dataset_id: str
    version_number: int

    parent_version_id: str | None = None
    operation_id: str | None = None

    checkpoint_reference: str | None = None

    created_at: datetime = field(default_factory=datetime.now)
    description: str = "Dataset version"