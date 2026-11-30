"""Compatibility workflow for outlier treatment."""

from backend.core.cleaning.models import CleaningResult

from backend.application.dataset_cleaning_workflow import (
    prepare_dataset_cleaning,
)


async def treat_dataset_outliers(
    dataset_id: str,
    version_id: str,
    method: str = "iqr",
    action: str = "cap",
    columns: list[str] | None = None,
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
) -> CleaningResult:
    """Prepare an outlier-only cleaning result."""

    return await prepare_dataset_cleaning(
        dataset_id=dataset_id,
        version_id=version_id,
        handle_missing_values=False,
        remove_duplicates=False,
        handle_outliers=True,
        outlier_method=method,
        outlier_action=action,
        columns_to_clean=columns,
        iqr_multiplier=iqr_multiplier,
        zscore_threshold=zscore_threshold,
    )
