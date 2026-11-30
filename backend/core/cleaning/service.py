
"""Coordinate cleaning operations for in-memory and chunked datasets."""

from collections.abc import Iterator

import pandas as pd

from backend.core.cleaning.handlers.duplicate_handler import DuplicateHandler
from backend.core.cleaning.handlers.missing_value_handler import MissingValueHandler
from backend.core.cleaning.handlers.outlier_handler import OutlierHandler
from backend.core.cleaning.models import (
    CleaningConfig,
    CleaningOperationResult,
    CleaningResult,
    CleaningSummary,
)
from backend.core.ingestion.models import IngestionResult
from backend.core.profiling.models import DatasetProfile


class CleaningService:
    """Orchestrate dataset cleaning operations."""

    def __init__(
        self,
        missing_value_handler: MissingValueHandler | None = None,
        duplicate_handler: DuplicateHandler | None = None,
        outlier_handler: OutlierHandler | None = None,
    ):
        self.missing_value_handler = (
            missing_value_handler
            if missing_value_handler is not None
            else MissingValueHandler()
        )
        self.duplicate_handler = (
            duplicate_handler
            if duplicate_handler is not None
            else DuplicateHandler()
        )
        self.outlier_handler = (
            outlier_handler
            if outlier_handler is not None
            else OutlierHandler()
        )

    def clean(
        self,
        ingestion_result: IngestionResult,
        dataset_profile: DatasetProfile,
        cleaning_config: CleaningConfig,
    ) -> CleaningResult:
        """Clean an ingested dataset using the configured operations."""

        self._validate_input(
            ingestion_result,
            dataset_profile,
            cleaning_config,
        )

        if ingestion_result.dataframe is not None:
            return self._clean_in_memory(
                ingestion_result,
                dataset_profile,
                cleaning_config,
            )

        return self._clean_chunked(
            ingestion_result,
            dataset_profile,
            cleaning_config,
        )

    @staticmethod
    def _validate_input(
        ingestion_result: IngestionResult,
        dataset_profile: DatasetProfile,
        cleaning_config: CleaningConfig,
    ) -> None:
        """Validate cleaning inputs."""

        if ingestion_result is None:
            raise ValueError("IngestionResult cannot be None")

        if dataset_profile is None:
            raise ValueError("DatasetProfile cannot be None")

        if cleaning_config is None:
            raise ValueError("CleaningConfig cannot be None")

        if not ingestion_result.dataset_id:
            raise ValueError("Dataset ID cannot be empty")

        dataframe = ingestion_result.dataframe
        chunks = ingestion_result.chunks

        if dataframe is None and chunks is None:
            raise ValueError("IngestionResult contains no dataset data")

        if dataframe is not None and chunks is not None:
            raise ValueError(
                "IngestionResult cannot contain both dataframe and chunks"
            )

        if dataframe is not None and not isinstance(dataframe, pd.DataFrame):
            raise TypeError("IngestionResult dataframe must be a DataFrame")

        if chunks is not None and ingestion_result.metadata is None:
            raise ValueError("Dataset metadata is required for chunked processing")

    def _clean_in_memory(
        self,
        ingestion_result: IngestionResult,
        dataset_profile: DatasetProfile,
        cleaning_config: CleaningConfig,
    ) -> CleaningResult:
        """Execute cleaning operations on an in-memory DataFrame."""

        dataframe = ingestion_result.dataframe.copy(deep=True)

        original_rows = len(dataframe)
        original_columns = len(dataframe.columns)

        operation_results: list[CleaningOperationResult] = []

        if cleaning_config.handle_missing_values:
            dataframe, result = self.missing_value_handler.clean(
                dataframe,
                cleaning_config,
                dataset_profile,
            )
            operation_results.append(result)

        if cleaning_config.remove_duplicates:
            dataframe, result = self.duplicate_handler.clean(
                dataframe,
                cleaning_config,
            )
            operation_results.append(result)

        if cleaning_config.handle_outliers:
            dataframe, result = self.outlier_handler.clean(
                dataframe,
                cleaning_config,
                dataset_profile,
            )
            operation_results.append(result)

        summary = self._build_summary(
            original_rows=original_rows,
            final_rows=len(dataframe),
            original_columns=original_columns,
            final_columns=len(dataframe.columns),
            operation_results=operation_results,
        )

        return CleaningResult(
            dataset_id=ingestion_result.dataset_id,
            dataframe=dataframe,
            summary=summary,
        )

    def _clean_chunked(
        self,
        ingestion_result: IngestionResult,
        dataset_profile: DatasetProfile,
        cleaning_config: CleaningConfig,
    ) -> CleaningResult:
        """Execute cleaning operations lazily on dataset chunks."""

        source_chunks = ingestion_result.chunks

        original_stats: dict[str, int] = {
            "rows": 0,
            "columns": ingestion_result.metadata.column_count,
        }

        final_stats: dict[str, int] = {
            "rows": 0,
            "columns": ingestion_result.metadata.column_count,
        }

        operation_results: list[CleaningOperationResult] = []

        summary = CleaningSummary(
            original_rows=ingestion_result.metadata.row_count or 0,
            original_columns=ingestion_result.metadata.column_count,
            operations_performed=0,
            operation_results=operation_results,
        )

        def track_input() -> Iterator[pd.DataFrame]:
            expected_columns: list[str] | None = None

            for chunk in source_chunks:
                if not isinstance(chunk, pd.DataFrame):
                    raise TypeError(
                        "Every chunk must be a pandas DataFrame"
                    )

                current_columns = chunk.columns.tolist()

                if expected_columns is None:
                    expected_columns = current_columns
                elif current_columns != expected_columns:
                    raise ValueError(
                        "All chunks must have identical columns and column order"
                    )

                original_stats["rows"] += len(chunk)

                if original_stats["columns"] == 0:
                    original_stats["columns"] = len(chunk.columns)

                yield chunk

        current_chunks = track_input()

        if cleaning_config.handle_missing_values:
            current_chunks, result = self.missing_value_handler.clean_chunks(
                current_chunks,
                cleaning_config,
                dataset_profile,
            )
            operation_results.append(result)

        if cleaning_config.remove_duplicates:
            current_chunks, result = self.duplicate_handler.clean_chunks(
                current_chunks,
                cleaning_config,
            )
            operation_results.append(result)

        if cleaning_config.handle_outliers:
            current_chunks, result = self.outlier_handler.clean_chunks(
                current_chunks,
                cleaning_config,
                dataset_profile,
            )
            operation_results.append(result)

        def track_output() -> Iterator[pd.DataFrame]:
            for chunk in current_chunks:
                final_stats["rows"] += len(chunk)
                final_stats["columns"] = len(chunk.columns)
                yield chunk

            # Finalize summary only after successful full consumption.
            summary.original_rows = original_stats["rows"]
            summary.original_columns = original_stats["columns"]
            summary.final_rows = final_stats["rows"]
            summary.final_columns = final_stats["columns"]

            summary.total_rows_removed = (
                summary.original_rows - summary.final_rows
            )

            summary.total_values_changed = sum(
                result.values_changed for result in operation_results
            )

            summary.operations_performed = len(operation_results)

        return CleaningResult(
            dataset_id=ingestion_result.dataset_id,
            chunks=track_output(),
            summary=summary,
        )

    @staticmethod
    def _build_summary(
        original_rows: int,
        final_rows: int,
        original_columns: int,
        final_columns: int,
        operation_results: list[CleaningOperationResult],
    ) -> CleaningSummary:
        """Aggregate cleaning operation statistics."""

        return CleaningSummary(
            original_rows=original_rows,
            final_rows=final_rows,
            original_columns=original_columns,
            final_columns=final_columns,
            total_rows_removed=original_rows - final_rows,
            total_values_changed=sum(
                result.values_changed for result in operation_results
            ),
            operations_performed=len(operation_results),
            operation_results=operation_results,
        )
