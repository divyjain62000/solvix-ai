from unittest.mock import Mock

import pandas as pd
import pytest

from backend.core.cleaning.service import CleaningService
from backend.core.cleaning.models import (
    CleaningConfig,
    CleaningOperationResult,
)
from backend.core.ingestion.models import (
    DatasetMetadata,
    IngestionResult,
)
from backend.core.profiling.models import DatasetProfile


@pytest.fixture
def dataframe():
    return pd.DataFrame(
        {
            "age": [20, 30, 40],
            "salary": [20000, 30000, 40000],
        }
    )


@pytest.fixture
def ingestion_result(dataframe):
    return IngestionResult(
        dataset_id="dataset-1",
        filename="test.csv",
        file_path="test.csv",
        metadata=DatasetMetadata(
            filename="test.csv",
            file_size_bytes=100,
            row_count=3,
            column_count=2,
            columns=["age", "salary"],
            processing_mode="in_memory",
        ),
        dataframe=dataframe,
    )


@pytest.fixture
def dataset_profile():
    return Mock(spec=DatasetProfile)


def make_operation_result(operation_type):
    return CleaningOperationResult(
        operation_id=f"operation-{operation_type}",
        operation_type=operation_type,
        description=f"{operation_type} cleaning",
    )


def test_constructor_uses_default_handlers():
    service = CleaningService()

    assert service.missing_value_handler is not None
    assert service.duplicate_handler is not None
    assert service.outlier_handler is not None


def test_constructor_accepts_custom_handlers():
    missing_handler = Mock()
    duplicate_handler = Mock()
    outlier_handler = Mock()

    service = CleaningService(
        missing_value_handler=missing_handler,
        duplicate_handler=duplicate_handler,
        outlier_handler=outlier_handler,
    )

    assert service.missing_value_handler is missing_handler
    assert service.duplicate_handler is duplicate_handler
    assert service.outlier_handler is outlier_handler


def test_clean_in_memory_executes_enabled_handlers(
    ingestion_result,
    dataset_profile,
    dataframe,
):
    missing_handler = Mock()
    duplicate_handler = Mock()
    outlier_handler = Mock()

    missing_result = make_operation_result("missing_values")
    duplicate_result = make_operation_result("duplicates")
    outlier_result = make_operation_result("outliers")

    missing_handler.clean.return_value = (
        dataframe.copy(),
        missing_result,
    )
    duplicate_handler.clean.return_value = (
        dataframe.copy(),
        duplicate_result,
    )
    outlier_handler.clean.return_value = (
        dataframe.copy(),
        outlier_result,
    )

    service = CleaningService(
        missing_value_handler=missing_handler,
        duplicate_handler=duplicate_handler,
        outlier_handler=outlier_handler,
    )

    config = CleaningConfig(
        handle_missing_values=True,
        remove_duplicates=True,
        handle_outliers=True,
    )

    result = service.clean(
        ingestion_result,
        dataset_profile,
        config,
    )

    assert result.dataset_id == "dataset-1"
    assert isinstance(result.dataframe, pd.DataFrame)

    # Verify missing-value handler arguments.
    assert missing_handler.clean.call_count == 1

    actual_dataframe = missing_handler.clean.call_args.args[0]

    pd.testing.assert_frame_equal(
        actual_dataframe,
        dataframe,
    )

    assert missing_handler.clean.call_args.args[1] is config
    assert missing_handler.clean.call_args.args[2] is dataset_profile

    # Verify remaining handlers were called.
    assert duplicate_handler.clean.call_count == 1
    assert outlier_handler.clean.call_count == 1

    # Verify summary.
    assert result.summary.operations_performed == 3
    assert result.summary.original_rows == 3
    assert result.summary.final_rows == 3
    assert result.summary.total_rows_removed == 0
    assert result.summary.total_values_changed == 0

    assert result.summary.operation_results == [
        missing_result,
        duplicate_result,
        outlier_result,
    ]


def test_clean_skips_disabled_handlers(
    ingestion_result,
    dataset_profile,
):
    missing_handler = Mock()
    duplicate_handler = Mock()
    outlier_handler = Mock()

    service = CleaningService(
        missing_value_handler=missing_handler,
        duplicate_handler=duplicate_handler,
        outlier_handler=outlier_handler,
    )

    config = CleaningConfig(
        handle_missing_values=False,
        remove_duplicates=False,
        handle_outliers=False,
    )

    result = service.clean(
        ingestion_result,
        dataset_profile,
        config,
    )

    missing_handler.clean.assert_not_called()
    duplicate_handler.clean.assert_not_called()
    outlier_handler.clean.assert_not_called()

    assert result.summary.operations_performed == 0
    assert len(result.dataframe) == 3


def test_clean_rejects_missing_dataset_data(dataset_profile):
    ingestion_result = Mock(spec=IngestionResult)
    ingestion_result.dataset_id = "dataset-1"
    ingestion_result.dataframe = None
    ingestion_result.chunks = None

    service = CleaningService()

    with pytest.raises(ValueError, match="no dataset data"):
        service.clean(
            ingestion_result,
            dataset_profile,
            CleaningConfig(),
        )


def test_clean_rejects_both_dataframe_and_chunks(
    ingestion_result,
    dataset_profile,
):
    ingestion_result.chunks = iter([])

    service = CleaningService()

    with pytest.raises(ValueError, match="both dataframe and chunks"):
        service.clean(
            ingestion_result,
            dataset_profile,
            CleaningConfig(),
        )


def test_clean_rejects_empty_dataset_id(
    ingestion_result,
    dataset_profile,
):
    ingestion_result.dataset_id = ""

    service = CleaningService()

    with pytest.raises(ValueError, match="Dataset ID"):
        service.clean(
            ingestion_result,
            dataset_profile,
            CleaningConfig(),
        )


def test_clean_chunked_executes_enabled_handlers(dataset_profile):
    chunks = [
        pd.DataFrame({"age": [20, 30], "salary": [20000, 30000]}),
        pd.DataFrame({"age": [40, 50], "salary": [40000, 50000]}),
    ]

    ingestion_result = IngestionResult(
        dataset_id="dataset-1",
        filename="test.csv",
        file_path="test.csv",
        metadata=DatasetMetadata(
            filename="test.csv",
            file_size_bytes=100,
            row_count=4,
            column_count=2,
            columns=["age", "salary"],
            processing_mode="chunked",
        ),
        chunks=iter(chunks),
    )

    missing_handler = Mock()
    duplicate_handler = Mock()
    outlier_handler = Mock()

    missing_result = make_operation_result("missing_values")
    duplicate_result = make_operation_result("duplicates")
    outlier_result = make_operation_result("outliers")

    missing_handler.clean_chunks.side_effect = lambda chunks, config, profile: (
        chunks,
        missing_result,
    )
    duplicate_handler.clean_chunks.side_effect = lambda chunks, config: (
        chunks,
        duplicate_result,
    )
    outlier_handler.clean_chunks.side_effect = lambda chunks, config, profile: (
        chunks,
        outlier_result,
    )

    service = CleaningService(
        missing_value_handler=missing_handler,
        duplicate_handler=duplicate_handler,
        outlier_handler=outlier_handler,
    )

    config = CleaningConfig(
        handle_missing_values=True,
        remove_duplicates=True,
        handle_outliers=True,
    )

    result = service.clean(
        ingestion_result,
        dataset_profile,
        config,
    )

    # Verify all handlers were invoked.
    missing_handler.clean_chunks.assert_called_once()
    duplicate_handler.clean_chunks.assert_called_once()
    outlier_handler.clean_chunks.assert_called_once()

    # Verify chunked result.
    assert result.dataframe is None
    assert result.chunks is not None

    # Consume the lazy iterator.
    cleaned_chunks = list(result.chunks)

    assert len(cleaned_chunks) == 2
    assert sum(len(chunk) for chunk in cleaned_chunks) == 4

    assert result.summary.original_rows == 4
    assert result.summary.final_rows == 4
    assert result.summary.operations_performed == 3


def test_clean_chunked_processing_is_lazy(dataset_profile):
    consumed = []

    def chunk_generator():
        for index in range(2):
            consumed.append(index)
            yield pd.DataFrame(
                {
                    "age": [20 + index],
                    "salary": [20000 + index * 10000],
                }
            )

    ingestion_result = IngestionResult(
        dataset_id="dataset-1",
        filename="test.csv",
        file_path="test.csv",
        metadata=DatasetMetadata(
            filename="test.csv",
            file_size_bytes=100,
            row_count=2,
            column_count=2,
            columns=["age", "salary"],
            processing_mode="chunked",
        ),
        chunks=chunk_generator(),
    )

    service = CleaningService(
        missing_value_handler=Mock(),
        duplicate_handler=Mock(),
        outlier_handler=Mock(),
    )

    config = CleaningConfig(
        handle_missing_values=False,
        remove_duplicates=False,
        handle_outliers=False,
    )

    result = service.clean(
        ingestion_result,
        dataset_profile,
        config,
    )

    # Source must not be consumed during service.clean().
    assert consumed == []

    # Consuming the result should consume the source.
    cleaned_chunks = list(result.chunks)

    assert consumed == [0, 1]
    assert len(cleaned_chunks) == 2
    assert result.summary.final_rows == 2


def test_clean_chunked_summary_accuracy(dataset_profile):
    chunks = [
        pd.DataFrame({"age": [20, 30, 40], "salary": [20000, 30000, 40000]}),
        pd.DataFrame({"age": [50, 60], "salary": [50000, 60000]}),
    ]

    ingestion_result = IngestionResult(
        dataset_id="dataset-1",
        filename="test.csv",
        file_path="test.csv",
        metadata=DatasetMetadata(
            filename="test.csv",
            file_size_bytes=100,
            row_count=5,
            column_count=2,
            columns=["age", "salary"],
            processing_mode="chunked",
        ),
        chunks=iter(chunks),
    )

    missing_handler = Mock()
    duplicate_handler = Mock()
    outlier_handler = Mock()

    missing_result = make_operation_result("missing_values")
    duplicate_result = make_operation_result("duplicates")
    outlier_result = make_operation_result("outliers")

    def remove_one_row(chunks, result):
        def generator():
            for chunk in chunks:
                yield chunk
            yield (
                pd.DataFrame({"age": [70], "salary": [70000]})
                if False
                else pd.DataFrame({"age": [], "salary": []})
            )

        return generator(), result

    def missing_clean(chunks, config, profile):
        def generator():
            for index, chunk in enumerate(chunks):
                if index == 0 and len(chunk) > 1:
                    yield chunk.iloc[:-1]
                else:
                    yield chunk

        return generator(), missing_result

    def duplicate_clean(chunks, config):
        def generator():
            for index, chunk in enumerate(chunks):
                if index == 0 and len(chunk) > 1:
                    yield chunk.iloc[:-1]
                else:
                    yield chunk

        return generator(), duplicate_result

    # Outlier handler does not remove additional rows.
    outlier_handler.clean_chunks.side_effect = lambda chunks, config, profile: (
        chunks,
        outlier_result,
    )
    missing_handler.clean_chunks.side_effect = missing_clean
    duplicate_handler.clean_chunks.side_effect = duplicate_clean

    service = CleaningService(
        missing_value_handler=missing_handler,
        duplicate_handler=duplicate_handler,
        outlier_handler=outlier_handler,
    )

    config = CleaningConfig(
        handle_missing_values=True,
        remove_duplicates=True,
        handle_outliers=True,
    )

    result = service.clean(
        ingestion_result,
        dataset_profile,
        config,
    )

    cleaned_chunks = list(result.chunks)

    assert sum(len(chunk) for chunk in cleaned_chunks) == 3

    assert result.summary.original_rows == 5
    assert result.summary.final_rows == 3
    assert result.summary.total_rows_removed == 2
    assert result.summary.original_columns == 2
    assert result.summary.final_columns == 2
    assert result.summary.operations_performed == 3


def test_clean_propagates_handler_exception(
    ingestion_result,
    dataset_profile,
):
    missing_handler = Mock()
    missing_handler.clean.side_effect = RuntimeError("Missing value cleaning failed")

    service = CleaningService(
        missing_value_handler=missing_handler,
        duplicate_handler=Mock(),
        outlier_handler=Mock(),
    )

    with pytest.raises(
        RuntimeError,
        match="Missing value cleaning failed",
    ):
        service.clean(
            ingestion_result,
            dataset_profile,
            CleaningConfig(),
        )


def test_clean_chunked_rejects_invalid_chunk(dataset_profile):
    ingestion_result = IngestionResult(
        dataset_id="dataset-1",
        filename="test.csv",
        file_path="test.csv",
        metadata=DatasetMetadata(
            filename="test.csv",
            file_size_bytes=100,
            row_count=1,
            column_count=2,
            columns=["age", "salary"],
            processing_mode="chunked",
        ),
        chunks=iter(["invalid chunk"]),
    )

    service = CleaningService()

    config = CleaningConfig(
        handle_missing_values=False,
        remove_duplicates=False,
        handle_outliers=False,
    )

    result = service.clean(
        ingestion_result,
        dataset_profile,
        config,
    )

    with pytest.raises(
        TypeError,
        match="Every chunk must be a pandas DataFrame",
    ):
        list(result.chunks)


def test_clean_chunked_rejects_invalid_chunk(dataset_profile):
    ingestion_result = IngestionResult(
        dataset_id="dataset-1",
        filename="test.csv",
        file_path="test.csv",
        metadata=DatasetMetadata(
            filename="test.csv",
            file_size_bytes=100,
            row_count=1,
            column_count=2,
            columns=["age", "salary"],
            processing_mode="chunked",
        ),
        chunks=iter(["invalid chunk"]),
    )

    service = CleaningService()

    config = CleaningConfig(
        handle_missing_values=False,
        remove_duplicates=False,
        handle_outliers=False,
    )

    result = service.clean(
        ingestion_result,
        dataset_profile,
        config,
    )

    with pytest.raises(
        TypeError,
        match="Every chunk must be a pandas DataFrame",
    ):
        list(result.chunks)


def test_clean_chunked_propagates_source_iteration_error(
    dataset_profile,
):
    def failing_chunks():
        yield pd.DataFrame(
            {
                "age": [20, 30],
                "salary": [20000, 30000],
            }
        )

        raise RuntimeError("Source iteration failed")

    ingestion_result = IngestionResult(
        dataset_id="dataset-1",
        filename="test.csv",
        file_path="test.csv",
        metadata=DatasetMetadata(
            filename="test.csv",
            file_size_bytes=100,
            row_count=2,
            column_count=2,
            columns=["age", "salary"],
            processing_mode="chunked",
        ),
        chunks=failing_chunks(),
    )

    service = CleaningService()

    config = CleaningConfig(
        handle_missing_values=False,
        remove_duplicates=False,
        handle_outliers=False,
    )

    result = service.clean(
        ingestion_result,
        dataset_profile,
        config,
    )

    with pytest.raises(
        RuntimeError,
        match="Source iteration failed",
    ):
        list(result.chunks)
