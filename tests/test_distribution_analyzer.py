from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest

from backend.core.eda.analyzers.distribution_analyzer import (
    DistributionAnalyzer,
)
from backend.core.profiling.models import (
    ColumnProfile,
    DatasetProfile,
)


@pytest.fixture
def analyzer():
    return DistributionAnalyzer()


def create_profile(
    name: str,
    inferred_type: str,
    total_values: int = 0,
    missing_values: int = 0,
    numeric_statistics: dict | None = None,
    categorical_statistics: dict | None = None,
) -> ColumnProfile:
    return ColumnProfile(
        name=name,
        data_type=inferred_type,
        inferred_type=inferred_type,
        total_values=total_values,
        missing_values=missing_values,
        numeric_statistics=numeric_statistics or {},
        categorical_statistics=categorical_statistics or {},
    )


def create_dataset_profile(*columns: ColumnProfile) -> DatasetProfile:
    return DatasetProfile(
        dataset_id="dataset-1",
        total_rows=10,
        total_columns=len(columns),
        columns=list(columns),
    )


def numeric_profile(
    name: str = "age",
    minimum: float = 10,
    maximum: float = 50,
    total_values: int = 6,
    missing_values: int = 0,
) -> ColumnProfile:
    return create_profile(
        name=name,
        inferred_type="numerical",
        total_values=total_values,
        missing_values=missing_values,
        numeric_statistics={
            "count": total_values - missing_values,
            "mean": 30,
            "std": 10,
            "min": minimum,
            "25%": 20,
            "50%": 30,
            "75%": 40,
            "max": maximum,
            "variance": 100,
            "mode": None,
        },
    )


def categorical_profile(
    name: str = "city",
    total_values: int = 6,
    missing_values: int = 0,
) -> ColumnProfile:
    return create_profile(
        name=name,
        inferred_type="categorical",
        total_values=total_values,
        missing_values=missing_values,
        categorical_statistics={
            "unique": 3,
            "value_counts": {
                "London": 3,
                "Paris": 2,
                "Tokyo": 1,
            },
        },
    )


def boolean_profile(
    name: str = "active",
    total_values: int = 6,
    missing_values: int = 0,
) -> ColumnProfile:
    return create_profile(
        name=name,
        inferred_type="boolean",
        total_values=total_values,
        missing_values=missing_values,
        categorical_statistics={
            "unique": 2,
            "value_counts": {
                True: 4,
                False: 2,
            },
        },
    )


def datetime_profile(
    name: str = "created_at",
    total_values: int = 6,
    missing_values: int = 0,
) -> ColumnProfile:
    return create_profile(
        name=name,
        inferred_type="datetime",
        total_values=total_values,
        missing_values=missing_values,
    )


def make_chunks(*dataframes: pd.DataFrame) -> Iterator[pd.DataFrame]:
    return iter(dataframes)


# ---------------------------------------------------------
# In-memory numerical tests
# ---------------------------------------------------------


def test_analyze_numerical(analyzer):
    dataframe = pd.DataFrame(
        {
            "age": [10, 20, 30, 40, 50],
        }
    )

    profile = create_dataset_profile(numeric_profile(total_values=5))

    result = analyzer.analyze(
        dataframe,
        profile,
        "age",
        bins=5,
    )

    assert result.column_name == "age"
    assert result.distribution_type == "numerical"
    assert result.total_values == 5
    assert result.rows_analyzed == 5
    assert len(result.bin_edges) == 6
    assert sum(result.frequencies) == 5


def test_analyze_categorical(analyzer):
    dataframe = pd.DataFrame(
        {
            "city": ["London", "London", "Paris", "Paris", "London", "Tokyo"],
        }
    )

    profile = create_dataset_profile(categorical_profile())

    result = analyzer.analyze(
        dataframe,
        profile,
        "city",
    )

    assert result.distribution_type == "categorical"
    assert result.categories == ["London", "Paris", "Tokyo"]
    assert result.category_frequencies == [3, 2, 1]


def test_analyze_boolean(analyzer):
    dataframe = pd.DataFrame(
        {
            "active": [True, True, False, True, False, True],
        }
    )

    profile = create_dataset_profile(boolean_profile())

    result = analyzer.analyze(
        dataframe,
        profile,
        "active",
    )

    assert result.distribution_type == "boolean"
    assert result.categories == [True, False]
    assert result.category_frequencies == [4, 2]


def test_analyze_datetime(analyzer):
    dataframe = pd.DataFrame(
        {
            "created_at": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-15",
                    "2025-02-01",
                    "2025-02-10",
                    "2025-03-01",
                ]
            ),
        }
    )

    profile = create_dataset_profile(datetime_profile(total_values=5))

    result = analyzer.analyze(
        dataframe,
        profile,
        "created_at",
    )

    assert result.distribution_type == "datetime"
    assert result.categories == ["2025-01", "2025-02", "2025-03"]
    assert result.category_frequencies == [2, 2, 1]
    assert result.statistics["minimum"] == "2025-01-01 00:00:00"
    assert result.statistics["maximum"] == "2025-03-01 00:00:00"


def test_analyze_numeric_with_missing_and_infinite_values(analyzer):
    dataframe = pd.DataFrame(
        {
            "age": [10, 20, np.nan, np.inf, 40, -np.inf],
        }
    )

    profile = create_dataset_profile(
        numeric_profile(
            minimum=10,
            maximum=40,
            total_values=6,
            missing_values=1,
        )
    )

    result = analyzer.analyze(
        dataframe,
        profile,
        "age",
        bins=3,
    )

    assert result.total_values == 6
    assert result.missing_values == 1
    assert sum(result.frequencies) == 3


def test_analyze_categorical_without_complete_profile_counts(analyzer):
    dataframe = pd.DataFrame(
        {
            "city": ["A", "A", "B", "C", "C", "C"],
        }
    )

    profile = create_dataset_profile(
        create_profile(
            name="city",
            inferred_type="categorical",
            total_values=6,
            categorical_statistics={
                "unique": 3,
                "value_counts": {"A": 2},
            },
        )
    )

    result = analyzer.analyze(
        dataframe,
        profile,
        "city",
    )

    assert result.categories == ["C", "A", "B"]
    assert result.category_frequencies == [3, 2, 1]


# ---------------------------------------------------------
# Chunked numerical tests
# ---------------------------------------------------------


def test_analyze_chunks_numerical(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"age": [10, 20, 30]}),
        pd.DataFrame({"age": [40, 50, 20]}),
    )

    profile = create_dataset_profile(numeric_profile(total_values=6))

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "age",
        bins=4,
    )

    assert result.column_name == "age"
    assert result.distribution_type == "numerical"
    assert result.rows_analyzed == 6
    assert result.total_values == 6
    assert result.missing_values == 0
    assert len(result.bin_edges) == 5
    assert sum(result.frequencies) == 6


def test_analyze_chunks_numerical_with_missing_values(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"age": [10, np.nan, 20]}),
        pd.DataFrame({"age": [30, np.nan, 40]}),
    )

    profile = create_dataset_profile(
        numeric_profile(
            total_values=6,
            missing_values=2,
        )
    )

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "age",
        bins=4,
    )

    assert result.rows_analyzed == 6
    assert result.total_values == 6
    assert result.missing_values == 2
    assert sum(result.frequencies) == 4


def test_analyze_chunks_numerical_with_infinite_values(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"age": [10, np.inf, 20]}),
        pd.DataFrame({"age": [30, -np.inf, 40]}),
    )

    profile = create_dataset_profile(numeric_profile(total_values=6))

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "age",
        bins=4,
    )

    assert sum(result.frequencies) == 4
    assert result.rows_analyzed == 6


def test_analyze_chunks_constant_numerical_column(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"age": [10, 10]}),
        pd.DataFrame({"age": [10, 10]}),
    )

    profile = create_dataset_profile(
        numeric_profile(
            minimum=10,
            maximum=10,
            total_values=4,
        )
    )

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "age",
    )

    assert result.bin_edges == []
    assert result.frequencies == []
    assert result.rows_analyzed == 4


def test_analyze_chunks_numerical_without_profile_min_max(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"age": [10, 20, 30]}),
    )

    profile = create_dataset_profile(
        create_profile(
            name="age",
            inferred_type="numerical",
            total_values=3,
            numeric_statistics={
                "count": 3,
                "min": None,
                "max": None,
            },
        )
    )

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "age",
    )

    assert result.bin_edges == []
    assert result.frequencies == []
    assert result.rows_analyzed == 3


def test_analyze_chunks_numerical_empty_chunks(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"age": pd.Series(dtype=float)}),
        pd.DataFrame({"age": pd.Series(dtype=float)}),
    )

    profile = create_dataset_profile(numeric_profile(total_values=0))

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "age",
    )

    assert result.rows_analyzed == 0
    assert result.total_values == 0
    assert result.missing_values == 0
    assert sum(result.frequencies) == 0


# ---------------------------------------------------------
# Chunked categorical tests
# ---------------------------------------------------------


def test_analyze_chunks_categorical(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"city": ["London", "Paris", "London"]}),
        pd.DataFrame({"city": ["Tokyo", "London", "Paris"]}),
    )

    profile = create_dataset_profile(categorical_profile())

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "city",
    )

    assert result.distribution_type == "categorical"
    assert result.categories == ["London", "Paris", "Tokyo"]
    assert result.category_frequencies == [3, 2, 1]
    assert result.rows_analyzed == 6


def test_analyze_chunks_categorical_with_missing_values(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"city": ["London", None, "Paris"]}),
        pd.DataFrame({"city": ["London", None, "Tokyo"]}),
    )

    profile = create_dataset_profile(
        categorical_profile(
            total_values=6,
            missing_values=2,
        )
    )

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "city",
    )

    assert result.total_values == 6
    assert result.missing_values == 2
    assert result.categories == ["London", "Paris", "Tokyo"]
    assert result.category_frequencies == [2, 1, 1]


def test_analyze_chunks_categorical_empty_chunks(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"city": pd.Series(dtype=object)}),
        pd.DataFrame({"city": pd.Series(dtype=object)}),
    )

    profile = create_dataset_profile(
        categorical_profile(
            total_values=0,
            missing_values=0,
        )
    )

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "city",
    )

    assert result.rows_analyzed == 0
    assert result.categories == []
    assert result.category_frequencies == []


# ---------------------------------------------------------
# Chunked boolean tests
# ---------------------------------------------------------


def test_analyze_chunks_boolean(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"active": [True, False, True]}),
        pd.DataFrame({"active": [True, True, False]}),
    )

    profile = create_dataset_profile(boolean_profile())

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "active",
    )

    assert result.distribution_type == "boolean"
    assert result.categories == [True, False]
    assert result.category_frequencies == [4, 2]


def test_analyze_chunks_boolean_with_missing_values(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"active": [True, None, False]}),
        pd.DataFrame({"active": [True, None, True]}),
    )

    profile = create_dataset_profile(
        boolean_profile(
            total_values=6,
            missing_values=2,
        )
    )

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "active",
    )

    assert result.missing_values == 2
    assert result.categories == [True, False]
    assert result.category_frequencies == [3, 1]


# ---------------------------------------------------------
# Chunked datetime tests
# ---------------------------------------------------------


def test_analyze_chunks_datetime(analyzer):
    chunks = make_chunks(
        pd.DataFrame(
            {
                "created_at": pd.to_datetime(
                    [
                        "2025-01-01",
                        "2025-01-15",
                        "2025-02-01",
                    ]
                )
            }
        ),
        pd.DataFrame(
            {
                "created_at": pd.to_datetime(
                    [
                        "2025-02-10",
                        "2025-03-01",
                        "2025-03-15",
                    ]
                )
            }
        ),
    )

    profile = create_dataset_profile(datetime_profile())

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "created_at",
    )

    assert result.distribution_type == "datetime"
    assert result.categories == ["2025-01", "2025-02", "2025-03"]
    assert result.category_frequencies == [2, 2, 2]
    assert result.statistics["minimum"] == "2025-01-01 00:00:00"
    assert result.statistics["maximum"] == "2025-03-15 00:00:00"


def test_analyze_chunks_datetime_with_missing_values(analyzer):
    chunks = make_chunks(
        pd.DataFrame(
            {
                "created_at": [
                    "2025-01-01",
                    None,
                    "2025-01-15",
                ]
            }
        ),
        pd.DataFrame(
            {
                "created_at": [
                    "2025-02-01",
                    None,
                    "2025-02-15",
                ]
            }
        ),
    )

    profile = create_dataset_profile(
        datetime_profile(
            total_values=6,
            missing_values=2,
        )
    )

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "created_at",
    )

    assert result.missing_values == 2
    assert result.categories == ["2025-01", "2025-02"]
    assert result.category_frequencies == [2, 2]


def test_analyze_chunks_datetime_empty_chunks(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"created_at": pd.Series(dtype="datetime64[ns]")}),
    )

    profile = create_dataset_profile(
        datetime_profile(
            total_values=0,
            missing_values=0,
        )
    )

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "created_at",
    )

    assert result.rows_analyzed == 0
    assert result.categories == []
    assert result.category_frequencies == []
    assert result.statistics == {}


# ---------------------------------------------------------
# Validation tests
# ---------------------------------------------------------


@pytest.mark.parametrize("invalid_bins", [0, -1, 1.5, True, "10", None])
def test_analyze_chunks_invalid_bins(analyzer, invalid_bins):
    chunks = make_chunks(
        pd.DataFrame({"age": [10, 20]}),
    )

    profile = create_dataset_profile(numeric_profile(total_values=2))

    with pytest.raises(ValueError, match="bins"):
        analyzer.analyze_chunks(
            chunks,
            profile,
            "age",
            bins=invalid_bins,
        )


def test_analyze_chunks_invalid_profile(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"age": [10, 20]}),
    )

    with pytest.raises(TypeError, match="dataset_profile"):
        analyzer.analyze_chunks(
            chunks,
            "invalid",
            "age",
        )


@pytest.mark.parametrize("invalid_column", ["", " ", None, 123])
def test_analyze_chunks_invalid_column_name(analyzer, invalid_column):
    chunks = make_chunks(
        pd.DataFrame({"age": [10, 20]}),
    )

    profile = create_dataset_profile(numeric_profile(total_values=2))

    with pytest.raises(ValueError, match="column_name"):
        analyzer.analyze_chunks(
            chunks,
            profile,
            invalid_column,
        )


def test_analyze_chunks_missing_column_profile(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"age": [10, 20]}),
    )

    profile = DatasetProfile(
        dataset_id="dataset-1",
        columns=[],
    )

    with pytest.raises(ValueError, match="Column profile not found"):
        analyzer.analyze_chunks(
            chunks,
            profile,
            "age",
        )


def test_analyze_chunks_missing_column_in_chunk(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"height": [170, 180]}),
    )

    profile = create_dataset_profile(numeric_profile(total_values=2))

    with pytest.raises(ValueError, match="Column not found"):
        analyzer.analyze_chunks(
            chunks,
            profile,
            "age",
        )


def test_analyze_chunks_invalid_chunk_type(analyzer):
    chunks = iter(
        [
            pd.DataFrame({"age": [10, 20]}),
            "invalid",
        ]
    )

    profile = create_dataset_profile(numeric_profile(total_values=4))

    with pytest.raises(TypeError, match="Every chunk"):
        analyzer.analyze_chunks(
            chunks,
            profile,
            "age",
        )


def test_analyze_chunks_dataframe_instead_of_iterator(analyzer):
    chunks = pd.DataFrame({"age": [10, 20]})

    profile = create_dataset_profile(numeric_profile(total_values=2))

    with pytest.raises(TypeError, match="iterable"):
        analyzer.analyze_chunks(
            chunks,
            profile,
            "age",
        )


def test_analyze_chunks_unsupported_distribution_type(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"value": [1, 2]}),
    )

    profile = create_dataset_profile(
        create_profile(
            name="value",
            inferred_type="unsupported",
            total_values=2,
        )
    )

    with pytest.raises(ValueError, match="Unsupported distribution type"):
        analyzer.analyze_chunks(
            chunks,
            profile,
            "value",
        )


# ---------------------------------------------------------
# Additional behavior tests
# ---------------------------------------------------------


def test_analyze_chunks_does_not_modify_input(analyzer):
    first = pd.DataFrame({"age": [10, 20, 30]})
    second = pd.DataFrame({"age": [40, 50, 20]})

    first_original = first.copy(deep=True)
    second_original = second.copy(deep=True)

    profile = create_dataset_profile(numeric_profile(total_values=6))

    analyzer.analyze_chunks(
        make_chunks(first, second),
        profile,
        "age",
        bins=4,
    )

    pd.testing.assert_frame_equal(first, first_original)
    pd.testing.assert_frame_equal(second, second_original)


def test_analyze_chunks_empty_iterator(analyzer):
    profile = create_dataset_profile(numeric_profile(total_values=0))

    result = analyzer.analyze_chunks(
        iter([]),
        profile,
        "age",
    )

    assert result.rows_analyzed == 0
    assert result.total_values == 0
    assert result.missing_values == 0
    assert result.bin_edges == []
    assert result.frequencies == []


def test_analyze_chunks_uses_actual_chunk_counts(analyzer):
    chunks = make_chunks(
        pd.DataFrame({"age": [10, 20, np.nan]}),
        pd.DataFrame({"age": [30, 40]}),
    )

    # Profile counts intentionally differ from actual chunk counts.
    profile = create_dataset_profile(
        numeric_profile(
            total_values=100,
            missing_values=20,
        )
    )

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        "age",
        bins=4,
    )

    assert result.rows_analyzed == 5
    assert result.total_values == 5
    assert result.missing_values == 1
    assert sum(result.frequencies) == 4
