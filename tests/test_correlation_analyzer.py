import numpy as np
import pandas as pd
import pytest

from backend.core.eda.analyzers.correlation_analyzer import (
    CorrelationAnalyzer,
)
from backend.core.profiling.models import (
    ColumnProfile,
    DatasetProfile,
)


@pytest.fixture
def analyzer():
    return CorrelationAnalyzer()


def create_profile(dataframe):
    return DatasetProfile(
        dataset_id="test-dataset",
        total_rows=len(dataframe),
        total_columns=len(dataframe.columns),
        columns=[
            ColumnProfile(
                name=column,
                data_type=str(dataframe[column].dtype),
                inferred_type="numerical",
                total_values=len(dataframe),
            )
            for column in dataframe.columns
        ],
    )


@pytest.fixture
def dataframe():
    return pd.DataFrame(
        {
            "age": [20, 25, 30, 35, 40, 45],
            "salary": [20000, 25000, 30000, 35000, 40000, 45000],
            "experience": [1, 2, 3, 4, 5, 6],
        }
    )


@pytest.fixture
def dataset_profile(dataframe):
    return create_profile(dataframe)


# --------------------------------------------------
# In-memory Pearson tests
# --------------------------------------------------


def test_analyze_pearson(analyzer, dataframe, dataset_profile):
    result = analyzer.analyze(
        dataframe,
        dataset_profile,
        method="pearson",
    )

    expected = dataframe.corr(method="pearson")

    assert result.method == "pearson"
    assert result.columns == list(dataframe.columns)
    assert result.rows_analyzed == len(dataframe)

    for column in dataframe.columns:
        for other_column in dataframe.columns:
            assert result.matrix[column][other_column] == pytest.approx(
                expected.loc[column, other_column]
            )


# --------------------------------------------------
# In-memory Spearman tests
# --------------------------------------------------


def test_analyze_spearman(analyzer, dataframe, dataset_profile):
    result = analyzer.analyze(
        dataframe,
        dataset_profile,
        method="spearman",
    )

    expected = dataframe.corr(method="spearman")

    assert result.method == "spearman"

    for column in dataframe.columns:
        for other_column in dataframe.columns:
            assert result.matrix[column][other_column] == pytest.approx(
                expected.loc[column, other_column]
            )


# --------------------------------------------------
# Chunked Pearson tests
# --------------------------------------------------


def test_analyze_chunks_pearson(analyzer, dataframe, dataset_profile):
    chunks = [
        dataframe.iloc[:2],
        dataframe.iloc[2:4],
        dataframe.iloc[4:],
    ]

    result = analyzer.analyze_chunks(
        chunks,
        dataset_profile,
        method="pearson",
    )

    expected = dataframe.corr(method="pearson")

    assert result.method == "pearson"
    assert result.rows_analyzed == len(dataframe)

    for column in dataframe.columns:
        for other_column in dataframe.columns:
            assert result.matrix[column][other_column] == pytest.approx(
                expected.loc[column, other_column]
            )


# --------------------------------------------------
# Chunked Spearman tests
# --------------------------------------------------


def test_analyze_chunks_spearman(analyzer, dataframe, dataset_profile):
    chunks = [
        dataframe.iloc[:2],
        dataframe.iloc[2:4],
        dataframe.iloc[4:],
    ]

    result = analyzer.analyze_chunks(
        chunks,
        dataset_profile,
        method="spearman",
    )

    expected = dataframe.corr(method="spearman")

    assert result.method == "spearman"
    assert result.rows_analyzed == len(dataframe)

    for column in dataframe.columns:
        for other_column in dataframe.columns:
            assert result.matrix[column][other_column] == pytest.approx(
                expected.loc[column, other_column]
            )


# --------------------------------------------------
# Spearman tied values
# --------------------------------------------------


def test_analyze_chunks_spearman_with_ties(analyzer):
    dataframe = pd.DataFrame(
        {
            "first": [1, 1, 2, 2, 3, 3],
            "second": [3, 2, 2, 1, 1, 3],
        }
    )

    profile = create_profile(dataframe)

    chunks = [
        dataframe.iloc[:2],
        dataframe.iloc[2:4],
        dataframe.iloc[4:],
    ]

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        method="spearman",
    )

    expected = dataframe.corr(method="spearman")

    assert result.matrix["first"]["second"] == pytest.approx(
        expected.loc["first", "second"]
    )


# --------------------------------------------------
# Missing values
# --------------------------------------------------


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_analyze_chunks_with_missing_values(analyzer, method):
    dataframe = pd.DataFrame(
        {
            "first": [1, 2, np.nan, 4, 5, 6],
            "second": [2, np.nan, 6, 8, 10, 12],
        }
    )

    profile = create_profile(dataframe)

    chunks = [
        dataframe.iloc[:2],
        dataframe.iloc[2:4],
        dataframe.iloc[4:],
    ]

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        method=method,
    )

    expected = dataframe.corr(method=method)

    assert result.matrix["first"]["second"] == pytest.approx(
        expected.loc["first", "second"]
    )


# --------------------------------------------------
# Infinite values
# --------------------------------------------------


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_analyze_chunks_with_infinite_values(analyzer, method):
    dataframe = pd.DataFrame(
        {
            "first": [1, 2, np.inf, 4, 5],
            "second": [2, 4, 6, -np.inf, 10],
        }
    )

    profile = create_profile(dataframe)

    chunks = [
        dataframe.iloc[:2],
        dataframe.iloc[2:],
    ]

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        method=method,
    )

    expected_dataframe = dataframe.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    expected = expected_dataframe.corr(method=method)

    assert result.matrix["first"]["second"] == pytest.approx(
        expected.loc["first", "second"]
    )


# --------------------------------------------------
# Constant columns
# --------------------------------------------------


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_analyze_chunks_with_constant_column(analyzer, method):
    dataframe = pd.DataFrame(
        {
            "first": [1, 2, 3, 4, 5],
            "constant": [10, 10, 10, 10, 10],
        }
    )

    profile = create_profile(dataframe)

    chunks = [
        dataframe.iloc[:2],
        dataframe.iloc[2:],
    ]

    result = analyzer.analyze_chunks(
        chunks,
        profile,
        method=method,
    )

    assert result.matrix["first"]["constant"] is None
    assert result.matrix["constant"]["first"] is None
    assert result.matrix["constant"]["constant"] is None


# --------------------------------------------------
# Empty chunks
# --------------------------------------------------


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_analyze_chunks_with_empty_chunk(analyzer, dataframe, dataset_profile, method):
    chunks = [
        dataframe.iloc[:0],
        dataframe.iloc[:3],
        dataframe.iloc[3:],
    ]

    result = analyzer.analyze_chunks(
        chunks,
        dataset_profile,
        method=method,
    )

    assert result.rows_analyzed == len(dataframe)


def test_analyze_chunks_empty_iterator(
    analyzer,
    dataset_profile,
):
    with pytest.raises(ValueError, match="No chunks"):
        analyzer.analyze_chunks(
            iter([]),
            dataset_profile,
        )


# --------------------------------------------------
# Validation
# --------------------------------------------------


def test_analyze_chunks_invalid_method(
    analyzer,
    dataframe,
    dataset_profile,
):
    with pytest.raises(ValueError, match="method"):
        analyzer.analyze_chunks(
            [dataframe],
            dataset_profile,
            method="kendall",
        )


def test_analyze_chunks_invalid_chunk_type(
    analyzer,
    dataset_profile,
):
    with pytest.raises(TypeError, match="DataFrame"):
        analyzer.analyze_chunks(
            [123],
            dataset_profile,
        )


def test_analyze_chunks_missing_column(
    analyzer,
    dataset_profile,
):
    chunk = pd.DataFrame(
        {
            "age": [20, 30],
        }
    )

    with pytest.raises(ValueError, match="missing numerical columns"):
        analyzer.analyze_chunks(
            [chunk],
            dataset_profile,
        )


def test_analyze_chunks_invalid_profile(analyzer, dataframe):
    with pytest.raises(TypeError, match="DatasetProfile"):
        analyzer.analyze_chunks(
            [dataframe],
            {},
        )


def test_analyze_chunks_no_numerical_columns(analyzer):
    dataframe = pd.DataFrame(
        {
            "name": ["Alice", "Bob"],
        }
    )

    profile = DatasetProfile(
        dataset_id="test-dataset",
        columns=[
            ColumnProfile(
                name="name",
                data_type="object",
                inferred_type="categorical",
            )
        ],
    )

    with pytest.raises(ValueError, match="no numerical columns"):
        analyzer.analyze_chunks(
            [dataframe],
            profile,
        )


# --------------------------------------------------
# DataFrame immutability
# --------------------------------------------------


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_analyze_chunks_does_not_modify_dataframe(
    analyzer,
    dataframe,
    dataset_profile,
    method,
):
    original = dataframe.copy(deep=True)

    analyzer.analyze_chunks(
        [dataframe],
        dataset_profile,
        method=method,
    )

    pd.testing.assert_frame_equal(dataframe, original)
