import numpy as np
import pandas as pd
import pytest

from backend.core.eda.analyzers.relationship_analyzer import (
    RelationshipAnalyzer,
)
from backend.core.profiling.models import (
    ColumnProfile,
    DatasetProfile,
)


@pytest.fixture
def analyzer():
    return RelationshipAnalyzer()


def create_profile(name, inferred_type):
    return ColumnProfile(
        name=name,
        data_type=inferred_type,
        inferred_type=inferred_type,
        total_values=6,
    )


def create_dataset_profile():
    return DatasetProfile(
        dataset_id="dataset-1",
        total_rows=6,
        total_columns=4,
        columns=[
            create_profile("age", "numerical"),
            create_profile("salary", "numerical"),
            create_profile("department", "categorical"),
            create_profile("gender", "categorical"),
        ],
    )


@pytest.fixture
def profile():
    return create_dataset_profile()


@pytest.fixture
def dataframe():
    return pd.DataFrame(
        {
            "age": [20, 25, 30, 35, 40, 45],
            "salary": [20000, 25000, 30000, 35000, 40000, 45000],
            "department": ["IT", "IT", "HR", "HR", "Sales", "Sales"],
            "gender": ["M", "F", "M", "F", "M", "F"],
        }
    )


@pytest.fixture
def chunks(dataframe):
    return [
        dataframe.iloc[:2].copy(),
        dataframe.iloc[2:4].copy(),
        dataframe.iloc[4:].copy(),
    ]


# ---------------------------------------------------------
# Existing in-memory tests
# ---------------------------------------------------------


def test_analyze_numerical_numerical(
    analyzer,
    dataframe,
    profile,
):
    result = analyzer.analyze(
        dataframe,
        profile,
        "age",
        "salary",
    )

    assert result.relationship_type == "numerical_numerical"
    assert result.method == "pearson"
    assert result.rows_analyzed == 6
    assert result.results["correlation"] == pytest.approx(1.0)


def test_analyze_spearman(
    analyzer,
    dataframe,
    profile,
):
    result = analyzer.analyze(
        dataframe,
        profile,
        "age",
        "salary",
        method="spearman",
    )

    assert result.results["correlation"] == pytest.approx(1.0)


def test_analyze_numerical_categorical(
    analyzer,
    dataframe,
    profile,
):
    result = analyzer.analyze(
        dataframe,
        profile,
        "age",
        "department",
    )

    assert result.relationship_type == "numerical_categorical"
    assert result.rows_analyzed == 6
    assert len(result.results["groups"]) == 3


def test_analyze_categorical_categorical(
    analyzer,
    dataframe,
    profile,
):
    result = analyzer.analyze(
        dataframe,
        profile,
        "department",
        "gender",
    )

    assert result.relationship_type == "categorical_categorical"
    assert result.rows_analyzed == 6
    assert result.results["frequency_table"]


# ---------------------------------------------------------
# Chunked numerical-numerical tests
# ---------------------------------------------------------


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_analyze_chunks_numerical_numerical(
    analyzer,
    chunks,
    profile,
    method,
):
    result = analyzer.analyze_chunks(
        iter(chunks),
        profile,
        "age",
        "salary",
        method=method,
    )

    assert result.relationship_type == "numerical_numerical"
    assert result.method == method
    assert result.rows_analyzed == 6
    assert result.results["correlation"] == pytest.approx(1.0)


def test_analyze_chunks_pearson_matches_in_memory(
    analyzer,
    dataframe,
    chunks,
    profile,
):
    expected = analyzer.analyze(
        dataframe,
        profile,
        "age",
        "salary",
        method="pearson",
    )

    actual = analyzer.analyze_chunks(
        iter(chunks),
        profile,
        "age",
        "salary",
        method="pearson",
    )

    assert actual.results["correlation"] == pytest.approx(
        expected.results["correlation"]
    )

    assert actual.rows_analyzed == expected.rows_analyzed


def test_analyze_chunks_spearman_matches_in_memory(
    analyzer,
    dataframe,
    chunks,
    profile,
):
    expected = analyzer.analyze(
        dataframe,
        profile,
        "age",
        "salary",
        method="spearman",
    )

    actual = analyzer.analyze_chunks(
        iter(chunks),
        profile,
        "age",
        "salary",
        method="spearman",
    )

    assert actual.results["correlation"] == pytest.approx(
        expected.results["correlation"]
    )


def test_analyze_chunks_spearman_with_ties(
    analyzer,
    profile,
):
    dataframe = pd.DataFrame(
        {
            "age": [10, 10, 20, 20, 30, 30],
            "salary": [100, 100, 200, 200, 300, 300],
        }
    )

    chunks = [
        dataframe.iloc[:3],
        dataframe.iloc[3:],
    ]

    result = analyzer.analyze_chunks(
        iter(chunks),
        profile,
        "age",
        "salary",
        method="spearman",
    )

    assert result.results["correlation"] == pytest.approx(1.0)


def test_analyze_chunks_negative_correlation(
    analyzer,
    profile,
):
    dataframe = pd.DataFrame(
        {
            "age": [10, 20, 30, 40],
            "salary": [400, 300, 200, 100],
        }
    )

    result = analyzer.analyze_chunks(
        [dataframe.iloc[:2], dataframe.iloc[2:]],
        profile,
        "age",
        "salary",
    )

    assert result.results["correlation"] == pytest.approx(-1.0)


def test_analyze_chunks_constant_column(
    analyzer,
    profile,
):
    dataframe = pd.DataFrame(
        {
            "age": [10, 10, 10, 10],
            "salary": [100, 200, 300, 400],
        }
    )

    result = analyzer.analyze_chunks(
        [dataframe],
        profile,
        "age",
        "salary",
    )

    assert result.results["correlation"] is None


def test_analyze_chunks_missing_and_infinite_values(
    analyzer,
    profile,
):
    dataframe = pd.DataFrame(
        {
            "age": [10, 20, np.nan, 40, np.inf],
            "salary": [100, np.nan, 300, 400, 500],
        }
    )

    result = analyzer.analyze_chunks(
        [dataframe.iloc[:2], dataframe.iloc[2:]],
        profile,
        "age",
        "salary",
    )

    assert result.rows_analyzed == 2
    assert result.results["correlation"] == pytest.approx(1.0)


def test_analyze_chunks_numerical_empty_iterator(
    analyzer,
    profile,
):
    result = analyzer.analyze_chunks(
        iter([]),
        profile,
        "age",
        "salary",
    )

    assert result.rows_analyzed == 0
    assert result.results["correlation"] is None


def test_analyze_chunks_numerical_empty_chunks(
    analyzer,
    profile,
):
    result = analyzer.analyze_chunks(
        [pd.DataFrame(columns=["age", "salary"])],
        profile,
        "age",
        "salary",
    )

    assert result.rows_analyzed == 0
    assert result.results["correlation"] is None


# ---------------------------------------------------------
# Chunked numerical-categorical tests
# ---------------------------------------------------------


def test_analyze_chunks_numerical_categorical(
    analyzer,
    chunks,
    profile,
):
    result = analyzer.analyze_chunks(
        iter(chunks),
        profile,
        "age",
        "department",
    )

    assert result.relationship_type == "numerical_categorical"
    assert result.rows_analyzed == 6

    groups = {group["category"]: group for group in result.results["groups"]}

    assert set(groups) == {"IT", "HR", "Sales"}

    assert groups["IT"]["count"] == 2
    assert groups["IT"]["mean"] == pytest.approx(22.5)
    assert groups["IT"]["median"] == pytest.approx(22.5)
    assert groups["IT"]["std"] == pytest.approx(np.std([20, 25], ddof=1))


def test_analyze_chunks_numerical_categorical_reversed_columns(
    analyzer,
    chunks,
    profile,
):
    result = analyzer.analyze_chunks(
        iter(chunks),
        profile,
        "department",
        "age",
    )

    assert result.columns == ["age", "department"]
    assert result.relationship_type == "numerical_categorical"


def test_analyze_chunks_numerical_categorical_missing_values(
    analyzer,
    profile,
):
    dataframe = pd.DataFrame(
        {
            "age": [20, 30, np.nan, 40, np.inf],
            "department": ["IT", "IT", "HR", "HR", "Sales"],
        }
    )

    result = analyzer.analyze_chunks(
        [dataframe.iloc[:2], dataframe.iloc[2:]],
        profile,
        "age",
        "department",
    )

    assert result.rows_analyzed == 3

    groups = {group["category"]: group for group in result.results["groups"]}

    assert groups["IT"]["count"] == 2
    assert groups["HR"]["count"] == 1


def test_analyze_chunks_numerical_categorical_single_value_group(
    analyzer,
    profile,
):
    dataframe = pd.DataFrame(
        {
            "age": [20, 30],
            "department": ["IT", "HR"],
        }
    )

    result = analyzer.analyze_chunks(
        [dataframe],
        profile,
        "age",
        "department",
    )

    groups = {group["category"]: group for group in result.results["groups"]}

    assert groups["IT"]["std"] is None
    assert groups["HR"]["std"] is None


def test_analyze_chunks_numerical_categorical_empty_iterator(
    analyzer,
    profile,
):
    result = analyzer.analyze_chunks(
        iter([]),
        profile,
        "age",
        "department",
    )

    assert result.rows_analyzed == 0
    assert result.results["groups"] == []


# ---------------------------------------------------------
# Chunked categorical-categorical tests
# ---------------------------------------------------------


def test_analyze_chunks_categorical_categorical(
    analyzer,
    chunks,
    profile,
):
    result = analyzer.analyze_chunks(
        iter(chunks),
        profile,
        "department",
        "gender",
    )

    assert result.relationship_type == "categorical_categorical"
    assert result.rows_analyzed == 6

    frequency = result.results["frequency_table"]
    percentages = result.results["percentage_table"]

    assert frequency["M"]["IT"] == 1
    assert frequency["F"]["IT"] == 1

    assert percentages["M"]["IT"] == pytest.approx(50.0)
    assert percentages["F"]["IT"] == pytest.approx(50.0)


def test_analyze_chunks_categorical_matches_in_memory(
    analyzer,
    dataframe,
    chunks,
    profile,
):
    expected = analyzer.analyze(
        dataframe,
        profile,
        "department",
        "gender",
    )

    actual = analyzer.analyze_chunks(
        iter(chunks),
        profile,
        "department",
        "gender",
    )

    assert actual.results["frequency_table"] == expected.results["frequency_table"]

    assert actual.results["percentage_table"] == expected.results["percentage_table"]


def test_analyze_chunks_categorical_missing_values(
    analyzer,
    profile,
):
    dataframe = pd.DataFrame(
        {
            "department": ["IT", "IT", None, "HR"],
            "gender": ["M", None, "F", "F"],
        }
    )

    result = analyzer.analyze_chunks(
        [dataframe.iloc[:2], dataframe.iloc[2:]],
        profile,
        "department",
        "gender",
    )

    assert result.rows_analyzed == 2


def test_analyze_chunks_categorical_empty_iterator(
    analyzer,
    profile,
):
    result = analyzer.analyze_chunks(
        iter([]),
        profile,
        "department",
        "gender",
    )

    assert result.rows_analyzed == 0
    assert result.results["frequency_table"] == {}
    assert result.results["percentage_table"] == {}


# ---------------------------------------------------------
# Validation tests
# ---------------------------------------------------------


def test_analyze_chunks_invalid_profile(analyzer):
    with pytest.raises(TypeError):
        analyzer.analyze_chunks(
            [],
            None,
            "age",
            "salary",
        )


def test_analyze_chunks_invalid_method(
    analyzer,
    profile,
):
    with pytest.raises(ValueError):
        analyzer.analyze_chunks(
            [],
            profile,
            "age",
            "salary",
            method="kendall",
        )


@pytest.mark.parametrize(
    "column1,column2",
    [
        ("unknown", "salary"),
        ("age", "unknown"),
    ],
)
def test_analyze_chunks_missing_column_profile(
    analyzer,
    profile,
    column1,
    column2,
):
    with pytest.raises(ValueError):
        analyzer.analyze_chunks(
            [],
            profile,
            column1,
            column2,
        )


def test_analyze_chunks_same_columns(
    analyzer,
    profile,
):
    with pytest.raises(ValueError):
        analyzer.analyze_chunks(
            [],
            profile,
            "age",
            "age",
        )


def test_analyze_chunks_invalid_chunk_type(
    analyzer,
    profile,
):
    with pytest.raises(TypeError):
        analyzer.analyze_chunks(
            [pd.DataFrame({"age": [1], "salary": [2]}), "invalid"],
            profile,
            "age",
            "salary",
        )


def test_analyze_chunks_missing_column_in_chunk(
    analyzer,
    profile,
):
    with pytest.raises(ValueError):
        analyzer.analyze_chunks(
            [pd.DataFrame({"age": [1]})],
            profile,
            "age",
            "salary",
        )


def test_analyze_chunks_dataframe_instead_of_iterator(
    analyzer,
    dataframe,
    profile,
):
    with pytest.raises(TypeError):
        analyzer.analyze_chunks(
            dataframe,
            profile,
            "age",
            "salary",
        )


def test_analyze_chunks_does_not_mutate_input(
    analyzer,
    chunks,
    profile,
):
    original = [chunk.copy(deep=True) for chunk in chunks]

    analyzer.analyze_chunks(
        iter(chunks),
        profile,
        "age",
        "salary",
    )

    for actual, expected in zip(chunks, original):
        pd.testing.assert_frame_equal(actual, expected)


# ---------------------------------------------------------
# In-memory validation tests
# ---------------------------------------------------------


def test_analyze_invalid_dataframe(
    analyzer,
    profile,
):
    with pytest.raises(TypeError):
        analyzer.analyze(
            None,
            profile,
            "age",
            "salary",
        )


def test_analyze_invalid_method(
    analyzer,
    dataframe,
    profile,
):
    with pytest.raises(ValueError):
        analyzer.analyze(
            dataframe,
            profile,
            "age",
            "salary",
            method="kendall",
        )


def test_analyze_same_columns(
    analyzer,
    dataframe,
    profile,
):
    with pytest.raises(ValueError):
        analyzer.analyze(
            dataframe,
            profile,
            "age",
            "age",
        )


def test_analyze_missing_column(
    analyzer,
    dataframe,
    profile,
):
    with pytest.raises(ValueError):
        analyzer.analyze(
            dataframe,
            profile,
            "unknown",
            "salary",
        )


# ---------------------------------------------------------
# Correlation strength tests
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        (0.1, "weak"),
        (-0.2, "weak"),
        (0.5, "moderate"),
        (-0.6, "moderate"),
        (0.9, "strong"),
        (-1.0, "strong"),
    ],
)
def test_correlation_strength(
    analyzer,
    value,
    expected,
):
    assert analyzer._correlation_strength(value) == expected
