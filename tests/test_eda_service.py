from unittest.mock import MagicMock

import pandas as pd
import pytest

from backend.core.eda.service import EDAService
from backend.core.eda.models import (
    CorrelationResult,
    DistributionResult,
    RelationshipResult,
)
from backend.core.profiling.models import (
    ColumnProfile,
    DatasetProfile,
)


@pytest.fixture
def dataframe():
    return pd.DataFrame(
        {
            "age": [20, 25, 30, 35, 40],
            "salary": [20000, 25000, 30000, 35000, 40000],
            "department": ["IT", "HR", "IT", "Sales", "HR"],
            "active": [True, False, True, True, False],
        }
    )


@pytest.fixture
def profile():
    return DatasetProfile(
        dataset_id="dataset_1",
        total_rows=5,
        total_columns=4,
        columns=[
            ColumnProfile(
                name="age",
                data_type="int64",
                inferred_type="numerical",
            ),
            ColumnProfile(
                name="salary",
                data_type="int64",
                inferred_type="numerical",
            ),
            ColumnProfile(
                name="department",
                data_type="object",
                inferred_type="categorical",
            ),
            ColumnProfile(
                name="active",
                data_type="bool",
                inferred_type="boolean",
            ),
        ],
    )


@pytest.fixture
def analyzers():
    correlation = MagicMock()
    distribution = MagicMock()
    relationship = MagicMock()

    correlation.analyze.return_value = CorrelationResult(
        columns=["age", "salary"],
        method="pearson",
        rows_analyzed=5,
    )

    correlation.analyze_chunks.return_value = CorrelationResult(
        columns=["age", "salary"],
        method="pearson",
        rows_analyzed=5,
    )

    distribution.analyze.side_effect = (
        lambda dataframe, dataset_profile, column_name, bins: DistributionResult(
            column_name=column_name,
            distribution_type=next(
                column.inferred_type
                for column in dataset_profile.columns
                if column.name == column_name
            ),
            total_values=5,
            rows_analyzed=5,
        )
    )

    distribution.analyze_chunks.side_effect = (
        lambda chunks, dataset_profile, column_name, bins: DistributionResult(
            column_name=column_name,
            distribution_type=next(
                column.inferred_type
                for column in dataset_profile.columns
                if column.name == column_name
            ),
            total_values=5,
            rows_analyzed=5,
        )
    )

    relationship.analyze.return_value = RelationshipResult(
        columns=["age", "salary"],
        relationship_type="numerical_numerical",
        method="pearson",
        rows_analyzed=5,
    )

    relationship.analyze_chunks.return_value = RelationshipResult(
        columns=["age", "salary"],
        relationship_type="numerical_numerical",
        method="pearson",
        rows_analyzed=5,
    )

    return correlation, distribution, relationship


@pytest.fixture
def service(analyzers):
    return EDAService(
        correlation_analyzer=analyzers[0],
        distribution_analyzer=analyzers[1],
        relationship_analyzer=analyzers[2],
    )


# ---------------------------------------------------------
# IN-MEMORY ANALYSIS
# ---------------------------------------------------------


def test_analyze_returns_eda_result(service, dataframe, profile):
    result = service.analyze(
        dataframe=dataframe,
        dataset_profile=profile,
        version_id="v1",
    )

    assert result.dataset_id == "dataset_1"
    assert result.version_id == "v1"
    assert result.processing_mode == "in_memory"
    assert result.rows_analyzed == 5
    assert result.correlation is not None


def test_analyze_runs_correlation(service, analyzers, dataframe, profile):
    service.analyze(dataframe, profile, "v1")

    analyzers[0].analyze.assert_called_once_with(
        dataframe=dataframe,
        dataset_profile=profile,
        method="pearson",
    )


def test_analyze_runs_all_distribution_columns(
    service,
    analyzers,
    dataframe,
    profile,
):
    result = service.analyze(dataframe, profile, "v1")

    assert len(result.distributions) == 4
    assert analyzers[1].analyze.call_count == 4


def test_analyze_runs_all_relationship_pairs(
    service,
    analyzers,
    dataframe,
    profile,
):
    result = service.analyze(dataframe, profile, "v1")

    # Four eligible columns produce six unique pairs.
    assert len(result.relationships) == 6
    assert analyzers[2].analyze.call_count == 6


def test_analyze_uses_spearman(service, analyzers, dataframe, profile):
    service.analyze(
        dataframe,
        profile,
        "v1",
        method="spearman",
    )

    assert analyzers[0].analyze.call_args.kwargs["method"] == "spearman"


def test_analyze_uses_custom_bins(service, analyzers, dataframe, profile):
    service.analyze(
        dataframe,
        profile,
        "v1",
        bins=20,
    )

    for call in analyzers[1].analyze.call_args_list:
        assert call.kwargs["bins"] == 20


def test_analyze_selected_distribution_columns(
    service,
    dataframe,
    profile,
):
    result = service.analyze(
        dataframe,
        profile,
        "v1",
        distribution_columns=["age", "department"],
    )

    assert [item.column_name for item in result.distributions] == [
        "age",
        "department",
    ]


def test_analyze_selected_relationship_pairs(
    service,
    dataframe,
    profile,
):
    result = service.analyze(
        dataframe,
        profile,
        "v1",
        relationship_pairs=[("age", "salary")],
    )

    assert len(result.relationships) == 1
    assert result.relationships[0].columns == ["age", "salary"]


def test_analyze_respects_relationship_pair_limit(
    service,
    dataframe,
    profile,
):
    result = service.analyze(
        dataframe,
        profile,
        "v1",
        max_relationship_pairs=2,
    )

    assert len(result.relationships) == 2
    assert result.metadata["relationship_pairs_truncated"] is True


def test_analyze_metadata(service, dataframe, profile):
    result = service.analyze(
        dataframe,
        profile,
        "v1",
        method="spearman",
        bins=15,
    )

    assert result.metadata["correlation_method"] == "spearman"
    assert result.metadata["histogram_bins"] == 15
    assert result.metadata["relationship_pair_count"] == 6


# ---------------------------------------------------------
# CHUNKED ANALYSIS
# ---------------------------------------------------------


def test_analyze_chunks_returns_eda_result(
    service,
    dataframe,
    profile,
):
    def chunks_factory():
        yield dataframe.iloc[:2]
        yield dataframe.iloc[2:]

    result = service.analyze_chunks(
        chunks_factory=chunks_factory,
        dataset_profile=profile,
        version_id="v1",
    )

    assert result.dataset_id == "dataset_1"
    assert result.version_id == "v1"
    assert result.processing_mode == "chunked"
    assert result.correlation is not None


def test_analyze_chunks_runs_correlation(
    service,
    analyzers,
    dataframe,
    profile,
):
    def chunks_factory():
        yield dataframe

    service.analyze_chunks(chunks_factory, profile, "v1")

    analyzers[0].analyze_chunks.assert_called_once()


def test_analyze_chunks_runs_all_distributions(
    service,
    analyzers,
    dataframe,
    profile,
):
    def chunks_factory():
        yield dataframe

    result = service.analyze_chunks(chunks_factory, profile, "v1")

    assert len(result.distributions) == 4
    assert analyzers[1].analyze_chunks.call_count == 4


def test_analyze_chunks_runs_all_relationships(
    service,
    analyzers,
    dataframe,
    profile,
):
    def chunks_factory():
        yield dataframe

    result = service.analyze_chunks(chunks_factory, profile, "v1")

    assert len(result.relationships) == 6
    assert analyzers[2].analyze_chunks.call_count == 6


def test_analyze_chunks_uses_fresh_iterators(
    service,
    dataframe,
    profile,
):
    calls = []

    def chunks_factory():
        calls.append(True)
        return iter([dataframe])

    service.analyze_chunks(
        chunks_factory=chunks_factory,
        dataset_profile=profile,
        version_id="v1",
    )

    # 1 correlation + 4 distributions + 6 relationships.
    assert len(calls) == 11


def test_analyze_chunks_uses_spearman(
    service,
    analyzers,
    dataframe,
    profile,
):
    def chunks_factory():
        yield dataframe

    service.analyze_chunks(
        chunks_factory,
        profile,
        "v1",
        method="spearman",
    )

    assert analyzers[0].analyze_chunks.call_args.kwargs["method"] == "spearman"


def test_analyze_chunks_selected_columns(
    service,
    dataframe,
    profile,
):
    def chunks_factory():
        yield dataframe

    result = service.analyze_chunks(
        chunks_factory,
        profile,
        "v1",
        distribution_columns=["age"],
        relationship_pairs=[("age", "salary")],
    )

    assert len(result.distributions) == 1
    assert len(result.relationships) == 1


def test_analyze_chunks_pair_limit(
    service,
    dataframe,
    profile,
):
    def chunks_factory():
        yield dataframe

    result = service.analyze_chunks(
        chunks_factory,
        profile,
        "v1",
        max_relationship_pairs=2,
    )

    assert len(result.relationships) == 2
    assert result.metadata["relationship_pairs_truncated"] is True


def test_analyze_chunks_metadata(
    service,
    dataframe,
    profile,
):
    def chunks_factory():
        yield dataframe

    result = service.analyze_chunks(
        chunks_factory,
        profile,
        "v1",
        method="spearman",
        bins=15,
    )

    assert result.metadata["correlation_method"] == "spearman"
    assert result.metadata["histogram_bins"] == 15
    assert result.metadata["relationship_pair_count"] == 6


# ---------------------------------------------------------
# INPUT VALIDATION
# ---------------------------------------------------------


def test_analyze_rejects_none_dataframe(service, profile):
    with pytest.raises(TypeError):
        service.analyze(None, profile, "v1")


def test_analyze_rejects_invalid_profile(service, dataframe):
    with pytest.raises(TypeError):
        service.analyze(dataframe, None, "v1")


def test_analyze_rejects_invalid_version_id(service, dataframe, profile):
    with pytest.raises(ValueError):
        service.analyze(dataframe, profile, "")


@pytest.mark.parametrize("method", ["invalid", "kendall", ""])
def test_analyze_rejects_invalid_method(
    service,
    dataframe,
    profile,
    method,
):
    with pytest.raises(ValueError):
        service.analyze(dataframe, profile, "v1", method=method)


@pytest.mark.parametrize("bins", [0, -1, 1.5, True])
def test_analyze_rejects_invalid_bins(
    service,
    dataframe,
    profile,
    bins,
):
    with pytest.raises(ValueError):
        service.analyze(dataframe, profile, "v1", bins=bins)


def test_analyze_rejects_duplicate_dataframe_columns(service, profile):
    dataframe = pd.DataFrame([[1, 2]], columns=["age", "age"])

    with pytest.raises(ValueError):
        service.analyze(dataframe, profile, "v1")


def test_analyze_rejects_unknown_distribution_column(
    service,
    dataframe,
    profile,
):
    with pytest.raises(ValueError):
        service.analyze(
            dataframe,
            profile,
            "v1",
            distribution_columns=["unknown"],
        )


def test_analyze_rejects_duplicate_distribution_columns(
    service,
    dataframe,
    profile,
):
    with pytest.raises(ValueError):
        service.analyze(
            dataframe,
            profile,
            "v1",
            distribution_columns=["age", "age"],
        )


def test_analyze_rejects_same_relationship_column(
    service,
    dataframe,
    profile,
):
    with pytest.raises(ValueError):
        service.analyze(
            dataframe,
            profile,
            "v1",
            relationship_pairs=[("age", "age")],
        )


def test_analyze_rejects_duplicate_relationship_pairs(
    service,
    dataframe,
    profile,
):
    with pytest.raises(ValueError):
        service.analyze(
            dataframe,
            profile,
            "v1",
            relationship_pairs=[
                ("age", "salary"),
                ("salary", "age"),
            ],
        )


def test_analyze_rejects_too_many_explicit_pairs(
    service,
    dataframe,
    profile,
):
    with pytest.raises(ValueError):
        service.analyze(
            dataframe,
            profile,
            "v1",
            relationship_pairs=[
                ("age", "salary"),
                ("age", "department"),
            ],
            max_relationship_pairs=1,
        )


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_analyze_rejects_invalid_pair_limit(
    service,
    dataframe,
    profile,
    limit,
):
    with pytest.raises(ValueError):
        service.analyze(
            dataframe,
            profile,
            "v1",
            max_relationship_pairs=limit,
        )


def test_analyze_chunks_rejects_non_callable_factory(
    service,
    profile,
):
    with pytest.raises(TypeError):
        service.analyze_chunks(
            chunks_factory=[],
            dataset_profile=profile,
            version_id="v1",
        )


def test_analyze_chunks_rejects_invalid_factory_result(
    service,
    profile,
):
    with pytest.raises(TypeError):
        service.analyze_chunks(
            chunks_factory=lambda: None,
            dataset_profile=profile,
            version_id="v1",
        )


def test_analyze_chunks_rejects_unknown_distribution_column(
    service,
    profile,
):
    with pytest.raises(ValueError):
        service.analyze_chunks(
            chunks_factory=lambda: iter([]),
            dataset_profile=profile,
            version_id="v1",
            distribution_columns=["unknown"],
        )


# ---------------------------------------------------------
# HELPER TESTS
# ---------------------------------------------------------


def test_get_distribution_columns(service, profile):
    columns = service._get_distribution_columns(profile)

    assert columns == [
        "age",
        "salary",
        "department",
        "active",
    ]


def test_get_relationship_pairs(service, profile):
    pairs, truncated = service._get_relationship_pairs(
        profile,
        max_pairs=100,
    )

    assert len(pairs) == 6
    assert truncated is False


def test_get_relationship_pairs_truncated(service, profile):
    pairs, truncated = service._get_relationship_pairs(
        profile,
        max_pairs=2,
    )

    assert len(pairs) == 2
    assert truncated is True


def test_empty_explicit_relationship_pairs(
    service,
    dataframe,
    profile,
):
    result = service.analyze(
        dataframe,
        profile,
        "v1",
        relationship_pairs=[],
    )

    assert result.relationships == []
    assert result.metadata["relationship_pair_count"] == 0
