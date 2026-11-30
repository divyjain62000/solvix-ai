"""Orchestrate exploratory data analysis."""

from collections.abc import Callable, Iterable
from itertools import combinations

import pandas as pd

from backend.core.eda.models import EDAResult
from backend.core.eda.analyzers.correlation_analyzer import (
    CorrelationAnalyzer,
)
from backend.core.eda.analyzers.distribution_analyzer import (
    DistributionAnalyzer,
)
from backend.core.eda.analyzers.relationship_analyzer import (
    RelationshipAnalyzer,
)
from backend.core.profiling.models import DatasetProfile


class EDAService:
    """Coordinate correlation, distribution, and relationship analysis."""

    DISTRIBUTION_TYPES = {
        "numerical",
        "categorical",
        "boolean",
        "datetime",
    }

    RELATIONSHIP_TYPES = {
        "numerical",
        "categorical",
        "boolean",
    }

    def __init__(
        self,
        correlation_analyzer: CorrelationAnalyzer | None = None,
        distribution_analyzer: DistributionAnalyzer | None = None,
        relationship_analyzer: RelationshipAnalyzer | None = None,
    ):
        self.correlation_analyzer = correlation_analyzer or CorrelationAnalyzer()
        self.distribution_analyzer = distribution_analyzer or DistributionAnalyzer()
        self.relationship_analyzer = relationship_analyzer or RelationshipAnalyzer()

    def analyze(
        self,
        dataframe: pd.DataFrame,
        dataset_profile: DatasetProfile,
        version_id: str,
        method: str = "pearson",
        bins: int = 10,
        distribution_columns: list[str] | None = None,
        relationship_pairs: list[tuple[str, str]] | None = None,
        max_relationship_pairs: int = 100,
    ) -> EDAResult:
        """Run complete EDA using an in-memory DataFrame."""

        self._validate_common_inputs(
            dataset_profile,
            version_id,
            method,
            bins,
            max_relationship_pairs,
        )

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame")

        if dataframe.columns.has_duplicates:
            raise ValueError("DataFrame columns must be unique")

        if distribution_columns is None:
            distribution_columns = self._get_distribution_columns(dataset_profile)

        self._validate_columns(
            distribution_columns,
            dataset_profile,
            dataframe.columns,
        )

        if relationship_pairs is None:
            relationship_pairs, truncated = self._get_relationship_pairs(
                dataset_profile,
                max_relationship_pairs,
            )
        else:
            truncated = False
            self._validate_relationship_pairs(
                relationship_pairs,
                dataset_profile,
                dataframe.columns,
            )

            if len(relationship_pairs) > max_relationship_pairs:
                raise ValueError(
                    "Number of relationship pairs exceeds " "max_relationship_pairs"
                )

        correlation_result = self.correlation_analyzer.analyze(
            dataframe=dataframe,
            dataset_profile=dataset_profile,
            method=method,
        )

        distribution_results = [
            self.distribution_analyzer.analyze(
                dataframe=dataframe,
                dataset_profile=dataset_profile,
                column_name=column,
                bins=bins,
            )
            for column in distribution_columns
        ]

        relationship_results = [
            self.relationship_analyzer.analyze(
                dataframe=dataframe,
                dataset_profile=dataset_profile,
                column1=column1,
                column2=column2,
                method=method,
            )
            for column1, column2 in relationship_pairs
        ]

        return EDAResult(
            dataset_id=dataset_profile.dataset_id,
            version_id=version_id,
            correlation=correlation_result,
            distributions=distribution_results,
            relationships=relationship_results,
            metadata={
                "correlation_method": method,
                "histogram_bins": bins,
                "distribution_columns": distribution_columns,
                "relationship_pair_count": len(relationship_pairs),
                "relationship_pairs_truncated": truncated,
            },
            rows_analyzed=dataset_profile.total_rows,
            processing_mode="in_memory",
        )

    def analyze_chunks(
        self,
        chunks_factory: Callable[[], Iterable[pd.DataFrame]],
        dataset_profile: DatasetProfile,
        version_id: str,
        method: str = "pearson",
        bins: int = 10,
        distribution_columns: list[str] | None = None,
        relationship_pairs: list[tuple[str, str]] | None = None,
        max_relationship_pairs: int = 100,
    ) -> EDAResult:
        """Run complete EDA using fresh chunk iterators."""

        self._validate_common_inputs(
            dataset_profile,
            version_id,
            method,
            bins,
            max_relationship_pairs,
        )

        if not callable(chunks_factory):
            raise TypeError("chunks_factory must be callable")

        if distribution_columns is None:
            distribution_columns = self._get_distribution_columns(dataset_profile)

        self._validate_columns(
            distribution_columns,
            dataset_profile,
        )

        if relationship_pairs is None:
            relationship_pairs, truncated = self._get_relationship_pairs(
                dataset_profile,
                max_relationship_pairs,
            )
        else:
            truncated = False
            self._validate_relationship_pairs(
                relationship_pairs,
                dataset_profile,
            )

            if len(relationship_pairs) > max_relationship_pairs:
                raise ValueError(
                    "Number of relationship pairs exceeds " "max_relationship_pairs"
                )

        correlation_result = self.correlation_analyzer.analyze_chunks(
            chunks=self._get_fresh_chunks(chunks_factory),
            dataset_profile=dataset_profile,
            method=method,
        )

        distribution_results = [
            self.distribution_analyzer.analyze_chunks(
                chunks=self._get_fresh_chunks(chunks_factory),
                dataset_profile=dataset_profile,
                column_name=column,
                bins=bins,
            )
            for column in distribution_columns
        ]

        relationship_results = [
            self.relationship_analyzer.analyze_chunks(
                chunks=self._get_fresh_chunks(chunks_factory),
                dataset_profile=dataset_profile,
                column1=column1,
                column2=column2,
                method=method,
            )
            for column1, column2 in relationship_pairs
        ]

        return EDAResult(
            dataset_id=dataset_profile.dataset_id,
            version_id=version_id,
            correlation=correlation_result,
            distributions=distribution_results,
            relationships=relationship_results,
            metadata={
                "correlation_method": method,
                "histogram_bins": bins,
                "distribution_columns": distribution_columns,
                "relationship_pair_count": len(relationship_pairs),
                "relationship_pairs_truncated": truncated,
            },
            rows_analyzed=dataset_profile.total_rows,
            processing_mode="chunked",
        )

    @staticmethod
    def _validate_common_inputs(
        dataset_profile: DatasetProfile,
        version_id: str,
        method: str,
        bins: int,
        max_relationship_pairs: int,
    ) -> None:
        if not isinstance(dataset_profile, DatasetProfile):
            raise TypeError("dataset_profile must be a DatasetProfile")

        if not isinstance(version_id, str) or not version_id.strip():
            raise ValueError("version_id is required")

        if method not in {"pearson", "spearman"}:
            raise ValueError("method must be pearson or spearman")

        if not isinstance(bins, int) or isinstance(bins, bool) or bins <= 0:
            raise ValueError("bins must be a positive integer")

        if (
            not isinstance(max_relationship_pairs, int)
            or isinstance(max_relationship_pairs, bool)
            or max_relationship_pairs <= 0
        ):
            raise ValueError("max_relationship_pairs must be a positive integer")

    def _get_distribution_columns(
        self,
        dataset_profile: DatasetProfile,
    ) -> list[str]:
        """Return columns supported by DistributionAnalyzer."""

        return [
            column.name
            for column in dataset_profile.columns
            if column.inferred_type in self.DISTRIBUTION_TYPES
        ]

    def _get_relationship_pairs(
        self,
        dataset_profile: DatasetProfile,
        max_pairs: int,
    ) -> tuple[list[tuple[str, str]], bool]:
        """Generate eligible column pairs within the configured limit."""

        columns = [
            column.name
            for column in dataset_profile.columns
            if column.inferred_type in self.RELATIONSHIP_TYPES
        ]

        all_pairs = list(combinations(columns, 2))
        truncated = len(all_pairs) > max_pairs

        return all_pairs[:max_pairs], truncated

    @staticmethod
    def _validate_columns(
        columns: list[str],
        dataset_profile: DatasetProfile,
        dataframe_columns=None,
    ) -> None:
        if not isinstance(columns, list):
            raise TypeError("distribution_columns must be a list")

        profile_columns = {column.name: column for column in dataset_profile.columns}

        if len(set(columns)) != len(columns):
            raise ValueError("Distribution columns must be unique")

        for name in columns:
            if name not in profile_columns:
                raise ValueError(f"Column '{name}' is not present in DatasetProfile")

            if profile_columns[name].inferred_type not in EDAService.DISTRIBUTION_TYPES:
                raise ValueError(f"Unsupported distribution type for column '{name}'")

            if dataframe_columns is not None and name not in dataframe_columns:
                raise ValueError(f"Column '{name}' is missing from dataframe")

    def _validate_relationship_pairs(
        self,
        pairs: list[tuple[str, str]],
        dataset_profile: DatasetProfile,
        dataframe_columns=None,
    ) -> None:
        if not isinstance(pairs, list):
            raise TypeError("relationship_pairs must be a list")

        profile_columns = {column.name: column for column in dataset_profile.columns}

        seen = set()

        for pair in pairs:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(
                    "Each relationship pair must contain exactly two columns"
                )

            column1, column2 = pair

            if column1 == column2:
                raise ValueError("Relationship columns must be different")

            if column1 not in profile_columns:
                raise ValueError(f"Column '{column1}' is not present in DatasetProfile")

            if column2 not in profile_columns:
                raise ValueError(f"Column '{column2}' is not present in DatasetProfile")

            if (
                profile_columns[column1].inferred_type not in self.RELATIONSHIP_TYPES
                or profile_columns[column2].inferred_type not in self.RELATIONSHIP_TYPES
            ):
                raise ValueError("Unsupported column types for relationship analysis")

            if dataframe_columns is not None:
                if column1 not in dataframe_columns or column2 not in dataframe_columns:
                    raise ValueError("Relationship column is missing from dataframe")

            pair_key = frozenset(pair)

            if pair_key in seen:
                raise ValueError("Duplicate relationship pair")

            seen.add(pair_key)

    @staticmethod
    def _get_fresh_chunks(
        chunks_factory: Callable[[], Iterable[pd.DataFrame]],
    ) -> Iterable[pd.DataFrame]:
        """Request a new chunk iterator for each analyzer call."""

        chunks = chunks_factory()

        if chunks is None or not isinstance(chunks, Iterable):
            raise TypeError("chunks_factory must return an iterable of DataFrames")

        return chunks
