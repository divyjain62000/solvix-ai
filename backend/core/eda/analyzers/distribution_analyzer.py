"""Analyze the distribution of individual dataset columns."""

from collections import Counter
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from backend.core.eda.models import DistributionResult
from backend.core.profiling.models import DatasetProfile


class DistributionAnalyzer:
    """Analyze numerical, categorical, datetime, and boolean distributions."""

    SUPPORTED_TYPES = {
        "numerical",
        "categorical",
        "datetime",
        "boolean",
    }

    def analyze(
        self,
        dataframe: pd.DataFrame,
        dataset_profile: DatasetProfile,
        column_name: str,
        bins: int = 10,
    ) -> DistributionResult:
        """Analyze the distribution of a selected column."""

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        if not isinstance(dataset_profile, DatasetProfile):
            raise TypeError("dataset_profile must be a DatasetProfile")

        if not isinstance(column_name, str) or not column_name.strip():
            raise ValueError("column_name must be a non-empty string")

        if column_name not in dataframe.columns:
            raise ValueError(f"Column not found: {column_name}")

        if not isinstance(bins, int) or isinstance(bins, bool) or bins <= 0:
            raise ValueError("bins must be a positive integer")

        column_profile = self._get_column_profile(
            dataset_profile,
            column_name,
        )

        distribution_type = column_profile.inferred_type

        if distribution_type not in self.SUPPORTED_TYPES:
            raise ValueError(f"Unsupported distribution type: {distribution_type}")

        series = dataframe[column_name]
        valid_values = series.dropna()

        total_values = column_profile.total_values
        missing_values = column_profile.missing_values

        statistics: dict[str, Any] = {}

        bin_edges: list[float] = []
        frequencies: list[int] = []

        categories: list[Any] = []
        category_frequencies: list[int] = []

        # Numerical distribution.
        if distribution_type == "numerical":
            statistics = dict(column_profile.numeric_statistics)

            numeric_values = pd.to_numeric(
                valid_values,
                errors="coerce",
            )

            numeric_values = numeric_values.replace(
                [np.inf, -np.inf],
                np.nan,
            ).dropna()

            if not numeric_values.empty:
                counts, edges = pd.cut(
                    numeric_values,
                    bins=bins,
                    retbins=True,
                    include_lowest=True,
                )

                frequencies = counts.value_counts(sort=False).astype(int).tolist()

                bin_edges = [float(edge) for edge in edges]

        # Categorical and boolean distributions.
        elif distribution_type in {"categorical", "boolean"}:
            statistics = dict(column_profile.categorical_statistics)

            profile_counts = statistics.get("value_counts", {})
            profile_unique = statistics.get("unique", 0)

            if profile_counts and profile_unique <= len(profile_counts):
                value_counts = pd.Series(profile_counts)
            else:
                value_counts = valid_values.value_counts(
                    dropna=True,
                    sort=True,
                )

            categories = value_counts.index.tolist()

            category_frequencies = [int(value) for value in value_counts.tolist()]

        # Datetime distribution.
        elif distribution_type == "datetime":
            datetime_values = pd.to_datetime(
                valid_values,
                errors="coerce",
            ).dropna()

            if not datetime_values.empty:
                minimum = datetime_values.min()
                maximum = datetime_values.max()

                statistics = {
                    "minimum": str(minimum),
                    "maximum": str(maximum),
                    "range": str(maximum - minimum),
                }

                monthly_counts = (
                    datetime_values.dt.to_period("M").value_counts().sort_index()
                )

                categories = [str(period) for period in monthly_counts.index]

                category_frequencies = [int(value) for value in monthly_counts.tolist()]

        return DistributionResult(
            column_name=column_name,
            distribution_type=distribution_type,
            total_values=total_values,
            missing_values=missing_values,
            bin_edges=bin_edges,
            frequencies=frequencies,
            categories=categories,
            category_frequencies=category_frequencies,
            statistics=statistics,
            rows_analyzed=len(dataframe),
        )

    def analyze_chunks(
        self,
        chunks: Iterable[pd.DataFrame],
        dataset_profile: DatasetProfile,
        column_name: str,
        bins: int = 10,
    ) -> DistributionResult:
        """Analyze a selected column without loading all chunks into memory."""

        if not isinstance(dataset_profile, DatasetProfile):
            raise TypeError("dataset_profile must be a DatasetProfile")

        if not isinstance(column_name, str) or not column_name.strip():
            raise ValueError("column_name must be a non-empty string")

        if not isinstance(bins, int) or isinstance(bins, bool) or bins <= 0:
            raise ValueError("bins must be a positive integer")

        if isinstance(chunks, pd.DataFrame):
            raise TypeError("chunks must be an iterable of DataFrames")

        if isinstance(chunks, (str, bytes)):
            raise TypeError("chunks must be an iterable of DataFrames")

        if not isinstance(chunks, Iterable):
            raise TypeError("chunks must be iterable")

        column_profile = self._get_column_profile(
            dataset_profile,
            column_name,
        )

        distribution_type = column_profile.inferred_type

        if distribution_type not in self.SUPPORTED_TYPES:
            raise ValueError(f"Unsupported distribution type: {distribution_type}")

        statistics: dict[str, Any] = {}

        bin_edges: list[float] = []
        frequencies: list[int] = []

        categories: list[Any] = []
        category_frequencies: list[int] = []

        rows_analyzed = 0
        total_values = 0
        missing_values = 0

        # Numerical distribution.
        if distribution_type == "numerical":
            statistics = dict(column_profile.numeric_statistics)

            minimum = statistics.get("min")
            maximum = statistics.get("max")

            # Histogram boundaries are initialized on the first chunk.
            # This ensures an empty iterator produces an empty histogram.
            histogram_initialized = False

            for chunk in chunks:
                self._validate_chunk(chunk)

                if column_name not in chunk.columns:
                    raise ValueError(f"Column not found: {column_name}")

                series = chunk[column_name]

                rows_analyzed += len(chunk)
                total_values += len(series)
                missing_values += int(series.isna().sum())

                # Initialize shared histogram boundaries only when
                # an actual chunk is available.
                if not histogram_initialized:
                    histogram_initialized = True

                    if minimum is not None and maximum is not None:
                        try:
                            min_value = float(minimum)
                            max_value = float(maximum)

                            valid_bounds = (
                                np.isfinite(min_value)
                                and np.isfinite(max_value)
                                and min_value < max_value
                            )

                        except (TypeError, ValueError, OverflowError):
                            valid_bounds = False

                        if valid_bounds:
                            bin_edges = np.linspace(
                                min_value,
                                max_value,
                                bins + 1,
                            ).tolist()

                            frequencies = [0] * bins

                numeric_values = pd.to_numeric(
                    series,
                    errors="coerce",
                )

                numeric_values = numeric_values.replace(
                    [np.inf, -np.inf],
                    np.nan,
                ).dropna()

                if not bin_edges or numeric_values.empty:
                    continue

                counts, _ = np.histogram(
                    numeric_values.to_numpy(),
                    bins=bin_edges,
                )

                frequencies = [
                    current + int(increment)
                    for current, increment in zip(
                        frequencies,
                        counts.tolist(),
                    )
                ]

        # Categorical and boolean distributions.
        elif distribution_type in {"categorical", "boolean"}:
            statistics = dict(column_profile.categorical_statistics)

            value_counts: Counter[Any] = Counter()

            for chunk in chunks:
                self._validate_chunk(chunk)

                if column_name not in chunk.columns:
                    raise ValueError(f"Column not found: {column_name}")

                series = chunk[column_name]

                rows_analyzed += len(chunk)
                total_values += len(series)
                missing_values += int(series.isna().sum())

                chunk_counts = series.value_counts(dropna=True)

                value_counts.update(chunk_counts.to_dict())

            sorted_counts = sorted(
                value_counts.items(),
                key=lambda item: item[1],
                reverse=True,
            )

            categories = [item[0] for item in sorted_counts]

            category_frequencies = [int(item[1]) for item in sorted_counts]

        # Datetime distribution.
        elif distribution_type == "datetime":
            monthly_counts: Counter[str] = Counter()

            minimum = None
            maximum = None

            for chunk in chunks:
                self._validate_chunk(chunk)

                if column_name not in chunk.columns:
                    raise ValueError(f"Column not found: {column_name}")

                series = chunk[column_name]

                rows_analyzed += len(chunk)
                total_values += len(series)
                missing_values += int(series.isna().sum())

                datetime_values = pd.to_datetime(
                    series,
                    errors="coerce",
                ).dropna()

                if datetime_values.empty:
                    continue

                chunk_minimum = datetime_values.min()
                chunk_maximum = datetime_values.max()

                if minimum is None or chunk_minimum < minimum:
                    minimum = chunk_minimum

                if maximum is None or chunk_maximum > maximum:
                    maximum = chunk_maximum

                monthly = datetime_values.dt.to_period("M").value_counts()

                monthly_counts.update(
                    {str(period): int(count) for period, count in monthly.items()}
                )

            if minimum is not None and maximum is not None:
                statistics = {
                    "minimum": str(minimum),
                    "maximum": str(maximum),
                    "range": str(maximum - minimum),
                }

            sorted_months = sorted(monthly_counts.items())

            categories = [month for month, _ in sorted_months]

            category_frequencies = [int(count) for _, count in sorted_months]

        return DistributionResult(
            column_name=column_name,
            distribution_type=distribution_type,
            total_values=total_values,
            missing_values=missing_values,
            bin_edges=bin_edges,
            frequencies=frequencies,
            categories=categories,
            category_frequencies=category_frequencies,
            statistics=statistics,
            rows_analyzed=rows_analyzed,
        )

    @staticmethod
    def _get_column_profile(
        dataset_profile: DatasetProfile,
        column_name: str,
    ):
        """Retrieve a column profile by name."""

        column_profile = next(
            (
                profile
                for profile in dataset_profile.columns
                if profile.name == column_name
            ),
            None,
        )

        if column_profile is None:
            raise ValueError(f"Column profile not found: {column_name}")

        return column_profile

    @staticmethod
    def _validate_chunk(chunk: pd.DataFrame) -> None:
        """Validate an individual chunk."""

        if not isinstance(chunk, pd.DataFrame):
            raise TypeError("Every chunk must be a pandas DataFrame")
