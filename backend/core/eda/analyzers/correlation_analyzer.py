"""Analyze correlations between numerical dataset columns."""

import sqlite3
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from backend.core.eda.models import CorrelationResult
from backend.core.profiling.models import DatasetProfile


class CorrelationAnalyzer:
    """Calculate Pearson and Spearman correlations."""

    def analyze(
        self,
        dataframe: pd.DataFrame,
        dataset_profile: DatasetProfile,
        method: str = "pearson",
    ) -> CorrelationResult:
        """Calculate correlations for an in-memory dataset."""

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame")

        if not isinstance(dataset_profile, DatasetProfile):
            raise TypeError("dataset_profile must be a DatasetProfile")

        if method not in {"pearson", "spearman"}:
            raise ValueError("method must be 'pearson' or 'spearman'")

        numerical_columns = [
            column.name
            for column in dataset_profile.columns
            if column.inferred_type == "numerical" and column.name in dataframe.columns
        ]

        if not numerical_columns:
            raise ValueError("Dataset contains no numerical columns")

        correlation_matrix = dataframe[numerical_columns].corr(method=method)

        return CorrelationResult(
            columns=numerical_columns,
            method=method,
            matrix=correlation_matrix.to_dict(),
            rows_analyzed=len(dataframe),
        )

    def analyze_chunks(
        self,
        chunks: Iterable[pd.DataFrame],
        dataset_profile: DatasetProfile,
        method: str = "pearson",
    ) -> CorrelationResult:
        """Calculate correlations incrementally across dataset chunks."""

        if not isinstance(dataset_profile, DatasetProfile):
            raise TypeError("dataset_profile must be a DatasetProfile")

        if method not in {"pearson", "spearman"}:
            raise ValueError("method must be 'pearson' or 'spearman'")

        if chunks is None or not hasattr(chunks, "__iter__"):
            raise TypeError("chunks must be an iterable of DataFrames")

        numerical_columns = [
            column.name
            for column in dataset_profile.columns
            if column.inferred_type == "numerical"
        ]

        if not numerical_columns:
            raise ValueError("Dataset contains no numerical columns")

        column_count = len(numerical_columns)

        if method == "pearson":
            return self._analyze_pearson_chunks(
                chunks,
                numerical_columns,
            )

        return self._analyze_spearman_chunks(
            chunks,
            numerical_columns,
        )

    def _analyze_pearson_chunks(
        self,
        chunks: Iterable[pd.DataFrame],
        numerical_columns: list[str],
    ) -> CorrelationResult:
        """Calculate Pearson correlation using running statistics."""

        column_count = len(numerical_columns)

        count = np.zeros((column_count, column_count), dtype=np.int64)
        sum_x = np.zeros((column_count, column_count))
        sum_y = np.zeros((column_count, column_count))
        sum_x2 = np.zeros((column_count, column_count))
        sum_y2 = np.zeros((column_count, column_count))
        sum_xy = np.zeros((column_count, column_count))

        rows_analyzed = 0
        chunks_processed = False

        for chunk in chunks:
            chunks_processed = True

            values = self._get_numeric_values(
                chunk,
                numerical_columns,
            )

            rows_analyzed += len(chunk)

            for i in range(column_count):
                for j in range(i, column_count):
                    valid = np.isfinite(values[:, i]) & np.isfinite(values[:, j])

                    x = values[valid, i]
                    y = values[valid, j]

                    if len(x) == 0:
                        continue

                    count[i, j] += len(x)
                    sum_x[i, j] += np.sum(x)
                    sum_y[i, j] += np.sum(y)
                    sum_x2[i, j] += np.dot(x, x)
                    sum_y2[i, j] += np.dot(y, y)
                    sum_xy[i, j] += np.dot(x, y)

        if not chunks_processed:
            raise ValueError("No chunks were provided")

        matrix = {column: {} for column in numerical_columns}

        for i, column_x in enumerate(numerical_columns):
            for j, column_y in enumerate(numerical_columns):
                if i <= j:
                    result = self._correlation_from_sums(
                        count[i, j],
                        sum_x[i, j],
                        sum_y[i, j],
                        sum_x2[i, j],
                        sum_y2[i, j],
                        sum_xy[i, j],
                    )
                else:
                    result = matrix[column_y][column_x]

                matrix[column_x][column_y] = result

        return CorrelationResult(
            columns=numerical_columns,
            method="pearson",
            matrix=matrix,
            rows_analyzed=rows_analyzed,
        )

    def _analyze_spearman_chunks(
        self,
        chunks: Iterable[pd.DataFrame],
        numerical_columns: list[str],
    ) -> CorrelationResult:
        """Calculate exact Spearman correlation using disk-backed ranking."""

        column_count = len(numerical_columns)
        rows_analyzed = 0
        chunks_processed = False

        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "spearman_analysis.db"

            connection = sqlite3.connect(database_path)

            try:
                connection.execute("PRAGMA temp_store=FILE")
                connection.execute("PRAGMA cache_size=-8192")

                database_columns = [f"c{i}" for i in range(column_count)]

                column_definitions = ", ".join(
                    f"{column} REAL" for column in database_columns
                )

                connection.execute(f"CREATE TABLE observations ({column_definitions})")

                placeholders = ", ".join("?" for _ in database_columns)

                insert_query = f"INSERT INTO observations VALUES ({placeholders})"

                for chunk in chunks:
                    chunks_processed = True

                    values = self._get_numeric_values(
                        chunk,
                        numerical_columns,
                    )

                    rows_analyzed += len(chunk)

                    records = (
                        tuple(
                            float(value) if np.isfinite(value) else None
                            for value in row
                        )
                        for row in values
                    )

                    connection.executemany(
                        insert_query,
                        records,
                    )

                    connection.commit()

                if not chunks_processed:
                    raise ValueError("No chunks were provided")

                matrix = {column: {} for column in numerical_columns}

                for i, column_x in enumerate(numerical_columns):
                    for j in range(i, column_count):
                        column_y = numerical_columns[j]

                        result = self._calculate_spearman_pair(
                            connection,
                            database_columns[i],
                            database_columns[j],
                        )

                        matrix[column_x][column_y] = result
                        matrix[column_y][column_x] = result

                return CorrelationResult(
                    columns=numerical_columns,
                    method="spearman",
                    matrix=matrix,
                    rows_analyzed=rows_analyzed,
                )

            finally:
                connection.close()

    @staticmethod
    def _get_numeric_values(
        chunk: pd.DataFrame,
        numerical_columns: list[str],
    ) -> np.ndarray:
        """Validate and convert a chunk to numerical values."""

        if not isinstance(chunk, pd.DataFrame):
            raise TypeError("Every chunk must be a pandas DataFrame")

        missing_columns = [
            column for column in numerical_columns if column not in chunk.columns
        ]

        if missing_columns:
            raise ValueError(f"Chunk is missing numerical columns: {missing_columns}")

        numeric_data = chunk[numerical_columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        numeric_data = numeric_data.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        return numeric_data.to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )

    @staticmethod
    def _correlation_from_sums(
        count: int,
        sum_x: float,
        sum_y: float,
        sum_x2: float,
        sum_y2: float,
        sum_xy: float,
    ) -> float | None:
        """Calculate Pearson correlation from accumulated statistics."""

        if count < 2:
            return None

        numerator = sum_xy - (sum_x * sum_y / count)

        variance_x = sum_x2 - (sum_x * sum_x / count)
        variance_y = sum_y2 - (sum_y * sum_y / count)

        denominator = np.sqrt(max(variance_x, 0.0) * max(variance_y, 0.0))

        if denominator == 0 or not np.isfinite(denominator):
            return None

        correlation = numerator / denominator

        if not np.isfinite(correlation):
            return None

        return float(np.clip(correlation, -1.0, 1.0))

    @classmethod
    def _calculate_spearman_pair(
        cls,
        connection: sqlite3.Connection,
        column_x: str,
        column_y: str,
    ) -> float | None:
        """Calculate exact Spearman correlation for a column pair."""

        query = f"""
            WITH paired AS (
                SELECT {column_x} AS x, {column_y} AS y
                FROM observations
                WHERE {column_x} IS NOT NULL
                  AND {column_y} IS NOT NULL
            ),
            ranked AS (
                SELECT
                    RANK() OVER (ORDER BY x)
                    + (COUNT(*) OVER (PARTITION BY x) - 1) / 2.0
                    AS rank_x,

                    RANK() OVER (ORDER BY y)
                    + (COUNT(*) OVER (PARTITION BY y) - 1) / 2.0
                    AS rank_y
                FROM paired
            )
            SELECT
                COUNT(*),
                SUM(rank_x),
                SUM(rank_y),
                SUM(rank_x * rank_x),
                SUM(rank_y * rank_y),
                SUM(rank_x * rank_y)
            FROM ranked
        """

        result = connection.execute(query).fetchone()

        if result is None:
            return None

        return cls._correlation_from_sums(*result)
