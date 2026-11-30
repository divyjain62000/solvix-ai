"""Analyze relationships between dataset columns."""

import math
import pickle
import sqlite3
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.core.eda.models import RelationshipResult
from backend.core.profiling.models import DatasetProfile


class RelationshipAnalyzer:
    """Analyze numerical and categorical relationships."""

    CATEGORICAL_TYPES = {"categorical", "boolean"}
    NUMERICAL_TYPES = {"numerical"}
    SUPPORTED_METHODS = {"pearson", "spearman"}

    def analyze(
        self,
        dataframe: pd.DataFrame,
        dataset_profile: DatasetProfile,
        column1: str,
        column2: str,
        method: str = "pearson",
    ) -> RelationshipResult:
        """Analyze the relationship between two dataset columns."""

        self._validate_inputs(
            dataframe,
            dataset_profile,
            column1,
            column2,
            method,
        )

        profiles = {profile.name: profile for profile in dataset_profile.columns}

        type1 = profiles[column1].inferred_type
        type2 = profiles[column2].inferred_type

        if type1 in self.NUMERICAL_TYPES and type2 in self.NUMERICAL_TYPES:
            return self._analyze_numerical_numerical(
                dataframe, column1, column2, method
            )

        if type1 in self.NUMERICAL_TYPES and type2 in self.CATEGORICAL_TYPES:
            return self._analyze_numerical_categorical(dataframe, column1, column2)

        if type2 in self.NUMERICAL_TYPES and type1 in self.CATEGORICAL_TYPES:
            return self._analyze_numerical_categorical(dataframe, column2, column1)

        if type1 in self.CATEGORICAL_TYPES and type2 in self.CATEGORICAL_TYPES:
            return self._analyze_categorical_categorical(dataframe, column1, column2)

        raise ValueError(f"Unsupported relationship between {type1} and {type2}")

    def analyze_chunks(
        self,
        chunks: Iterable[pd.DataFrame],
        dataset_profile: DatasetProfile,
        column1: str,
        column2: str,
        method: str = "pearson",
    ) -> RelationshipResult:
        """Analyze relationships across chunks using temporary SQLite storage."""

        self._validate_chunked_inputs(
            chunks,
            dataset_profile,
            column1,
            column2,
            method,
        )

        profiles = {profile.name: profile for profile in dataset_profile.columns}

        type1 = profiles[column1].inferred_type
        type2 = profiles[column2].inferred_type

        relationship_type = self._get_relationship_type(type1, type2)

        if relationship_type is None:
            raise ValueError(f"Unsupported relationship between {type1} and {type2}")

        if relationship_type == "numerical_categorical":
            numerical_column = column1 if type1 == "numerical" else column2
            categorical_column = column2 if type1 == "numerical" else column1
        else:
            numerical_column = None
            categorical_column = None

        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "relationship_analysis.db"
            connection = sqlite3.connect(database_path)

            try:
                if relationship_type == "numerical_numerical":
                    return self._analyze_chunks_numerical_numerical(
                        chunks,
                        connection,
                        column1,
                        column2,
                        method,
                    )

                if relationship_type == "numerical_categorical":
                    return self._analyze_chunks_numerical_categorical(
                        chunks,
                        connection,
                        numerical_column,
                        categorical_column,
                        column1,
                        column2,
                    )

                return self._analyze_chunks_categorical_categorical(
                    chunks,
                    connection,
                    column1,
                    column2,
                )

            finally:
                connection.close()

    def _analyze_chunks_numerical_numerical(
        self,
        chunks: Iterable[pd.DataFrame],
        connection: sqlite3.Connection,
        column1: str,
        column2: str,
        method: str,
    ) -> RelationshipResult:
        """Calculate Pearson or Spearman correlation from stored pairs."""

        connection.execute("""
            CREATE TABLE pairs (
                x REAL NOT NULL,
                y REAL NOT NULL
            )
            """)

        rows_analyzed = 0

        for chunk in chunks:
            self._validate_chunk(chunk)
            self._validate_chunk_columns(chunk, column1, column2)

            working = chunk[[column1, column2]].apply(
                pd.to_numeric,
                errors="coerce",
            )

            working = working.replace(
                [np.inf, -np.inf],
                np.nan,
            ).dropna()

            rows_analyzed += len(working)

            if not working.empty:
                connection.executemany(
                    "INSERT INTO pairs (x, y) VALUES (?, ?)",
                    working.itertuples(index=False, name=None),
                )

        connection.commit()

        count = connection.execute("SELECT COUNT(*) FROM pairs").fetchone()[0]

        correlation = None

        if count >= 2:
            if method == "pearson":
                aggregate = connection.execute("""
                    SELECT
                        COUNT(*),
                        SUM(x),
                        SUM(y),
                        SUM(x * x),
                        SUM(y * y),
                        SUM(x * y)
                    FROM pairs
                    """).fetchone()

                correlation = self._calculate_correlation(aggregate)

            else:
                correlation = self._calculate_sql_spearman(connection)

        return RelationshipResult(
            columns=[column1, column2],
            relationship_type="numerical_numerical",
            method=method,
            results={
                "correlation": correlation,
                "paired_values": {
                    column1: [],
                    column2: [],
                },
                "paired_values_included": False,
                "correlation_strength": self._correlation_strength(correlation),
            },
            rows_analyzed=count,
        )

    @staticmethod
    def _calculate_sql_spearman(
        connection: sqlite3.Connection,
    ) -> float | None:
        """Calculate Spearman correlation using SQL average ranks."""

        aggregate = connection.execute("""
            WITH ranked AS (
                SELECT
                    RANK() OVER (ORDER BY x)
                    + (COUNT(*) OVER (PARTITION BY x) - 1) / 2.0 AS rx,

                    RANK() OVER (ORDER BY y)
                    + (COUNT(*) OVER (PARTITION BY y) - 1) / 2.0 AS ry

                FROM pairs
            )
            SELECT
                COUNT(*),
                SUM(rx),
                SUM(ry),
                SUM(rx * rx),
                SUM(ry * ry),
                SUM(rx * ry)
            FROM ranked
            """).fetchone()

        return RelationshipAnalyzer._calculate_correlation(aggregate)

    @staticmethod
    def _calculate_correlation(
        aggregate: tuple,
    ) -> float | None:
        """Calculate Pearson correlation from aggregate sums."""

        count, sum_x, sum_y, sum_x2, sum_y2, sum_xy = aggregate

        if count is None or count < 2:
            return None

        numerator = count * sum_xy - sum_x * sum_y

        denominator_x = count * sum_x2 - sum_x**2
        denominator_y = count * sum_y2 - sum_y**2

        denominator_product = denominator_x * denominator_y

        if denominator_product <= 0:
            return None

        correlation = numerator / math.sqrt(denominator_product)

        if not math.isfinite(correlation):
            return None

        return float(np.clip(correlation, -1.0, 1.0))

    def _analyze_chunks_numerical_categorical(
        self,
        chunks: Iterable[pd.DataFrame],
        connection: sqlite3.Connection,
        numerical_column: str,
        categorical_column: str,
        column1: str,
        column2: str,
    ) -> RelationshipResult:
        """Aggregate numerical statistics for categorical groups."""

        connection.execute("""
            CREATE TABLE group_values (
                category BLOB NOT NULL,
                value REAL NOT NULL
            )
            """)

        for chunk in chunks:
            self._validate_chunk(chunk)
            self._validate_chunk_columns(
                chunk,
                numerical_column,
                categorical_column,
            )

            numeric = pd.to_numeric(
                chunk[numerical_column],
                errors="coerce",
            ).replace([np.inf, -np.inf], np.nan)

            working = pd.DataFrame(
                {
                    "category": chunk[categorical_column],
                    "value": numeric,
                }
            ).dropna()

            records = [
                (
                    sqlite3.Binary(
                        pickle.dumps(category, protocol=pickle.HIGHEST_PROTOCOL)
                    ),
                    float(value),
                )
                for category, value in working.itertuples(
                    index=False,
                    name=None,
                )
            ]

            if records:
                connection.executemany(
                    """
                    INSERT INTO group_values (category, value)
                    VALUES (?, ?)
                    """,
                    records,
                )

        connection.commit()

        aggregate_rows = connection.execute("""
            SELECT
                category,
                COUNT(*) AS value_count,
                AVG(value) AS mean_value,
                SUM(value) AS sum_value,
                SUM(value * value) AS sum_squared
            FROM group_values
            GROUP BY category
            """).fetchall()

        # Calculate exact medians using SQL window functions.
        median_rows = connection.execute("""
            WITH ranked AS (
                SELECT
                    category,
                    value,
                    ROW_NUMBER() OVER (
                        PARTITION BY category
                        ORDER BY value
                    ) AS row_number,
                    COUNT(*) OVER (
                        PARTITION BY category
                    ) AS group_count
                FROM group_values
            )
            SELECT
                category,
                AVG(value)
            FROM ranked
            WHERE row_number IN (
                (group_count + 1) / 2,
                (group_count + 2) / 2
            )
            GROUP BY category
            """).fetchall()

        medians = {category: float(median) for category, median in median_rows}

        group_results = []

        for (
            category_blob,
            count,
            mean,
            sum_value,
            sum_squared,
        ) in aggregate_rows:
            category = pickle.loads(category_blob)

            if count > 1:
                variance_numerator = sum_squared - (sum_value * sum_value / count)

                variance = max(
                    0.0,
                    variance_numerator / (count - 1),
                )

                std = math.sqrt(variance)
            else:
                std = None

            group_results.append(
                {
                    "category": category,
                    "count": int(count),
                    "mean": float(mean) if mean is not None else None,
                    "median": medians.get(category_blob),
                    "std": float(std) if std is not None else None,
                }
            )

        rows_analyzed = connection.execute(
            "SELECT COUNT(*) FROM group_values"
        ).fetchone()[0]

        return RelationshipResult(
            columns=[numerical_column, categorical_column],
            relationship_type="numerical_categorical",
            method="groupby",
            results={
                "numerical_column": numerical_column,
                "categorical_column": categorical_column,
                "groups": group_results,
            },
            rows_analyzed=rows_analyzed,
        )

    def _analyze_chunks_categorical_categorical(
        self,
        chunks: Iterable[pd.DataFrame],
        connection: sqlite3.Connection,
        column1: str,
        column2: str,
    ) -> RelationshipResult:
        """Aggregate categorical pair frequencies using SQLite."""

        connection.execute("""
            CREATE TABLE category_pairs (
                category1 BLOB NOT NULL,
                category2 BLOB NOT NULL
            )
            """)

        for chunk in chunks:
            self._validate_chunk(chunk)
            self._validate_chunk_columns(chunk, column1, column2)

            working = chunk[[column1, column2]].dropna()

            records = [
                (
                    sqlite3.Binary(
                        pickle.dumps(
                            value1,
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                    ),
                    sqlite3.Binary(
                        pickle.dumps(
                            value2,
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                    ),
                )
                for value1, value2 in working.itertuples(
                    index=False,
                    name=None,
                )
            ]

            if records:
                connection.executemany(
                    """
                    INSERT INTO category_pairs (category1, category2)
                    VALUES (?, ?)
                    """,
                    records,
                )

        connection.commit()

        rows = connection.execute("""
            SELECT category1, category2, COUNT(*)
            FROM category_pairs
            GROUP BY category1, category2
            """).fetchall()

        frequency_table: dict[Any, dict[Any, int]] = {}
        row_totals: dict[Any, int] = {}

        for category1_blob, category2_blob, count in rows:
            category1 = pickle.loads(category1_blob)
            category2 = pickle.loads(category2_blob)

            frequency_table.setdefault(category2, {})[category1] = int(count)

            row_totals[category1] = row_totals.get(category1, 0) + int(count)

        # Match pandas crosstab's column-oriented dictionary structure.
        percentage_table: dict[Any, dict[Any, float]] = {}

        for category2, category_counts in frequency_table.items():
            percentage_table[category2] = {}

            for category1, count in category_counts.items():
                total = row_totals[category1]

                percentage_table[category2][category1] = (
                    count / total * 100 if total else 0.0
                )

        rows_analyzed = connection.execute(
            "SELECT COUNT(*) FROM category_pairs"
        ).fetchone()[0]

        return RelationshipResult(
            columns=[column1, column2],
            relationship_type="categorical_categorical",
            method="crosstab",
            results={
                "frequency_table": frequency_table,
                "percentage_table": percentage_table,
            },
            rows_analyzed=rows_analyzed,
        )

    def _analyze_numerical_numerical(
        self,
        dataframe: pd.DataFrame,
        column1: str,
        column2: str,
        method: str,
    ) -> RelationshipResult:
        """Analyze relationships between two numerical columns."""

        working_data = dataframe[[column1, column2]].apply(
            pd.to_numeric,
            errors="coerce",
        )

        working_data = working_data.replace(
            [np.inf, -np.inf],
            np.nan,
        ).dropna()

        correlation = None

        if len(working_data) >= 2:
            value = working_data[column1].corr(
                working_data[column2],
                method=method,
            )

            if pd.notna(value) and np.isfinite(value):
                correlation = float(value)

        return RelationshipResult(
            columns=[column1, column2],
            relationship_type="numerical_numerical",
            method=method,
            results={
                "correlation": correlation,
                "paired_values": {
                    column1: working_data[column1].tolist(),
                    column2: working_data[column2].tolist(),
                },
                "correlation_strength": self._correlation_strength(correlation),
            },
            rows_analyzed=len(working_data),
        )

    def _analyze_numerical_categorical(
        self,
        dataframe: pd.DataFrame,
        numerical_column: str,
        categorical_column: str,
    ) -> RelationshipResult:
        """Analyze numerical values across categorical groups."""

        numeric_values = pd.to_numeric(
            dataframe[numerical_column],
            errors="coerce",
        )

        numeric_values = numeric_values.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        working_data = pd.DataFrame(
            {
                "category": dataframe[categorical_column],
                "value": numeric_values,
            }
        ).dropna()

        grouped = working_data.groupby(
            "category",
            observed=True,
            sort=False,
        )[
            "value"
        ].agg(["count", "mean", "median", "std"])

        group_results = []

        for category, row in grouped.iterrows():
            group_results.append(
                {
                    "category": category,
                    "count": int(row["count"]),
                    "mean": (float(row["mean"]) if pd.notna(row["mean"]) else None),
                    "median": (
                        float(row["median"]) if pd.notna(row["median"]) else None
                    ),
                    "std": (float(row["std"]) if pd.notna(row["std"]) else None),
                }
            )

        return RelationshipResult(
            columns=[numerical_column, categorical_column],
            relationship_type="numerical_categorical",
            method="groupby",
            results={
                "numerical_column": numerical_column,
                "categorical_column": categorical_column,
                "groups": group_results,
            },
            rows_analyzed=len(working_data),
        )

    def _analyze_categorical_categorical(
        self,
        dataframe: pd.DataFrame,
        column1: str,
        column2: str,
    ) -> RelationshipResult:
        """Analyze relationships between two categorical columns."""

        working_data = dataframe[[column1, column2]].dropna()

        frequency_table = pd.crosstab(
            working_data[column1],
            working_data[column2],
            dropna=True,
        )

        percentage_table = (
            frequency_table.div(
                frequency_table.sum(axis=1).replace(0, np.nan),
                axis=0,
            )
            * 100
        ).fillna(0)

        return RelationshipResult(
            columns=[column1, column2],
            relationship_type="categorical_categorical",
            method="crosstab",
            results={
                "frequency_table": frequency_table.to_dict(),
                "percentage_table": percentage_table.to_dict(),
            },
            rows_analyzed=len(working_data),
        )

    @staticmethod
    def _get_relationship_type(
        type1: str,
        type2: str,
    ) -> str | None:
        """Determine the relationship type."""

        if type1 == "numerical" and type2 == "numerical":
            return "numerical_numerical"

        if (
            type1 == "numerical" and type2 in RelationshipAnalyzer.CATEGORICAL_TYPES
        ) or (type2 == "numerical" and type1 in RelationshipAnalyzer.CATEGORICAL_TYPES):
            return "numerical_categorical"

        if (
            type1 in RelationshipAnalyzer.CATEGORICAL_TYPES
            and type2 in RelationshipAnalyzer.CATEGORICAL_TYPES
        ):
            return "categorical_categorical"

        return None

    @staticmethod
    def _validate_inputs(
        dataframe: pd.DataFrame,
        dataset_profile: DatasetProfile,
        column1: str,
        column2: str,
        method: str,
    ) -> None:
        """Validate in-memory analyzer inputs."""

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        if not isinstance(dataset_profile, DatasetProfile):
            raise TypeError("dataset_profile must be a DatasetProfile")

        RelationshipAnalyzer._validate_column_names(
            column1,
            column2,
        )

        if column1 not in dataframe.columns:
            raise ValueError(f"Column not found: {column1}")

        if column2 not in dataframe.columns:
            raise ValueError(f"Column not found: {column2}")

        RelationshipAnalyzer._validate_method(method)

        profiles = {profile.name for profile in dataset_profile.columns}

        if column1 not in profiles:
            raise ValueError(f"Column profile not found: {column1}")

        if column2 not in profiles:
            raise ValueError(f"Column profile not found: {column2}")

    @staticmethod
    def _validate_chunked_inputs(
        chunks: Iterable[pd.DataFrame],
        dataset_profile: DatasetProfile,
        column1: str,
        column2: str,
        method: str,
    ) -> None:
        """Validate chunked analyzer inputs."""

        if isinstance(chunks, (pd.DataFrame, str, bytes)):
            raise TypeError("chunks must be an iterable of DataFrames")

        if not isinstance(chunks, Iterable):
            raise TypeError("chunks must be iterable")

        if not isinstance(dataset_profile, DatasetProfile):
            raise TypeError("dataset_profile must be a DatasetProfile")

        RelationshipAnalyzer._validate_column_names(
            column1,
            column2,
        )

        RelationshipAnalyzer._validate_method(method)

        profiles = {profile.name for profile in dataset_profile.columns}

        if column1 not in profiles:
            raise ValueError(f"Column profile not found: {column1}")

        if column2 not in profiles:
            raise ValueError(f"Column profile not found: {column2}")

    @staticmethod
    def _validate_column_names(
        column1: str,
        column2: str,
    ) -> None:
        """Validate relationship column names."""

        if not isinstance(column1, str) or not column1.strip():
            raise ValueError("column1 must be a non-empty string")

        if not isinstance(column2, str) or not column2.strip():
            raise ValueError("column2 must be a non-empty string")

        if column1 == column2:
            raise ValueError("Two different columns are required")

    @staticmethod
    def _validate_method(method: str) -> None:
        """Validate correlation method."""

        if method not in RelationshipAnalyzer.SUPPORTED_METHODS:
            raise ValueError("Method must be pearson or spearman")

    @staticmethod
    def _validate_chunk(chunk: pd.DataFrame) -> None:
        """Validate an individual chunk."""

        if not isinstance(chunk, pd.DataFrame):
            raise TypeError("Every chunk must be a pandas DataFrame")

    @staticmethod
    def _validate_chunk_columns(
        chunk: pd.DataFrame,
        column1: str,
        column2: str,
    ) -> None:
        """Validate required columns in a chunk."""

        for column in (column1, column2):
            if column not in chunk.columns:
                raise ValueError(f"Column not found: {column}")

    @staticmethod
    def _correlation_strength(
        correlation: float | None,
    ) -> str | None:
        """Describe the absolute strength of a correlation."""

        if correlation is None:
            return None

        absolute_value = abs(correlation)

        if absolute_value < 0.3:
            return "weak"

        if absolute_value < 0.7:
            return "moderate"

        return "strong"
