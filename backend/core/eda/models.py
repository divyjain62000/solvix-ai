"""Data models for exploratory data analysis (EDA)."""

from dataclasses import dataclass, field
from typing import Any, Literal

CorrelationMethod = Literal["pearson", "spearman"]

DistributionType = Literal[
    "numerical",
    "categorical",
    "datetime",
    "boolean",
]

RelationshipType = Literal[
    "numerical_numerical",
    "numerical_categorical",
    "categorical_categorical",
]


@dataclass
class CorrelationResult:
    """Store correlation analysis results."""

    columns: list[str] = field(default_factory=list)

    method: CorrelationMethod = "pearson"

    matrix: dict[str, dict[str, float | None]] = field(default_factory=dict)

    rows_analyzed: int = 0

    def __post_init__(self):
        if self.method not in {"pearson", "spearman"}:
            raise ValueError("Correlation method must be pearson or spearman")

        if self.rows_analyzed < 0:
            raise ValueError("rows_analyzed cannot be negative")

        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Correlation columns must be unique")

        if any(
            not isinstance(column, str) or not column.strip() for column in self.columns
        ):
            raise ValueError("Correlation column names must be non-empty strings")

        if self.matrix:
            if set(self.matrix) != set(self.columns):
                raise ValueError(
                    "Correlation matrix columns must match selected columns"
                )

            for column, values in self.matrix.items():
                if set(values) != set(self.columns):
                    raise ValueError(f"Invalid correlation matrix row: {column}")

                for correlation in values.values():
                    if correlation is not None and not -1 <= correlation <= 1:
                        raise ValueError("Correlation values must be between -1 and 1")


@dataclass
class DistributionResult:
    """Store distribution analysis results for a column."""

    column_name: str

    distribution_type: DistributionType

    total_values: int = 0
    missing_values: int = 0

    # Numerical distribution information.
    bin_edges: list[float] = field(default_factory=list)
    frequencies: list[int] = field(default_factory=list)

    # Categorical distribution information.
    categories: list[Any] = field(default_factory=list)
    category_frequencies: list[int] = field(default_factory=list)

    # Additional statistical information.
    statistics: dict[str, Any] = field(default_factory=dict)

    rows_analyzed: int = 0

    def __post_init__(self):
        if not isinstance(self.column_name, str) or not self.column_name.strip():
            raise ValueError("column_name must be a non-empty string")

        if self.distribution_type not in {
            "numerical",
            "categorical",
            "datetime",
            "boolean",
        }:
            raise ValueError("Unsupported distribution type")

        if self.total_values < 0:
            raise ValueError("total_values cannot be negative")

        if self.missing_values < 0:
            raise ValueError("missing_values cannot be negative")

        if self.missing_values > self.total_values:
            raise ValueError("missing_values cannot exceed total_values")

        if self.rows_analyzed < 0:
            raise ValueError("rows_analyzed cannot be negative")

        if len(self.bin_edges) != len(self.frequencies) + 1:
            if self.bin_edges or self.frequencies:
                raise ValueError(
                    "Numerical histogram requires one more bin edge "
                    "than frequency values"
                )

        if any(value < 0 for value in self.frequencies):
            raise ValueError("Histogram frequencies cannot be negative")

        if len(self.categories) != len(self.category_frequencies):
            raise ValueError(
                "Categories and category frequencies must have equal lengths"
            )

        if any(value < 0 for value in self.category_frequencies):
            raise ValueError("Category frequencies cannot be negative")


@dataclass
class RelationshipResult:
    """Store relationship analysis between dataset columns."""

    columns: list[str]

    relationship_type: RelationshipType

    method: str

    results: dict[str, Any] = field(default_factory=dict)

    rows_analyzed: int = 0

    def __post_init__(self):
        if self.relationship_type not in {
            "numerical_numerical",
            "numerical_categorical",
            "categorical_categorical",
        }:
            raise ValueError("Unsupported relationship type")

        if not self.columns:
            raise ValueError("At least one column is required")

        if any(
            not isinstance(column, str) or not column.strip() for column in self.columns
        ):
            raise ValueError("Column names must be non-empty strings")

        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Relationship columns must be unique")

        if not isinstance(self.method, str) or not self.method.strip():
            raise ValueError("Analysis method is required")

        if self.rows_analyzed < 0:
            raise ValueError("rows_analyzed cannot be negative")


@dataclass
class EDAResult:
    """Store the complete EDA result for a dataset version."""

    dataset_id: str

    version_id: str

    correlation: CorrelationResult | None = None

    distributions: list[DistributionResult] = field(default_factory=list)

    relationships: list[RelationshipResult] = field(default_factory=list)

    metadata: dict[str, Any] = field(default_factory=dict)

    rows_analyzed: int = 0

    processing_mode: Literal["in_memory", "chunked"] = "in_memory"

    def __post_init__(self):
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise ValueError("dataset_id is required")

        if not isinstance(self.version_id, str) or not self.version_id.strip():
            raise ValueError("version_id is required")

        if self.rows_analyzed < 0:
            raise ValueError("rows_analyzed cannot be negative")

        if self.processing_mode not in {"in_memory", "chunked"}:
            raise ValueError("processing_mode must be in_memory or chunked")
