
"""Data quality analysis page."""

import asyncio

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.application.dataset_overview_workflow import (
    get_dataset_profile,
)


def _load_dataset_profile(dataset_id: str, version_id: str):
    """Retrieve the cached profile or load it from MongoDB."""

    cache_key = f"solvix_profile_{dataset_id}_{version_id}"

    profile = st.session_state.get(cache_key)

    if profile is not None:
        return profile

    profile = asyncio.run(
        get_dataset_profile(
            dataset_id=dataset_id,
            version_id=version_id,
        )
    )

    if profile is not None:
        st.session_state[cache_key] = profile

    return profile


def _build_column_quality_data(profile) -> pd.DataFrame:
    """Build a tabular representation of column quality metrics."""

    return pd.DataFrame(
        [
            {
                "Column": column.name,
                "Data type": column.data_type,
                "Inferred type": column.inferred_type,
                "Missing values": column.missing_values,
                "Missing (%)": round(column.missing_percentage, 2),
                "Unique values": column.unique_values,
                "Quality status": (
                    "Has missing values"
                    if column.missing_values > 0
                    else "Complete"
                ),
            }
            for column in profile.columns
        ]
    )


def render_quality_page() -> None:
    """Render dataset-level and column-level quality analysis."""

    metadata = st.session_state.get("solvix_dataset_metadata")

    if metadata is None:
        st.info("No dataset available. Upload a CSV file first.")
        return

    dataset_id = metadata.dataset_id
    version_id = metadata.active_version_id

    try:
        with st.spinner("Loading data quality analysis..."):
            profile = _load_dataset_profile(
                dataset_id=dataset_id,
                version_id=version_id,
            )

        if profile is None:
            st.error(
                "No profiling result was found for the active "
                "dataset version."
            )
            return

    except Exception:
        st.error(
            "Unable to retrieve the dataset quality information. "
            "Check the application logs for details."
        )
        return

    # -----------------------------------------------------
    # Dataset information
    # -----------------------------------------------------

    st.caption(
        f"Dataset: {metadata.filename}  ·  "
        f"Version: {version_id}"
    )

    # -----------------------------------------------------
    # Dataset-level quality metrics
    # -----------------------------------------------------

    st.markdown("### Quality summary")

    total_cells = profile.total_rows * profile.total_columns

    missing_percentage = (
        (profile.total_missing_values / total_cells) * 100
        if total_cells > 0
        else 0.0
    )

    duplicate_percentage = (
        (profile.duplicate_rows / profile.total_rows) * 100
        if profile.total_rows > 0
        else 0.0
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.metric(
            "Missing values",
            f"{profile.total_missing_values:,}",
        )

    with metric2:
        st.metric(
            "Missing cell rate",
            f"{missing_percentage:.2f}%",
        )

    with metric3:
        st.metric(
            "Duplicate rows",
            f"{profile.duplicate_rows:,}",
        )

    with metric4:
        st.metric(
            "Duplicate row rate",
            f"{duplicate_percentage:.2f}%",
        )

    st.caption(
        "Missing cell rate is calculated across all dataset cells. "
        "Duplicate row rate is calculated against total rows."
    )

    st.divider()

    # -----------------------------------------------------
    # Missing values analysis
    # -----------------------------------------------------

    st.markdown("### Missing values analysis")

    if not profile.columns:
        st.info("No column quality information is available.")
        return

    column_data = _build_column_quality_data(profile)

    columns_with_missing = column_data[
        column_data["Missing values"] > 0
    ].copy()

    if columns_with_missing.empty:
        st.success(
            "No missing values were detected in this dataset."
        )
    else:
        columns_with_missing = columns_with_missing.sort_values(
            by="Missing (%)",
            ascending=True,
        )

        chart = px.bar(
            columns_with_missing,
            x="Missing (%)",
            y="Column",
            orientation="h",
            text="Missing (%)",
            color_discrete_sequence=["#6366F1"],
            labels={
                "Missing (%)": "Missing values (%)",
                "Column": "Dataset column",
            },
        )

        chart.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside",
            cliponaxis=False,
        )

        chart.update_layout(
            height=max(280, len(columns_with_missing) * 48),
            margin=dict(l=10, r=45, t=20, b=20),
            plot_bgcolor="white",
            paper_bgcolor="white",
            showlegend=False,
            xaxis=dict(
                rangemode="tozero",
                showgrid=True,
                gridcolor="#E5E7EB",
            ),
            yaxis=dict(
                title=None,
                showgrid=False,
            ),
        )

        st.plotly_chart(
            chart,
            use_container_width=True,
        )

        st.caption(
            f"{len(columns_with_missing)} of "
            f"{profile.total_columns} columns contain missing values."
        )

    st.divider()

    # -----------------------------------------------------
    # Duplicate records
    # -----------------------------------------------------

    st.markdown("### Duplicate records")

    duplicate_col1, duplicate_col2 = st.columns(2)

    with duplicate_col1:
        st.markdown("**Duplicate rows detected**")
        st.markdown(f"### {profile.duplicate_rows:,}")

    with duplicate_col2:
        st.markdown("**Percentage of dataset**")
        st.markdown(f"### {duplicate_percentage:.2f}%")

    if profile.duplicate_rows == 0:
        st.success("No duplicate rows were detected.")
    else:
        st.warning(
            f"{profile.duplicate_rows:,} duplicate rows were detected. "
            "The first occurrence of each row is not counted as a duplicate."
        )

    st.divider()

    # -----------------------------------------------------
    # Column-level quality report
    # -----------------------------------------------------

    st.markdown("### Column quality report")

    if columns_with_missing.empty:
        st.caption(
            "All columns are complete according to the profiling results."
        )

    st.dataframe(
        column_data.sort_values(
            by="Missing (%)",
            ascending=False,
        ),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Missing (%)": st.column_config.NumberColumn(
                "Missing (%)",
                format="%.2f%%",
            ),
            "Missing values": st.column_config.NumberColumn(
                "Missing values",
                format="%d",
            ),
            "Unique values": st.column_config.NumberColumn(
                "Unique values",
                format="%d",
            ),
        },
    )
