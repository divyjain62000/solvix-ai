"""Statistical analysis page."""

import asyncio

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.application.dataset_overview_workflow import (
    get_dataset_profile,
)


def _load_profile(metadata):
    """Load the existing dataset profile from the backend."""

    dataset_id = metadata.dataset_id
    version_id = metadata.active_version_id

    cache_key = f"solvix_profile_{dataset_id}_{version_id}"

    if cache_key not in st.session_state:
        with st.spinner("Loading statistical profile..."):
            st.session_state[cache_key] = asyncio.run(
                get_dataset_profile(dataset_id, version_id)
            )

    return st.session_state[cache_key]


def _format_number(value) -> str:
    """Format statistical values for display."""

    if value is None:
        return "N/A"

    try:
        if pd.isna(value):
            return "N/A"
    except (TypeError, ValueError):
        pass

    if isinstance(value, (int, float)):
        return f"{value:,.2f}"

    return str(value)


def _render_numeric_analysis(column):
    """Render numerical descriptive statistics."""

    statistics = column.numeric_statistics or {}

    st.markdown("#### Descriptive statistics")

    metric_columns = st.columns(4)

    metrics = [
        ("Mean", statistics.get("mean")),
        ("Median", statistics.get("50%")),
        ("Standard deviation", statistics.get("std")),
        ("Variance", statistics.get("variance")),
    ]

    for container, (label, value) in zip(metric_columns, metrics):
        container.metric(label, _format_number(value))

    st.markdown("#### Distribution summary")

    summary = {
        "Minimum": statistics.get("min"),
        "25th percentile": statistics.get("25%"),
        "Median": statistics.get("50%"),
        "75th percentile": statistics.get("75%"),
        "Maximum": statistics.get("max"),
    }

    summary_df = pd.DataFrame(
        {
            "Statistic": list(summary.keys()),
            "Value": [summary[key] for key in summary],
        }
    )

    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    required = ["min", "25%", "50%", "75%", "max"]

    if all(statistics.get(key) is not None for key in required):
        try:
            fig = px.box(
                pd.DataFrame(
                    {
                        "Minimum": [statistics["min"]],
                        "25th percentile": [statistics["25%"]],
                        "Median": [statistics["50%"]],
                        "75th percentile": [statistics["75%"]],
                        "Maximum": [statistics["max"]],
                    }
                ),
                title="Five-number summary",
            )

            st.caption(
                "The profile contains summary statistics, not raw observations. "
                "This is not a full distribution histogram."
            )

            st.plotly_chart(fig, use_container_width=True)

        except (TypeError, ValueError):
            st.info("A distribution visualization is unavailable.")

    st.markdown("#### Complete statistical report")

    report = pd.DataFrame(
        [{"Statistic": key, "Value": value} for key, value in statistics.items()]
    )

    st.dataframe(report, use_container_width=True, hide_index=True)


def _render_categorical_analysis(column):
    """Render categorical descriptive statistics."""

    statistics = column.categorical_statistics or {}

    st.markdown("#### Categorical statistics")

    metrics = st.columns(4)

    metric_values = [
        ("Count", statistics.get("count")),
        ("Unique values", column.unique_values),
        ("Most frequent", statistics.get("top")),
        ("Frequency", statistics.get("freq")),
    ]

    for container, (label, value) in zip(metrics, metric_values):
        container.metric(label, _format_number(value))

    top_values = statistics.get("top_values")

    if not top_values:
        top_values = statistics.get("value_counts")

    if top_values:
        chart_df = pd.DataFrame(
            [
                {"Category": str(key), "Frequency": value}
                for key, value in top_values.items()
            ]
        )

        if not chart_df.empty:
            st.markdown("#### Category frequency")

            fig = px.bar(
                chart_df,
                x="Category",
                y="Frequency",
                title="Most frequent categories",
            )

            st.plotly_chart(fig, use_container_width=True)

            st.markdown("#### Frequency table")

            st.dataframe(
                chart_df,
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("No categorical frequency data is available in this profile.")


def render_statistical_analysis_page() -> None:
    """Render descriptive statistics and distributions."""

    st.markdown("## Statistical Analysis")

    st.caption(
        "Explore descriptive statistics and distributions "
        "using your existing dataset profile."
    )

    metadata = st.session_state.get("solvix_dataset_metadata")

    if metadata is None:
        st.info("Upload a dataset before exploring statistical analysis.")
        return

    try:
        profile = _load_profile(metadata)
    except Exception:
        st.error("Unable to load the dataset profile.")
        return

    if profile is None:
        st.warning("No profiling results are available for this dataset.")
        return

    columns = profile.columns

    if not columns:
        st.info("No column statistics are available.")
        return

    column_names = [column.name for column in columns]

    selected_name = st.selectbox(
        "Select a column",
        column_names,
        key="statistical_analysis_column",
    )

    selected_column = next(column for column in columns if column.name == selected_name)

    st.markdown(f"### {selected_column.name}")

    st.write(f"**Detected type:** {selected_column.inferred_type}")
    st.write("Debug data_type:", repr(selected_column.data_type))
    st.write("Debug inferred_type:", repr(selected_column.inferred_type))

    inferred_type = selected_column.inferred_type

    if inferred_type == "numerical":
        _render_numeric_analysis(selected_column)

    elif inferred_type in {"categorical", "boolean"}:
        _render_categorical_analysis(selected_column)

    else:
        st.info(
            f"Statistical analysis for '{inferred_type}' " "is not currently supported."
        )
