"""Relationship analysis page."""

import asyncio

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.application.relationship_analysis_workflow import (
    analyze_dataset_relationship,
)
from backend.application.dataset_overview_workflow import (
    get_dataset_profile,
)

SUPPORTED_TYPES = {"numerical", "categorical", "boolean"}


def _load_profile(metadata):
    """Load the existing dataset profile from the backend."""

    dataset_id = metadata.dataset_id
    version_id = metadata.active_version_id

    cache_key = f"solvix_profile_{dataset_id}_{version_id}"

    if cache_key not in st.session_state:
        with st.spinner("Loading dataset profile..."):
            st.session_state[cache_key] = asyncio.run(
                get_dataset_profile(dataset_id, version_id)
            )

    return st.session_state[cache_key]


def _format_number(value) -> str:
    """Format numeric values for display."""

    if value is None:
        return "N/A"

    try:
        if pd.isna(value):
            return "N/A"
    except (TypeError, ValueError):
        pass

    if isinstance(value, (int, float)):
        return f"{value:,.3f}"

    return str(value)


def _get_relationship_type(column1, column2) -> str | None:
    """Determine the supported relationship type."""

    type1 = column1.inferred_type
    type2 = column2.inferred_type

    if type1 not in SUPPORTED_TYPES or type2 not in SUPPORTED_TYPES:
        return None

    if type1 == "numerical" and type2 == "numerical":
        return "numerical_numerical"

    if type1 == "numerical" or type2 == "numerical":
        return "numerical_categorical"

    return "categorical_categorical"


def _render_numerical_numerical(result, column1, column2):
    """Render numerical-to-numerical relationship results."""

    results = result.results

    st.markdown("### Correlation analysis")

    correlation = results.get("correlation")
    strength = results.get("correlation_strength")

    metrics = st.columns(3)

    metrics[0].metric(
        "Correlation coefficient",
        _format_number(correlation),
    )

    metrics[1].metric(
        "Correlation strength",
        strength.title() if strength else "N/A",
    )

    metrics[2].metric(
        "Rows analyzed",
        f"{result.rows_analyzed:,}",
    )

    if correlation is not None:
        if correlation > 0:
            direction = "positive"
        elif correlation < 0:
            direction = "negative"
        else:
            direction = "no linear or monotonic association"

        st.info(
            f"The selected columns have a {strength or 'undefined'} "
            f"{direction} correlation using {result.method.title()}."
        )
    else:
        st.warning(
            "Correlation could not be calculated. "
            "There may be insufficient valid observations "
            "or one of the columns may have no variation."
        )

    st.markdown("### Relationship visualization")

    paired_values = results.get("paired_values", {})
    paired_values_included = results.get(
        "paired_values_included",
        True,
    )

    if paired_values_included:
        x_values = paired_values.get(column1.name, [])
        y_values = paired_values.get(column2.name, [])

        if x_values and y_values:
            chart_df = pd.DataFrame(
                {
                    column1.name: x_values,
                    column2.name: y_values,
                }
            )

            fig = px.scatter(
                chart_df,
                x=column1.name,
                y=column2.name,
                title=f"{column1.name} vs {column2.name}",
                opacity=0.65,
            )

            fig.update_layout(
                xaxis_title=column1.name,
                yaxis_title=column2.name,
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No valid paired observations are available.")
    else:
        st.info(
            "Scatter plot is unavailable for chunked processing "
            "because individual paired observations are not retained. "
            "The correlation result above is calculated across the dataset."
        )


def _render_numerical_categorical(result):
    """Render numerical-to-categorical relationship results."""

    results = result.results
    groups = results.get("groups", [])

    st.markdown("### Group comparison")

    st.metric(
        "Rows analyzed",
        f"{result.rows_analyzed:,}",
    )

    if not groups:
        st.info("No valid group statistics are available.")
        return

    chart_df = pd.DataFrame(groups)

    chart_df["category_label"] = chart_df["category"].astype(str)

    st.markdown("#### Group averages")

    fig = px.bar(
        chart_df,
        x="category_label",
        y="mean",
        title="Mean value by category",
        labels={
            "category_label": results.get(
                "categorical_column",
                "Category",
            ),
            "mean": "Mean",
        },
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Group statistics")

    display_df = chart_df[["category_label", "count", "mean", "median", "std"]].rename(
        columns={
            "category_label": "Category",
            "count": "Count",
            "mean": "Mean",
            "median": "Median",
            "std": "Standard deviation",
        }
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )


def _render_categorical_categorical(result):
    """Render categorical-to-categorical relationship results."""

    results = result.results

    frequency_table = results.get("frequency_table", {})
    percentage_table = results.get("percentage_table", {})

    st.markdown("### Category relationship analysis")

    st.metric(
        "Rows analyzed",
        f"{result.rows_analyzed:,}",
    )

    if not frequency_table:
        st.info("No valid category combinations are available.")
        return

    frequency_df = pd.DataFrame.from_dict(
        frequency_table,
        orient="index",
    ).fillna(0)

    percentage_df = pd.DataFrame.from_dict(
        percentage_table,
        orient="index",
    ).fillna(0)

    st.markdown("#### Frequency heatmap")

    fig = go.Figure(
        data=go.Heatmap(
            z=frequency_df.values,
            x=[str(value) for value in frequency_df.columns],
            y=[str(value) for value in frequency_df.index],
            colorscale="Blues",
            colorbar={"title": "Frequency"},
            hovertemplate=(
                "Column 1: %{x}<br>"
                "Column 2: %{y}<br>"
                "Frequency: %{z}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        xaxis_title=result.columns[0],
        yaxis_title=result.columns[1],
        title="Category combination frequencies",
    )

    st.plotly_chart(fig, use_container_width=True)

    tab_frequency, tab_percentage = st.tabs(["Frequency table", "Percentage table"])

    with tab_frequency:
        st.dataframe(
            frequency_df,
            use_container_width=True,
        )

    with tab_percentage:
        st.dataframe(
            percentage_df.round(2),
            use_container_width=True,
        )

    st.caption(
        "Percentages are calculated relative to the frequency "
        "of each category in the first selected column."
    )


def _render_relationship_result(
    result,
    column1,
    column2,
):
    """Render the appropriate relationship analysis."""

    st.divider()

    st.markdown("## Analysis Results")

    st.write(f"**Selected columns:** {column1.name} and {column2.name}")

    st.write(
        f"**Relationship type:** "
        f"{result.relationship_type.replace('_', ' ').title()}"
    )

    st.write(f"**Processing method:** {result.method.title()}")

    if result.relationship_type == "numerical_numerical":
        _render_numerical_numerical(
            result,
            column1,
            column2,
        )

    elif result.relationship_type == "numerical_categorical":
        _render_numerical_categorical(result)

    elif result.relationship_type == "categorical_categorical":
        _render_categorical_categorical(result)


def render_relationship_analysis_page() -> None:
    """Render the interactive relationship analysis page."""

    st.markdown("## Relationship Analysis")

    st.caption(
        "Explore relationships between numerical and categorical "
        "columns in your dataset."
    )

    metadata = st.session_state.get("solvix_dataset_metadata")

    if metadata is None:
        st.info("Upload a dataset before exploring relationship analysis.")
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

    if len(columns) < 2:
        st.info("At least two columns are required for relationship analysis.")
        return

    supported_columns = [
        column for column in columns if column.inferred_type in SUPPORTED_TYPES
    ]

    if len(supported_columns) < 2:
        st.info(
            "At least two supported numerical or categorical columns " "are required."
        )
        return

    column_names = [column.name for column in supported_columns]

    st.markdown("### Select columns")

    selection_columns = st.columns(2)

    selected_column1_name = selection_columns[0].selectbox(
        "First column",
        column_names,
        key="relationship_analysis_column1",
    )

    available_second_columns = [
        name for name in column_names if name != selected_column1_name
    ]

    selected_column2_name = selection_columns[1].selectbox(
        "Second column",
        available_second_columns,
        key="relationship_analysis_column2",
    )

    column_lookup = {column.name: column for column in supported_columns}

    selected_column1 = column_lookup[selected_column1_name]
    selected_column2 = column_lookup[selected_column2_name]

    relationship_type = _get_relationship_type(
        selected_column1,
        selected_column2,
    )

    st.markdown("### Analysis configuration")

    st.write(f"**First column type:** {selected_column1.inferred_type}")

    st.write(f"**Second column type:** {selected_column2.inferred_type}")

    method = "pearson"

    if relationship_type == "numerical_numerical":
        method = st.selectbox(
            "Correlation method",
            options=["pearson", "spearman"],
            format_func=lambda value: value.title(),
            key="relationship_analysis_method",
        )

    elif relationship_type == "numerical_categorical":
        st.info(
            "Numerical and categorical columns will be compared "
            "using group-level statistics."
        )

    elif relationship_type == "categorical_categorical":
        st.info(
            "Categorical columns will be compared using frequency "
            "and percentage tables."
        )

    if relationship_type is None:
        st.warning("The selected column types are not supported.")
        return

    analysis_signature = (
        metadata.dataset_id,
        metadata.active_version_id,
        selected_column1_name,
        selected_column2_name,
        method,
    )

    if st.button(
        "Run relationship analysis",
        type="primary",
        use_container_width=True,
    ):
        try:
            with st.spinner("Analyzing column relationships..."):
                result = asyncio.run(
                    analyze_dataset_relationship(
                        dataset_id=metadata.dataset_id,
                        column1=selected_column1_name,
                        column2=selected_column2_name,
                        method=method,
                    )
                )

            if result is None:
                st.session_state.pop(
                    "solvix_relationship_analysis_result",
                    None,
                )
                st.error("Dataset metadata or profiling results could not be found.")
            else:
                st.session_state["solvix_relationship_analysis_result"] = {
                    "signature": analysis_signature,
                    "result": result,
                }

        except Exception as error:
            st.error(f"Relationship analysis failed: {error}")

    stored_result = st.session_state.get("solvix_relationship_analysis_result")

    if stored_result is not None and stored_result["signature"] == analysis_signature:
        _render_relationship_result(
            stored_result["result"],
            selected_column1,
            selected_column2,
        )
