"""Dataset overview page."""

import asyncio

import streamlit as st

from backend.application.dataset_overview_workflow import (
    get_dataset_profile,
)


def format_bytes(size: int) -> str:
    """Format bytes into a readable size."""

    if size < 1024:
        return f"{size} B"

    if size < 1024**2:
        return f"{size / 1024:.2f} KB"

    if size < 1024**3:
        return f"{size / (1024**2):.2f} MB"

    return f"{size / (1024**3):.2f} GB"


def render_overview_page() -> None:
    """Render the overview of the active dataset."""

    metadata = st.session_state.get("solvix_dataset_metadata")

    if metadata is None:
        st.info("No dataset available. Upload a CSV file first.")
        return

    dataset_id = metadata.dataset_id
    version_id = metadata.active_version_id

    cache_key = f"solvix_profile_{dataset_id}_{version_id}"

    profile = st.session_state.get(cache_key)

    if profile is None:
        try:
            with st.spinner("Loading dataset profile..."):
                profile = asyncio.run(
                    get_dataset_profile(
                        dataset_id=dataset_id,
                        version_id=version_id,
                    )
                )

            if profile is None:
                st.error(
                    "No profiling result was found for the active " "dataset version."
                )
                return

            st.session_state[cache_key] = profile

        except Exception:
            st.error(
                "Unable to retrieve the dataset profile. "
                "Check the application logs for details."
            )
            return

    # Dataset information
    st.markdown("### Dataset information")

    info_col1, info_col2, info_col3 = st.columns(3)

    with info_col1:
        st.write("**Filename**")
        st.write(metadata.filename)

    with info_col2:
        st.write("**Active version**")
        st.write(version_id)

    with info_col3:
        st.write("**Processing mode**")
        st.write(metadata.processing_mode)

    st.divider()

    # Dataset metrics
    st.markdown("### Dataset summary")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total rows", f"{profile.total_rows:,}")

    with col2:
        st.metric("Total columns", f"{profile.total_columns:,}")

    with col3:
        st.metric(
            "Missing values",
            f"{profile.total_missing_values:,}",
        )

    with col4:
        st.metric("Duplicate rows", f"{profile.duplicate_rows:,}")

    memory_col1, memory_col2 = st.columns(2)

    with memory_col1:
        st.metric(
            "Memory usage",
            format_bytes(profile.memory_usage_bytes),
        )

    with memory_col2:
        st.metric(
            "Original file size",
            format_bytes(metadata.file_size_bytes),
        )

    st.divider()

    # Column summary
    st.markdown("### Column summary")

    if not profile.columns:
        st.info("No column profiling information is available.")
        return

    column_data = [
        {
            "Column": column.name,
            "Data type": column.data_type,
            "Inferred type": column.inferred_type,
            "Missing values": column.missing_values,
            "Missing (%)": round(column.missing_percentage, 2),
            "Unique values": column.unique_values,
        }
        for column in profile.columns
    ]

    st.dataframe(
        column_data,
        use_container_width=True,
        hide_index=True,
    )
