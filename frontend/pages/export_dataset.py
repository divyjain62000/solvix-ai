"""Dataset export workspace for SolvixAI."""

import asyncio
from pathlib import Path

import streamlit as st

from backend.application.dataset_export_workflow import (
    create_csv_export,
    get_dataset_export_context,
)


def render_export_dataset_page() -> None:
    """Render the dataset export workspace."""

    session_metadata = st.session_state.get("solvix_dataset_metadata")

    if session_metadata is None:
        st.info("Upload a dataset before exporting it.")
        return

    try:
        metadata, versions = asyncio.run(
            get_dataset_export_context(session_metadata.dataset_id)
        )

    except Exception as exc:
        st.error(f"Unable to retrieve dataset versions: {exc}")
        return

    if metadata is None:
        st.warning("The selected dataset could not be found.")
        return

    # Keep the current session metadata synchronized.
    st.session_state["solvix_dataset_metadata"] = metadata

    if not versions:
        st.warning("No dataset versions are available for export.")
        return

    st.markdown("### Dataset information")

    info_col1, info_col2, info_col3 = st.columns(3)

    with info_col1:
        st.metric("Dataset", metadata.filename)

    with info_col2:
        st.metric(
            "Active version",
            metadata.active_version_id or "Not available",
        )

    with info_col3:
        st.metric(
            "Available versions",
            len(versions),
        )

    st.markdown("---")

    st.markdown("### Select dataset version")

    active_version_id = metadata.active_version_id

    active_index = next(
        (
            index
            for index, version in enumerate(versions)
            if version.version_id == active_version_id
        ),
        len(versions) - 1,
    )

    selected_version = st.selectbox(
        "Dataset version",
        options=versions,
        index=active_index,
        format_func=lambda version: (
            f"Version {version.version_number} "
            f"({version.version_id})"
            + (" — Active" if version.version_id == active_version_id else "")
        ),
        key=f"solvix_export_version_{metadata.dataset_id}",
    )

    version_col1, version_col2 = st.columns(2)

    with version_col1:
        st.metric(
            "Selected version",
            selected_version.version_id,
        )

    with version_col2:
        st.metric(
            "Version number",
            selected_version.version_number,
        )

    if selected_version.description:
        st.caption(f"Version description: {selected_version.description}")

    st.markdown("---")

    st.markdown("### Export format")

    st.selectbox(
        "File format",
        options=["CSV"],
        index=0,
        disabled=True,
        help="CSV export is currently supported.",
    )

    st.markdown("### Export options")

    st.checkbox(
        "Include column headers",
        value=True,
        disabled=True,
        help="Column headers are included in CSV exports.",
    )

    st.checkbox(
        "Export the complete selected version",
        value=True,
        disabled=True,
        help="The complete selected dataset version will be exported.",
    )

    st.markdown("---")

    export_key = (
        metadata.dataset_id,
        selected_version.version_id,
    )

    stored_export_key = st.session_state.get("solvix_export_key")

    if stored_export_key != export_key:
        st.session_state.pop("solvix_export_payload", None)
        st.session_state.pop("solvix_export_filename", None)
        st.session_state.pop("solvix_export_key", None)

    if st.button(
        "Prepare CSV export",
        type="primary",
        use_container_width=True,
        key="solvix_prepare_csv_export",
    ):
        try:
            with st.spinner("Preparing your CSV file..."):

                ingestion_config = metadata.ingestion_config or {}

                chunk_size = ingestion_config.get(
                    "chunk_size",
                    100_000,
                )

                csv_data = create_csv_export(
                    dataset_id=metadata.dataset_id,
                    version_id=selected_version.version_id,
                    processing_mode=metadata.processing_mode,
                    chunk_size=chunk_size,
                )

                filename_stem = Path(metadata.filename).stem

                export_filename = (
                    f"{filename_stem}_" f"{selected_version.version_id}.csv"
                )

                st.session_state["solvix_export_payload"] = csv_data
                st.session_state["solvix_export_filename"] = export_filename
                st.session_state["solvix_export_key"] = export_key

            st.success("Your CSV export is ready.")

        except Exception as exc:
            st.error(f"Failed to prepare CSV export: {exc}")

    if (
        st.session_state.get("solvix_export_key") == export_key
        and st.session_state.get("solvix_export_payload") is not None
    ):
        st.download_button(
            label="Download CSV",
            data=st.session_state["solvix_export_payload"],
            file_name=st.session_state["solvix_export_filename"],
            mime="text/csv",
            type="primary",
            use_container_width=True,
            key="solvix_download_csv",
        )

    if metadata.processing_mode == "chunked":
        st.caption(
            "This dataset uses chunked processing. "
            "Its data is read in chunks while preparing the export."
        )

    st.caption(
        "Exporting a version does not modify the original dataset, "
        "version history, or active version."
    )
