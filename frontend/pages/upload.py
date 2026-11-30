"""Dataset upload page and backend ingestion integration."""

import asyncio
import logging
import tempfile
from pathlib import Path

import streamlit as st

from backend.application.dataset_ingestion_workflow import (
    ingest_dataset,
)

logger = logging.getLogger(__name__)


def render_upload_page() -> None:
    """Render the dataset upload and ingestion workflow."""

    st.markdown("### Select your dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Currently, only CSV files are supported.",
        key="dataset_upload",
    )

    if uploaded_file is None:
        st.info("Upload a CSV file to get started.")
        return

    original_filename = uploaded_file.name

    st.markdown("#### File details")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Filename**")
        st.write(original_filename)

    with col2:
        st.write("**File size**")
        st.write(f"{uploaded_file.size / (1024 * 1024):.2f} MB")

    if st.button(
        "Upload and process dataset",
        type="primary",
        use_container_width=True,
        key="process_dataset_button",
    ):
        safe_filename = Path(original_filename.replace("\\", "/")).name

        if Path(safe_filename).suffix.lower() != ".csv":
            st.error("Please upload a valid CSV file.")
            return

        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir) / safe_filename

                temp_path.write_bytes(uploaded_file.getvalue())

                with st.spinner("Uploading, processing, and profiling dataset..."):
                    metadata = asyncio.run(ingest_dataset(temp_path))

            st.session_state["solvix_dataset_metadata"] = metadata

            st.success("Dataset uploaded and processed successfully!")

            st.markdown("### Ingestion summary")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "File size",
                    f"{metadata.file_size_bytes / (1024 * 1024):.2f} MB",
                )

            with col2:
                st.metric(
                    "Processing mode",
                    metadata.processing_mode,
                )

            with col3:
                st.metric(
                    "Active version",
                    metadata.active_version_id,
                )

            st.markdown("**Dataset ID**")
            st.code(metadata.dataset_id)

            st.markdown("**Original filename**")
            st.write(metadata.filename)

            st.info(
                "Initial profiling has also completed. "
                "You can now explore your dataset."
            )

        except Exception:
            logger.exception("Dataset ingestion failed")

            st.error(
                "Dataset ingestion failed. "
                "Please check the application logs for details."
            )
