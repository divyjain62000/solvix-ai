
import streamlit as st


def render_file_uploader():
    """Render a reusable CSV file uploader."""

    return st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        accept_multiple_files=False,
        help="Upload a CSV dataset for analysis and cleaning.",
        key="dataset_file_uploader",
    )
