"""SolvixAI application entry point."""

from pathlib import Path

import streamlit as st

from frontend.components.sidebar import render_sidebar
from frontend.pages.overview import render_overview_page
from frontend.pages.upload import render_upload_page
from frontend.pages.quality import render_quality_page
from frontend.pages.statistical_analysis import (
    render_statistical_analysis_page,
)
from frontend.pages.relationship_analysis import (
    render_relationship_analysis_page,
)
from frontend.pages.data_cleaning import render_data_cleaning_page
from frontend.pages.export_dataset import render_export_dataset_page

# ---------------------------------------------------------
# Application configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="SolvixAI",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        [data-testid="stSidebarNav"] {
            display: none;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Load global styles
# ---------------------------------------------------------

STYLESHEET_PATH = Path(__file__).parent / "assets" / "styles.css"

if STYLESHEET_PATH.exists():
    st.markdown(
        f"<style>{STYLESHEET_PATH.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# Navigation helpers
# ---------------------------------------------------------


def navigate_to_page(page: str) -> None:
    """Navigate using the sidebar radio widget."""

    st.session_state["solvix_current_page"] = page


selected_page = render_sidebar()


# ---------------------------------------------------------
# Page header
# ---------------------------------------------------------

PAGE_DETAILS = {
    "Dashboard": (
        "Your data analysis workspace",
        "Understand your datasets and discover insights.",
    ),
    "Upload Dataset": (
        "Upload your dataset",
        "Bring your CSV data into SolvixAI for analysis.",
    ),
    "Dataset Overview": (
        "Dataset overview",
        "Explore the structure and summary of your dataset.",
    ),
    "Data Quality": (
        "Data quality",
        "Identify missing values, duplicates, and data issues.",
    ),
    "Statistical Analysis": (
        "Statistical analysis",
        "Explore distributions and descriptive statistics.",
    ),
    "Relationship Analysis": (
        "Relationship analysis",
        "Discover relationships between dataset columns.",
    ),
    "Data Cleaning": (
        "Data cleaning",
        "Configure and apply data preparation operations.",
    ),
    "Export Dataset": (
        "Export dataset",
        "Review and download your prepared dataset.",
    ),
}

page_title, page_description = PAGE_DETAILS[selected_page]

st.markdown(
    f"""
    <div style="margin-bottom: 1.8rem;">
        <div style="
            font-size: 0.75rem;
            font-weight: 600;
            color: #6366F1;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.5rem;
        ">
            SOLVIXAI / {selected_page.upper()}
        </div>
        <div style="
            font-size: 2rem;
            font-weight: 750;
            color: #111827;
            letter-spacing: -0.04em;
            line-height: 1.2;
        ">
            {page_title}
        </div>
        <div style="
            font-size: 0.95rem;
            color: #6B7280;
            margin-top: 0.6rem;
        ">
            {page_description}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Dashboard
# ---------------------------------------------------------

if selected_page == "Dashboard":

    st.markdown(
        """
        <div style="
            background: linear-gradient(110deg, #EEF2FF 0%, #F5F3FF 100%);
            border: 1px solid #E0E7FF;
            border-radius: 1.2rem;
            padding: 2rem;
            margin-bottom: 1.8rem;
        ">
            <div style="
                font-size: 1.5rem;
                font-weight: 750;
                color: #1E1B4B;
                letter-spacing: -0.03em;
            ">
                Turn your data into insights.
            </div>
            <div style="
                font-size: 0.95rem;
                color: #4B5563;
                max-width: 600px;
                line-height: 1.7;
                margin-top: 0.7rem;
            ">
                Explore data quality, understand distributions, discover
                relationships, and prepare datasets for analysis.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Get started")

    left, right = st.columns([1.2, 1], gap="large")

    metadata = st.session_state.get("solvix_dataset_metadata")

    with left:
        st.markdown(
            """
            <div class="solvix-card">
                <div style="
                    font-size: 1.5rem;
                    margin-bottom: 1rem;
                    color: #6366F1;
                ">
                    ↑
                </div>
                <div class="solvix-card-title">
                    Upload a dataset
                </div>
                <div class="solvix-card-description">
                    Start by uploading a CSV file. SolvixAI will profile
                    your data and prepare it for exploratory analysis.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.button(
            "Upload Dataset",
            type="primary",
            use_container_width=True,
            on_click=navigate_to_page,
            args=("Upload Dataset",),
        )

    with right:
        st.markdown(
            """
            <div class="solvix-card">
                <div style="
                    font-size: 1.5rem;
                    margin-bottom: 1rem;
                    color: #6366F1;
                ">
                    ◈
                </div>
                <div class="solvix-card-title">
                    Explore your data
                </div>
                <div class="solvix-card-description">
                    Review statistics, identify data quality issues,
                    and discover relationships between columns.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.button(
            "Explore Dataset",
            use_container_width=True,
            disabled=metadata is None,
            help=(
                "Upload a dataset first."
                if metadata is None
                else "Open your dataset overview."
            ),
            on_click=navigate_to_page,
            args=("Dataset Overview",),
        )

    st.markdown(
        "<div style='height: 1.5rem;'></div>",
        unsafe_allow_html=True,
    )

    st.markdown("### Your workspace")

    if metadata is None:
        st.info(
            "No dataset has been uploaded yet. "
            "Upload a CSV file to begin your analysis."
        )
    else:
        st.success(f"Current dataset: {metadata.filename}")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Active version",
                metadata.active_version_id,
            )

        with col2:
            st.metric(
                "Processing mode",
                metadata.processing_mode,
            )

        with col3:
            st.metric(
                "File size",
                f"{metadata.file_size_bytes / (1024 * 1024):.2f} MB",
            )


# ---------------------------------------------------------
# Upload Dataset
# ---------------------------------------------------------

elif selected_page == "Upload Dataset":
    render_upload_page()


# ---------------------------------------------------------
# Dataset Overview
# ---------------------------------------------------------

elif selected_page == "Dataset Overview":
    render_overview_page()


# ---------------------------------------------------------
# Data Quality
# ---------------------------------------------------------

elif selected_page == "Data Quality":
    render_quality_page()


# ---------------------------------------------------------
# Statistical Analysis
# ---------------------------------------------------------

elif selected_page == "Statistical Analysis":
    render_statistical_analysis_page()


# ---------------------------------------------------------
# Relationship Analysis
# ---------------------------------------------------------

elif selected_page == "Relationship Analysis":
    render_relationship_analysis_page()


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------

elif selected_page == "Data Cleaning":
    render_data_cleaning_page()


# ---------------------------------------------------------
# Export Dataset
# ---------------------------------------------------------

elif selected_page == "Export Dataset":
    render_export_dataset_page()
