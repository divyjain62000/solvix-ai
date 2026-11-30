"""Sidebar navigation for SolvixAI."""

import html

import streamlit as st

PAGES = {
    "Dashboard": "⌂",
    "Upload Dataset": "↑",
    "Dataset Overview": "▤",
    "Data Quality": "◈",
    "Statistical Analysis": "▥",
    "Relationship Analysis": "⌘",
    "Data Cleaning": "✦",
    "Export Dataset": "↓",
}


def render_sidebar() -> str:
    """Render the application sidebar and return the selected page."""

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.4rem 0.8rem 1.6rem 0.8rem;">
                <div style="display:flex;align-items:center;gap:0.7rem;">
                    <div style="
                        width:2.5rem;height:2.5rem;display:flex;
                        align-items:center;justify-content:center;
                        border-radius:0.8rem;background:#6366F1;
                        color:white;font-size:1.3rem;font-weight:800;">
                        S
                    </div>
                    <div>
                        <div style="
                            font-size:1.25rem;font-weight:750;
                            color:#FFFFFF;letter-spacing:-0.03em;">
                            SolvixAI
                        </div>
                        <div style="font-size:0.72rem;color:#9CA3AF;">
                            Data Intelligence
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="
                padding:0 0.8rem 0.5rem;color:#9CA3AF;
                font-size:0.7rem;font-weight:700;letter-spacing:0.08em;">
                WORKSPACE
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=list(PAGES.keys()),
            format_func=lambda page: f"{PAGES[page]}   {page}",
            label_visibility="collapsed",
            key="solvix_current_page",
        )

        st.markdown(
            "<div style='height:2rem;'></div>",
            unsafe_allow_html=True,
        )

        metadata = st.session_state.get("solvix_dataset_metadata")

        if metadata is not None:
            filename = html.escape(str(metadata.filename))
            dataset_id = html.escape(str(metadata.dataset_id)[:16])
        else:
            filename = "No dataset selected"
            dataset_id = ""

        if dataset_id:
            dataset_details = f"""
                <div style="
                    font-size:0.85rem;font-weight:600;color:#E5E7EB;
                    overflow-wrap:anywhere;">
                    {filename}
                </div>
                <div style="
                    font-size:0.7rem;color:#9CA3AF;margin-top:0.4rem;">
                    ID: {dataset_id}...
                </div>
            """
        else:
            dataset_details = """
                <div style="font-size:0.85rem;color:#E5E7EB;">
                    No dataset selected
                </div>
                <div style="
                    font-size:0.75rem;color:#9CA3AF;margin-top:0.4rem;">
                    Upload a CSV to get started
                </div>
            """

        st.html(f"""
            <div style="
                margin:0.5rem 0.4rem;
                padding:1rem;
                border:1px solid #374151;
                border-radius:0.85rem;
                background:#1F2937;">
                <div style="
                    font-size:0.75rem;
                    color:#9CA3AF;
                    margin-bottom:0.5rem;">
                    CURRENT DATASET
                </div>
                {dataset_details}
            </div>
            """)

        st.markdown(
            """
            <div style="
                padding:1.5rem 0.8rem 0.5rem;color:#6B7280;
                font-size:0.72rem;">
                SolvixAI V1
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected_page
