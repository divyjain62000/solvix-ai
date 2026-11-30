"""Reusable page-header component."""

import streamlit as st


def render_header(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div style="margin-bottom: 1.8rem;">
            <div style="font-size: 2rem; font-weight: 750; color: #111827;">
                {title}
            </div>
            <div style="font-size: 0.95rem; color: #6B7280; margin-top: 0.5rem;">
                {description}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
