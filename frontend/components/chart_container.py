"""Reusable chart container component."""

import streamlit as st


def chart_container(title: str) -> None:
    st.markdown(f"### {title}")
