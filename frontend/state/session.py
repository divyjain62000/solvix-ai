from typing import Any

import streamlit as st


class SessionState:
    """Centralized management of SolvixAI session state."""

    CURRENT_DATASET = "current_dataset"
    CURRENT_PAGE = "solvix_current_page"

    @staticmethod
    def initialize() -> None:
        """Initialize application session state."""

        defaults = {
            SessionState.CURRENT_DATASET: None,
            SessionState.CURRENT_PAGE: "Dashboard",
        }

        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value

    @staticmethod
    def get(key: str, default: Any = None) -> Any:
        return st.session_state.get(key, default)

    @staticmethod
    def set(key: str, value: Any) -> None:
        st.session_state[key] = value

    @staticmethod
    def clear_current_dataset() -> None:
        st.session_state[SessionState.CURRENT_DATASET] = None

    @staticmethod
    def set_current_dataset(dataset: dict[str, Any]) -> None:
        st.session_state[SessionState.CURRENT_DATASET] = dataset

    @staticmethod
    def get_current_dataset() -> dict[str, Any] | None:
        return st.session_state.get(SessionState.CURRENT_DATASET)
