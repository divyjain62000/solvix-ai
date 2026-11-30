"""Shared references for function-based Streamlit pages."""

from streamlit.navigation.page import Page


_upload_page: Page | None = None


def register_upload_page(page: Page) -> None:
    """Make the current upload page available to page callbacks."""

    global _upload_page
    _upload_page = page


def get_upload_page() -> Page:
    """Return the upload page registered by the application entry point."""

    if _upload_page is None:
        raise RuntimeError("The upload page has not been registered.")
    return _upload_page
