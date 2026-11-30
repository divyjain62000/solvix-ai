"""Frontend access to application-layer services."""

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

import streamlit as st

from backend.application.dataset_ingestion_service import DatasetIngestionService


ResultT = TypeVar("ResultT")


@st.cache_resource(show_spinner=False)
def get_dataset_ingestion_service() -> DatasetIngestionService:
    """Return the shared, stateless ingestion workflow service."""

    return DatasetIngestionService()


def run_application_task(
    task: Coroutine[Any, Any, ResultT],
) -> ResultT:
    """Run an application-layer coroutine from Streamlit's synchronous page."""

    return asyncio.run(task)
