"""Reusable data-table component."""

from collections.abc import Sequence
from typing import Any

import pandas as pd
import streamlit as st


def render_data_table(
    data: pd.DataFrame | Sequence[dict[str, Any]],
    *,
    height: int | None = None,
) -> None:
    dataframe = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    st.dataframe(dataframe, use_container_width=True, height=height)
