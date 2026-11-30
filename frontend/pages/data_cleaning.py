"""Data cleaning workspace for SolvixAI."""

import asyncio

import pandas as pd
import streamlit as st

from backend.application.outlier_analysis_workflow import (
    analyze_dataset_outliers,
)

PREVIEW_ROW_LIMIT = 10


def get_numerical_columns(profile) -> list[str]:
    """Return numerical columns from the dataset profile."""

    return [
        column.name for column in profile.columns if column.inferred_type == "numerical"
    ]


def collect_cleaned_preview(result, limit: int = PREVIEW_ROW_LIMIT) -> pd.DataFrame:
    """Collect a small cleaned sample while fully consuming chunked results."""

    if result.dataframe is not None:
        return result.dataframe.head(limit).copy()

    preview_chunks = []
    collected_rows = 0

    if result.chunks is not None:
        for chunk in result.chunks:
            remaining_rows = limit - collected_rows

            if remaining_rows > 0:
                sample = chunk.head(remaining_rows)

                if not sample.empty:
                    preview_chunks.append(sample.copy())
                    collected_rows += len(sample)

    if not preview_chunks:
        return pd.DataFrame()

    return pd.concat(preview_chunks, axis=0)


def render_outlier_detection(
    dataset_id: str,
    version_id: str,
    numerical_columns: list[str],
) -> None:
    """Render outlier detection functionality."""

    st.markdown("### Outlier detection")

    st.caption("Identify unusual numerical values without modifying your dataset.")

    method_label = st.selectbox(
        "Detection method",
        ["Interquartile Range (IQR)", "Z-Score"],
        key="detection_method",
    )

    method = "iqr" if method_label == "Interquartile Range (IQR)" else "zscore"

    selected_columns = st.multiselect(
        "Numerical columns to analyze",
        options=numerical_columns,
        default=numerical_columns,
        key="detection_columns",
    )

    st.caption(
        f"{len(selected_columns)} of {len(numerical_columns)} "
        "numerical columns selected."
    )

    if st.button(
        "Analyze outliers",
        type="primary",
        use_container_width=True,
        disabled=not selected_columns,
        key="analyze_outliers",
    ):
        try:
            with st.spinner("Analyzing outliers..."):
                result = asyncio.run(
                    analyze_dataset_outliers(
                        dataset_id=dataset_id,
                        version_id=version_id,
                        method=method,
                        columns=selected_columns,
                    )
                )

            st.session_state["solvix_outlier_analysis_result"] = result

            st.session_state["solvix_outlier_analysis_key"] = (
                dataset_id,
                version_id,
                method,
                tuple(selected_columns),
            )

            st.success("Outlier analysis completed.")

        except Exception as error:
            st.error(f"Outlier analysis failed: {error}")
            return

    result = st.session_state.get("solvix_outlier_analysis_result")

    result_key = st.session_state.get("solvix_outlier_analysis_key")

    expected_key = (
        dataset_id,
        version_id,
        method,
        tuple(selected_columns),
    )

    if result is None or result_key != expected_key:
        return

    st.divider()
    st.markdown("### Analysis summary")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Columns analyzed", len(result.columns))

    metric2.metric("Columns with outliers", result.columns_with_outliers)

    metric3.metric(
        "Total outlier values",
        f"{result.total_outlier_values:,}",
    )

    st.markdown("### Column-wise outlier results")

    rows = [
        {
            "Column": column.column_name,
            "Valid values": column.total_values,
            "Outlier values": column.outlier_count,
            "Outlier percentage (%)": round(
                column.outlier_percentage,
                2,
            ),
            "Lower boundary": column.lower_bound,
            "Upper boundary": column.upper_bound,
            "Status": ("Outliers found" if column.outlier_count > 0 else "No outliers"),
        }
        for column in result.columns
    ]

    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("### Column details")

    if not result.columns:
        st.info("No columns were available for analysis.")
        return

    selected_detail_column = st.selectbox(
        "Select a column",
        options=[column.column_name for column in result.columns],
        key="detection_detail_column",
    )

    selected_result = next(
        column
        for column in result.columns
        if column.column_name == selected_detail_column
    )

    detail1, detail2, detail3 = st.columns(3)

    detail1.metric(
        "Outlier count",
        f"{selected_result.outlier_count:,}",
    )

    detail2.metric(
        "Outlier percentage",
        f"{selected_result.outlier_percentage:.2f}%",
    )

    detail3.metric(
        "Valid values",
        f"{selected_result.total_values:,}",
    )

    lower, upper = st.columns(2)

    with lower:
        st.markdown("**Lower boundary**")
        st.write(selected_result.lower_bound)

    with upper:
        st.markdown("**Upper boundary**")
        st.write(selected_result.upper_bound)

    st.info(
        "Values outside the calculated boundaries are counted as "
        "outliers. No dataset values have been modified."
    )


def render_cleaning_panel(
    *,
    dataset_id: str,
    version_id: str,
    panel_key: str,
    title: str,
    description: str,
    cleaning_options: dict,
) -> None:
    """Render cleaning preview, comparison, and apply controls."""

    from backend.application.dataset_cleaning_workflow import (
        get_dataset_cleaning_preview,
        prepare_dataset_cleaning,
    )

    st.markdown(f"### {title}")
    st.caption(description)

    config_key = repr(
        sorted(
            (
                key,
                tuple(value) if isinstance(value, list) else value,
            )
            for key, value in cleaning_options.items()
        )
    )

    preview_key = (
        dataset_id,
        version_id,
        config_key,
    )

    preview_state_key = f"{panel_key}_preview"
    preview_config_key = f"{panel_key}_preview_key"
    confirm_key = f"{panel_key}_confirm"

    selected_columns = cleaning_options.get("columns_to_clean")

    preview_disabled = isinstance(selected_columns, list) and not selected_columns

    if (
        cleaning_options.get("missing_value_strategy") == "constant"
        and cleaning_options.get("missing_value_constant") is None
    ):
        preview_disabled = True

    if st.button(
        "Preview cleaning",
        type="primary",
        use_container_width=True,
        disabled=preview_disabled,
        key=f"{panel_key}_preview_button",
    ):
        try:
            with st.spinner("Preparing before-and-after preview..."):

                # Retrieve original dataset sample.
                original_sample = asyncio.run(
                    get_dataset_cleaning_preview(
                        dataset_id=dataset_id,
                        version_id=version_id,
                        limit=PREVIEW_ROW_LIMIT,
                    )
                )

                # Generate the cleaned result.
                result = asyncio.run(
                    prepare_dataset_cleaning(
                        dataset_id=dataset_id,
                        version_id=version_id,
                        **cleaning_options,
                    )
                )

                # Consume the complete result while retaining only
                # the first few rows for display.
                cleaned_sample = collect_cleaned_preview(
                    result,
                    limit=PREVIEW_ROW_LIMIT,
                )

                summary = result.summary

            st.session_state[preview_state_key] = {
                "original_sample": original_sample,
                "cleaned_sample": cleaned_sample,
                "summary": summary,
            }

            st.session_state[preview_config_key] = preview_key

            # Require confirmation again after every new preview.
            st.session_state.pop(confirm_key, None)

            st.success("Before-and-after preview completed.")

        except Exception as error:
            st.error(f"Preview failed: {error}")
            return

    preview_data = st.session_state.get(preview_state_key)

    saved_preview_key = st.session_state.get(preview_config_key)

    if saved_preview_key != preview_key:
        # A changed configuration invalidates the old preview.
        st.session_state.pop(confirm_key, None)

        st.info("Configure your cleaning options and click Preview cleaning.")
        return

    if preview_data is None:
        st.info("Configure your cleaning options and click Preview cleaning.")
        return

    original_sample = preview_data["original_sample"]
    cleaned_sample = preview_data["cleaned_sample"]
    summary = preview_data["summary"]

    # ---------------------------------------------------------
    # Before-and-after data comparison
    # ---------------------------------------------------------

    st.divider()
    st.markdown("#### Before-and-after data preview")

    st.caption(
        f"Showing up to {PREVIEW_ROW_LIMIT} rows from the original "
        "and cleaned datasets."
    )

    before_tab, after_tab = st.tabs(
        [
            "Before cleaning",
            "After cleaning",
        ]
    )

    with before_tab:
        st.markdown("**Original dataset sample**")

        if original_sample.empty:
            st.info("The original dataset contains no rows.")
        else:
            st.dataframe(
                original_sample,
                use_container_width=True,
                hide_index=True,
            )

    with after_tab:
        st.markdown("**Cleaned dataset sample**")

        if cleaned_sample.empty:
            st.info("No rows remain in the cleaned dataset sample.")
        else:
            st.dataframe(
                cleaned_sample,
                use_container_width=True,
                hide_index=True,
            )

    # ---------------------------------------------------------
    # Cleaning summary
    # ---------------------------------------------------------

    st.divider()
    st.markdown("#### Preview summary")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Original rows",
            f"{summary.original_rows:,}",
        )

        st.metric(
            "Original columns",
            f"{summary.original_columns:,}",
        )

    with col2:
        st.metric(
            "Final rows",
            f"{summary.final_rows:,}",
        )

        st.metric(
            "Final columns",
            f"{summary.final_columns:,}",
        )

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Rows removed",
        f"{summary.total_rows_removed:,}",
    )

    metric2.metric(
        "Values changed",
        f"{summary.total_values_changed:,}",
    )

    metric3.metric(
        "Operations performed",
        len(summary.operation_results),
    )

    # ---------------------------------------------------------
    # Operation details
    # ---------------------------------------------------------

    st.markdown("#### Operation details")

    operation_rows = [
        {
            "Operation": operation.operation_type,
            "Description": operation.description,
            "Affected columns": ", ".join(operation.affected_columns),
            "Rows removed": operation.rows_removed,
            "Values changed": operation.values_changed,
        }
        for operation in summary.operation_results
    ]

    if operation_rows:
        st.dataframe(
            pd.DataFrame(operation_rows),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No cleaning operations were recorded.")

    # ---------------------------------------------------------
    # Apply cleaning
    # ---------------------------------------------------------

    st.divider()
    st.markdown("#### Apply cleaning")

    st.warning(
        "Applying cleaning creates a new dataset version. "
        "Your previous version will be preserved."
    )

    confirmed = st.checkbox(
        "I have reviewed the before-and-after preview and want to apply cleaning.",
        key=confirm_key,
    )

    if st.button(
        "Apply cleaning and create version",
        type="primary",
        use_container_width=True,
        disabled=not confirmed,
        key=f"{panel_key}_apply_button",
    ):
        try:
            from backend.application.dataset_versioning_workflow import (
                persist_cleaning_result,
            )

            with st.spinner("Applying cleaning and creating a new version..."):

                # Generate a fresh result because the preview result
                # may already have been consumed.
                result = asyncio.run(
                    prepare_dataset_cleaning(
                        dataset_id=dataset_id,
                        version_id=version_id,
                        **cleaning_options,
                    )
                )

                persisted_result = asyncio.run(
                    persist_cleaning_result(
                        cleaning_result=result,
                        parent_version_id=version_id,
                        description=title,
                    )
                )

            new_version_id = persisted_result.version_id

            if not new_version_id:
                raise RuntimeError("The versioning workflow returned no version ID.")

            metadata = st.session_state["solvix_dataset_metadata"]

            metadata.active_version_id = new_version_id

            st.session_state["solvix_dataset_metadata"] = metadata

            # Refresh the profile for the newly created version.
            try:
                from backend.application.dataset_overview_workflow import (
                    get_dataset_profile,
                )

                new_profile = asyncio.run(
                    get_dataset_profile(
                        dataset_id=dataset_id,
                        version_id=new_version_id,
                    )
                )

                if new_profile is not None:
                    new_profile_key = f"solvix_profile_{dataset_id}_{new_version_id}"

                    st.session_state[new_profile_key] = new_profile

            except Exception as profile_error:
                st.warning(
                    "The new version was created, but its profile "
                    f"could not be refreshed: {profile_error}"
                )

            # Clear previous analysis and cleaning previews.
            keys_to_clear = [
                "solvix_outlier_analysis_result",
                "solvix_outlier_analysis_key",
                "solvix_treatment_preview",
                "solvix_treatment_preview_key",
                "missing_values_preview",
                "missing_values_preview_key",
                "duplicate_removal_preview",
                "duplicate_removal_preview_key",
                "outlier_treatment_preview",
                "outlier_treatment_preview_key",
                "missing_values_confirm",
                "duplicate_removal_confirm",
                "outlier_treatment_confirm",
            ]

            for key in keys_to_clear:
                st.session_state.pop(key, None)

            st.success(
                f"Cleaning completed successfully. " f"Active version: {new_version_id}"
            )

            st.rerun()

        except Exception as error:
            st.error(f"Failed to apply cleaning: {error}")


def render_missing_values_panel(
    dataset_id: str,
    version_id: str,
    all_columns: list[str],
    numerical_columns: list[str],
) -> None:
    """Render missing-value cleaning controls."""

    st.markdown("### Missing value handling")

    st.caption("Choose how missing values should be handled in your dataset.")

    strategy = st.selectbox(
        "Missing value strategy",
        [
            "Drop rows",
            "Mean",
            "Median",
            "Mode",
            "Constant",
        ],
        key="missing_value_strategy",
    )

    strategy_map = {
        "Drop rows": "drop",
        "Mean": "mean",
        "Median": "median",
        "Mode": "mode",
        "Constant": "constant",
    }

    if strategy in ("Mean", "Median"):
        available_columns = numerical_columns
        default_columns = numerical_columns

        st.caption("Only numerical columns are available for this strategy.")
    else:
        available_columns = all_columns
        default_columns = all_columns

    selected_columns = st.multiselect(
        "Columns to handle",
        options=available_columns,
        default=default_columns,
        key=f"missing_value_columns_{strategy.lower().replace(' ', '_')}",
    )

    constant_value = None

    if strategy == "Constant":
        raw_constant = st.text_input(
            "Replacement value",
            value="0",
            key="missing_value_constant",
        )

        if raw_constant.strip():
            try:
                constant_value = int(raw_constant)
            except ValueError:
                try:
                    constant_value = float(raw_constant)
                except ValueError:
                    constant_value = raw_constant

    render_cleaning_panel(
        dataset_id=dataset_id,
        version_id=version_id,
        panel_key="missing_values",
        title="Missing value cleaning",
        description="Handle missing values in the selected columns.",
        cleaning_options={
            "handle_missing_values": True,
            "missing_value_strategy": strategy_map[strategy],
            "missing_value_constant": constant_value,
            "remove_duplicates": False,
            "handle_outliers": False,
            "columns_to_clean": selected_columns,
        },
    )


def render_duplicate_panel(
    dataset_id: str,
    version_id: str,
) -> None:
    """Render duplicate removal controls."""

    st.markdown("### Duplicate removal")

    st.caption("Remove duplicate rows while preserving the occurrence you choose.")

    keep_option = st.radio(
        "Which duplicate occurrence should be kept?",
        [
            "First occurrence",
            "Last occurrence",
        ],
        horizontal=True,
        key="duplicate_keep_option",
    )

    duplicate_keep = "first" if keep_option == "First occurrence" else "last"

    render_cleaning_panel(
        dataset_id=dataset_id,
        version_id=version_id,
        panel_key="duplicate_removal",
        title="Duplicate cleaning",
        description="Remove duplicate rows from the dataset.",
        cleaning_options={
            "handle_missing_values": False,
            "remove_duplicates": True,
            "duplicate_keep": duplicate_keep,
            "handle_outliers": False,
            "columns_to_clean": None,
        },
    )


def render_outlier_treatment_panel(
    dataset_id: str,
    version_id: str,
    numerical_columns: list[str],
) -> None:
    """Render outlier treatment controls."""

    st.markdown("### Outlier treatment")

    st.caption("Cap extreme values or remove rows containing outliers.")

    method_label = st.selectbox(
        "Detection method",
        [
            "Interquartile Range (IQR)",
            "Z-Score",
        ],
        key="cleaning_outlier_method",
    )

    method = "iqr" if method_label == "Interquartile Range (IQR)" else "zscore"

    action_label = st.radio(
        "Treatment action",
        [
            "Cap outliers",
            "Remove rows containing outliers",
        ],
        horizontal=True,
        key="cleaning_outlier_action",
    )

    action = "cap" if action_label == "Cap outliers" else "remove"

    selected_columns = st.multiselect(
        "Numerical columns to clean",
        options=numerical_columns,
        default=numerical_columns,
        key="cleaning_outlier_columns",
    )

    if method == "iqr":
        iqr_multiplier = st.number_input(
            "IQR multiplier",
            min_value=0.1,
            max_value=5.0,
            value=1.5,
            step=0.1,
            key="cleaning_iqr_multiplier",
        )

        zscore_threshold = 3.0

    else:
        zscore_threshold = st.number_input(
            "Z-Score threshold",
            min_value=0.5,
            max_value=5.0,
            value=3.0,
            step=0.1,
            key="cleaning_zscore_threshold",
        )

        iqr_multiplier = 1.5

    render_cleaning_panel(
        dataset_id=dataset_id,
        version_id=version_id,
        panel_key="outlier_treatment",
        title="Outlier cleaning",
        description="Apply the selected outlier treatment to numerical columns.",
        cleaning_options={
            "handle_missing_values": False,
            "remove_duplicates": False,
            "handle_outliers": True,
            "outlier_method": method,
            "outlier_action": action,
            "iqr_multiplier": iqr_multiplier,
            "zscore_threshold": zscore_threshold,
            "columns_to_clean": selected_columns,
        },
    )


def render_data_cleaning_page() -> None:
    """Render the complete data cleaning workspace."""

    metadata = st.session_state.get("solvix_dataset_metadata")

    if metadata is None:
        st.info("Upload a dataset before opening Data Cleaning.")
        return

    dataset_id = metadata.dataset_id
    version_id = metadata.active_version_id

    st.markdown("### Data cleaning workspace")

    st.caption(f"Dataset: {metadata.filename} | Active version: {version_id}")

    profile_key = f"solvix_profile_{dataset_id}_{version_id}"

    profile = st.session_state.get(profile_key)

    if profile is None:
        st.warning(
            "Dataset profile is not available. "
            "Open Dataset Overview first to load the profile."
        )
        return

    all_columns = [column.name for column in profile.columns]

    numerical_columns = get_numerical_columns(profile)

    detection_tab, missing_tab, duplicate_tab, treatment_tab = st.tabs(
        [
            "Outlier Detection",
            "Missing Values",
            "Duplicate Removal",
            "Outlier Treatment",
        ]
    )

    with detection_tab:
        if numerical_columns:
            render_outlier_detection(
                dataset_id,
                version_id,
                numerical_columns,
            )
        else:
            st.info("Outlier detection requires numerical columns.")

    with missing_tab:
        render_missing_values_panel(
            dataset_id,
            version_id,
            all_columns,
            numerical_columns,
        )

    with duplicate_tab:
        render_duplicate_panel(
            dataset_id,
            version_id,
        )

    with treatment_tab:
        if numerical_columns:
            render_outlier_treatment_panel(
                dataset_id,
                version_id,
                numerical_columns,
            )
        else:
            st.info("Outlier treatment requires numerical columns.")
