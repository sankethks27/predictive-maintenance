from pathlib import Path
import json

import pandas as pd
import streamlit as st

# ============================================
# CONFIGURATION
# ============================================

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="Predictive Maintenance Analytics",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# LOAD EXISTING REPORTS
# ============================================

@st.cache_data
def load_csv(filename):
    path = REPORTS / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found: {path}"
        )

    return pd.read_csv(path)


@st.cache_data
def load_quality():
    path = REPORTS / "data_quality.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found: {path}"
        )

    with open(path, encoding="utf-8") as f:
        return json.load(f)


# Load the actual existing evaluation results
try:
    test_metrics = load_csv("test_metrics.csv")
    forecast_metrics = load_csv("forecast_test_metrics.csv")
    forecast_splits = load_csv("forecast_split_summary.csv")
    event_results = load_csv("event_evaluation.csv")
    alert_workload = load_csv("alert_workload.csv")
    quality = load_quality()

except Exception as error:
    st.error(
        "Unable to load the project reports. "
        "Check the reports directory and GitHub files."
    )
    st.exception(error)
    st.stop()


# ============================================
# SELECT HISTORICAL EVALUATION
# ============================================

failure = test_metrics[
    test_metrics["evaluation"] == "selected_validation_cutoff"
].iloc[0]

baseline = test_metrics[
    test_metrics["evaluation"] == "majority_baseline"
].iloc[0]

rf = forecast_metrics[
    forecast_metrics["model"] == "Random forest regressor"
].iloc[0]

persistence = forecast_metrics[
    forecast_metrics["model"].str.contains(
        "persistence", case=False
    )
].iloc[0]

# ============================================
# HEADER
# ============================================

st.title("🏭 Predictive Maintenance Analytics")

st.caption(
    "Industrial Sensor Analysis | Machine Learning | "
    "Time Series Forecasting"
)

st.warning(
    "Historical educational research dashboard. "
    "This application does not provide live monitoring, "
    "failure warnings, maintenance scheduling, "
    "remaining useful life estimates or equipment control."
)

# ============================================
# SIDEBAR
# ============================================

st.sidebar.title("Dashboard Navigation")

page = st.sidebar.radio(
    "Select section",
    [
        "Overview",
        "Failure Prediction Evaluation",
        "Temperature Forecasting",
        "Incident & Alert Analysis",
        "Data Quality & Model Card"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Project Information")

st.sidebar.write("Project 17 of 25")
st.sidebar.write("Dataset: MetroPT-3")
st.sidebar.write("Period: February–September 2020")
st.sidebar.write("Version: 1.0")

st.sidebar.caption(
    "Historical results only. No live equipment data."
)


# ============================================
# PAGE 1: OVERVIEW
# ============================================

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "This project examines industrial compressor "
        "sensor measurements to study equipment failure "
        "classification and temperature forecasting."
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Sensor Readings",
        f'{quality["raw_rows"]:,}'
    )

    b.metric(
        "Sensor Signals",
        quality["sensors"]
    )

    c.metric(
        "Reported Incidents",
        quality["reported_incidents"]
    )

    d.metric(
        "Eligible Windows",
        f'{quality["eligible_windows"]:,}'
    )

    st.divider()

    st.subheader("Dataset Composition")

    left, right = st.columns(2)

    with left:
        st.markdown("**Sensor Types**")

        sensor_df = pd.DataFrame({
            "Sensor Type": ["Analog", "Digital"],
            "Count": [
                quality["analog_sensors"],
                quality["digital_sensors"]
            ]
        })

        st.bar_chart(
            sensor_df.set_index("Sensor Type")
        )

    with right:
        st.markdown("**Historical Data Coverage**")

        st.write("Start:", quality["first_timestamp"])
        st.write("End:", quality["last_timestamp"])

        st.write(
            "Median sampling interval:",
            f'{quality["median_sampling_seconds"]} seconds'
        )

        st.write(
            "15-minute valid bins:",
            f'{quality["valid_15min_bins"]:,}'
        )

    st.divider()

    st.subheader("Project Workflow")

    workflow = [
        "Industrial sensor data collection",
        "Data quality assessment",
        "Time-based aggregation",
        "Sensor feature engineering",
        "Chronological train-validation-test split",
        "Failure classification",
        "Temperature forecasting",
        "Independent test evaluation"
    ]

    for i, item in enumerate(workflow, 1):
        st.write(f"**{i}.** {item}")

    st.divider()

    st.subheader("Major Research Findings")

    st.error(
        "The selected failure classifier did not detect "
        "the held-out incident on the independent test."
    )

    st.success(
        "The simple temperature persistence baseline "
        "outperformed the Random Forest regressor."
    )


# ============================================
# PAGE 2: FAILURE PREDICTION
# ============================================

elif page == "Failure Prediction Evaluation":

    st.header("Equipment Failure Classification")

    st.write(
        "Independent chronological test evaluation "
        "of the selected Histogram Gradient Boosting model."
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Average Precision",
        f'{failure["average_precision"]:.4f}'
    )

    b.metric(
        "ROC-AUC",
        f'{failure["roc_auc"]:.4f}'
    )

    c.metric(
        "Precision",
        f'{failure["precision"]:.2%}'
    )

    d.metric(
        "Recall",
        f'{failure["recall"]:.2%}'
    )

    st.divider()

    st.subheader("Selected Model vs Prior Baseline")

    comparison = pd.DataFrame({
        "Selected Model": [
            failure["average_precision"],
            failure["roc_auc"],
            failure["accuracy"],
            failure["balanced_accuracy"]
        ],
        "Prior Baseline": [
            baseline["average_precision"],
            baseline["roc_auc"],
            baseline["accuracy"],
            baseline["balanced_accuracy"]
        ]
    }, index=[
        "Average Precision",
        "ROC-AUC",
        "Accuracy",
        "Balanced Accuracy"
    ])

    st.bar_chart(comparison)

    st.dataframe(
        comparison,
        use_container_width=True
    )

    st.divider()

    st.subheader("Confusion Matrix")

    matrix = pd.DataFrame(
        [
            [
                int(failure["tn"]),
                int(failure["fp"])
            ],
            [
                int(failure["fn"]),
                int(failure["tp"])
            ]
        ],
        index=["Actual: No Listed Incident", "Actual: Incident"],
        columns=["Predicted: No Alert", "Predicted: Alert"]
    )

    st.dataframe(
        matrix,
        use_container_width=True
    )

    a, b, c, d = st.columns(4)

    a.metric("True Negatives", f'{int(failure["tn"]):,}')
    b.metric("False Positives", f'{int(failure["fp"]):,}')
    c.metric("False Negatives", f'{int(failure["fn"]):,}')
    d.metric("True Positives", f'{int(failure["tp"]):,}')

    st.error(
        "Critical finding: the classifier detected zero "
        "positive windows in the independent test. "
        "Its ROC-AUC was also below 0.5. This is a failed "
        "generalization result, not a deployable failure detector."
    )

    st.caption(
        "The model's test predictions must not be inverted "
        "or used to select a new threshold."
    )


# ============================================
# PAGE 3: TEMPERATURE FORECASTING
# ============================================

elif page == "Temperature Forecasting":

    st.header("Oil Temperature Forecasting")

    st.write(
        "Separate regression experiment predicting "
        "the next-hour average oil temperature."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Random Forest MAE",
        f'{rf["mae_c"]:.3f} °C'
    )

    b.metric(
        "Persistence MAE",
        f'{persistence["mae_c"]:.3f} °C'
    )

    c.metric(
        "Random Forest R²",
        f'{rf["r2"]:.3f}'
    )

    st.divider()

    st.subheader("Model Comparison")

    model_comparison = pd.DataFrame({
        "MAE (°C)": [
            rf["mae_c"],
            persistence["mae_c"]
        ],
        "RMSE (°C)": [
            rf["rmse_c"],
            persistence["rmse_c"]
        ]
    }, index=[
        "Random Forest",
        "Persistence Baseline"
    ])

    st.bar_chart(model_comparison)

    st.dataframe(
        model_comparison,
        use_container_width=True
    )

    st.success(
        "The persistence baseline produced lower MAE "
        "and RMSE and higher R² than Random Forest."
    )

    st.divider()

    st.subheader("Historical Data Split")

    split = forecast_splits.copy()

    split["windows"] = pd.to_numeric(
        split["windows"]
    )

    st.bar_chart(
        split.set_index("split")[["windows"]]
    )

    st.dataframe(
        split,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Temperature forecasting is an auxiliary regression "
        "task. It does not predict equipment failure or "
        "remaining useful life."
    )


# ============================================
# PAGE 4: INCIDENT AND ALERT ANALYSIS
# ============================================

elif page == "Incident & Alert Analysis":

    st.header("Incident and Alert Analysis")

    st.write(
        "Historical incident-level and alert workload "
        "evaluation based on the published reports."
    )

    test_events = event_results[
        (event_results["split"] == "test")
        & (
            event_results["evaluation"]
            == "selected_validation_cutoff"
        )
    ]

    st.subheader("Held-out Incident Evaluation")

    if not test_events.empty:

        event = test_events.iloc[0]

        a, b, c = st.columns(3)

        a.metric(
            "Eligible Pre-report Windows",
            int(event["eligible_pre_report_windows"])
        )

        b.metric(
            "Flagged Windows",
            int(event["flagged_pre_report_windows"])
        )

        c.metric(
            "Incident Detected",
            "Yes" if event["detected_before_report"] else "No"
        )

        st.write(
            "Published incident start:",
            event["reported_start"]
        )

        if pd.isna(event["earliest_lead_hours"]):
            st.error(
                "No eligible pre-report warning was detected."
            )

    st.divider()

    st.subheader("Alert Workload")

    workload = alert_workload[
        (
            alert_workload["evaluation"]
            == "selected_validation_cutoff"
        )
        & (
            alert_workload["split"]
            == "test"
        )
    ]

    if not workload.empty:

        w = workload.iloc[0]

        a, b, c = st.columns(3)

        a.metric(
            "Alert Windows",
            f'{int(w["alert_windows"]):,}'
        )

        b.metric(
            "Alert Episodes",
            int(w["alert_episodes"])
        )

        c.metric(
            "No-listed-event Episodes",
            int(w["no_event_episodes"])
        )

        st.metric(
            "No-listed-event Episodes per Eligible Day",
            f'{w["no_event_episodes_per_eligible_day"]:.2f}'
        )

    st.warning(
        "No-listed-event episodes are not confirmed false alarms. "
        "The source may contain unreported incidents and has "
        "incomplete event labels. Only four incidents were reported."
    )

    st.divider()

    st.subheader("Historical Incident Reports")

    st.dataframe(
        event_results,
        use_container_width=True,
        hide_index=True
    )


# ============================================
# PAGE 5: DATA QUALITY AND MODEL CARD
# ============================================

elif page == "Data Quality & Model Card":

    st.header("Data Quality & Model Documentation")

    st.subheader("Data Quality")

    a, b, c = st.columns(3)

    a.metric(
        "Missing Cells",
        f'{quality["missing_cells"]:,}'
    )

    b.metric(
        "Duplicate Timestamps",
        quality["duplicate_timestamps"]
    )

    c.metric(
        "Gaps Over 60 Seconds",
        quality["gaps_over_60_seconds"]
    )

    st.write(
        "Largest observed gap:",
        f'{quality["largest_gap_seconds"]:,} seconds'
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Classification:** Balanced Histogram Gradient Boosting")

    st.write("**Classification task:** Reported incident within 24 hours")

    st.write("**Regression:** Random Forest Regressor")

    st.write("**Regression task:** Next-hour mean oil temperature")

    st.write("**Evaluation:** Chronological independent test")

    st.divider()

    st.subheader("Dataset Attribution")

    st.markdown(
        """
        MetroPT-3 Dataset

        Authors: Narjes Davari, Bruno Veloso, Rita Ribeiro
        and João Gama.

        Source: UCI Machine Learning Repository.

        DOI: [10.24432/C5VW3R](https://doi.org/10.24432/C5VW3R)

        License: CC BY 4.0.

        [Open original dataset](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset)
        """
    )

    st.divider()

    st.subheader("Limitations")

    limitations = [
        "Only one operational compressor asset.",
        "Only four reported incidents.",
        "Reported incident timing may be uncertain.",
        "Unreported incidents may exist.",
        "Sensor measurements contain irregular gaps.",
        "Strong correlation between overlapping windows.",
        "Classification model failed on independent test.",
        "Temperature forecasting is not failure prediction.",
        "No prospective multi-asset validation."
    ]

    for item in limitations:
        st.write(f"- {item}")

    st.error(
        "This research must not be used for equipment control, "
        "rail operations, maintenance scheduling or safety alerts."
    )

    st.success(
        "The dashboard displays historical research findings "
        "and does not execute the saved machine learning models."
    )


# ============================================
# DOWNLOAD REPORTS
# ============================================

st.divider()

st.subheader("Download Historical Evaluation Reports")

col1, col2 = st.columns(2)

with col1:

    st.download_button(
        "Download Failure Metrics",
        data=test_metrics.to_csv(index=False),
        file_name="failure_test_metrics.csv",
        mime="text/csv"
    )

with col2:

    st.download_button(
        "Download Temperature Metrics",
        data=forecast_metrics.to_csv(index=False),
        file_name="temperature_test_metrics.csv",
        mime="text/csv"
    )


# ============================================
# FOOTER
# ============================================

st.divider()

st.markdown("""
**Predictive Maintenance — Project 17 of 25**

Developed by Sanketh KS

[GitHub Repository](https://github.com/sankethks27/predictive-maintenance)

Dataset: UCI MetroPT-3

Historical educational research only.
No live monitoring or operational recommendations.
""")
