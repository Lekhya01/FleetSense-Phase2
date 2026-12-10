

from pathlib import Path

import pandas as pd
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FleetSense Demand Forecast",
    page_icon="🚍",
    layout="wide",
)

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

FORECAST_FILE = BASE_DIR / "reports" / "all_zones_forecast.csv"
SUMMARY_FILE = BASE_DIR / "reports" / "zone_forecast_summary.csv"

# --------------------------------------------------
# DASHBOARD TITLE
# --------------------------------------------------

st.title("🚍 FleetSense - Demand Forecast Dashboard")

st.markdown(
    """
    ### 7-Day Hourly Demand Forecasting System

    Monitor predicted demand, compare zones, and identify
    scheduled events using machine learning forecasts.
    """
)

st.divider()

# --------------------------------------------------
# LOAD FORECAST DATA
# --------------------------------------------------

if not FORECAST_FILE.exists():
    st.error("Forecast file not found: reports/all_zones_forecast.csv")
    st.stop()

try:
    df = pd.read_csv(FORECAST_FILE)

    required_columns = [
        "zone_id",
        "timestamp",
        "predicted_demand",
        "known_event",
        "event_names",
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        st.error(f"Missing columns: {missing_columns}")
        st.stop()

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["predicted_demand"] = pd.to_numeric(
        df["predicted_demand"], errors="coerce"
    )
    df["known_event"] = (
        df["known_event"].astype(str).str.lower() == "true"
    )

    df = df.dropna(
        subset=["zone_id", "timestamp", "predicted_demand"]
    )

except (
    OSError,
    UnicodeDecodeError,
    ValueError,
    pd.errors.ParserError,
) as error:
    st.error(f"Unable to load forecast data: {error}")
    st.stop()

if df.empty:
    st.warning("No forecast records available.")
    st.stop()

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.title("⚙️ Dashboard Filters")

zones = sorted(df["zone_id"].unique())

selected_zone = st.sidebar.selectbox(
    "Select Zone",
    zones,
)

# --------------------------------------------------
# FILTER SELECTED ZONE
# --------------------------------------------------

filtered = df[df["zone_id"] == selected_zone].copy()
filtered = filtered.sort_values("timestamp")

# --------------------------------------------------
# KEY PERFORMANCE INDICATORS
# --------------------------------------------------

st.subheader(f"📊 Zone {selected_zone} - Demand Overview")

col1, col2, col3, col4 = st.columns(4)

average_demand = filtered["predicted_demand"].mean()
minimum_demand = filtered["predicted_demand"].min()
maximum_demand = filtered["predicted_demand"].max()
total_records = len(filtered)

col1.metric("Average Demand", f"{average_demand:.2f}")
col2.metric("Minimum Demand", f"{minimum_demand:.2f}")
col3.metric("Maximum Demand", f"{maximum_demand:.2f}")
col4.metric("Forecast Hours", total_records)

st.divider()

# --------------------------------------------------
# HOURLY DEMAND FORECAST CHART
# --------------------------------------------------

st.subheader("📈 Hourly Demand Forecast")

chart_data = filtered.set_index("timestamp")[["predicted_demand"]]

st.line_chart(
    chart_data,
    x_label="Timestamp",
    y_label="Predicted Demand",
    color="#2196F3",
)

# --------------------------------------------------
# ALL ZONES COMPARISON
# --------------------------------------------------

st.subheader("📉 Compare Demand Across All Zones")

comparison = df.pivot(
    index="timestamp",
    columns="zone_id",
    values="predicted_demand",
)

comparison.columns = [
    f"Zone {zone}" for zone in comparison.columns
]

comparison = comparison.sort_index()

st.line_chart(
    comparison,
    x_label="Timestamp",
    y_label="Predicted Demand",
)

st.divider()

# --------------------------------------------------
# SCHEDULED EVENTS
# --------------------------------------------------

st.subheader("🎫 Scheduled Events")

events = filtered[filtered["known_event"]]

if not events.empty:
    st.success(
        f"{events['timestamp'].dt.date.nunique()} event date(s) "
        "identified in this zone's forecast."
    )

    st.dataframe(
        events[["timestamp", "event_names"]],
        width="stretch",
        hide_index=True,
    )
else:
    st.info(
        "No scheduled events identified for this zone "
        "during the forecast period."
    )

# --------------------------------------------------
# FORECAST DATA TABLE
# --------------------------------------------------

st.divider()

st.subheader("📋 Detailed Forecast Records")

st.dataframe(
    filtered,
    width="stretch",
    hide_index=True,
)

# --------------------------------------------------
# DOWNLOAD SELECTED ZONE FORECAST
# --------------------------------------------------

st.download_button(
    label="⬇️ Download Selected Zone Forecast",
    data=filtered.to_csv(index=False),
    file_name=f"zone_{selected_zone}_forecast.csv",
    mime="text/csv",
)

# --------------------------------------------------
# DOWNLOAD ALL ZONES
# --------------------------------------------------

st.download_button(
    label="⬇️ Download All Zones Forecast",
    data=df.to_csv(index=False),
    file_name="all_zones_forecast.csv",
    mime="text/csv",
)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "FleetSense Phase 2 | Machine Learning Based "
    "Hourly Demand Forecasting | Demo Dataset"
)
