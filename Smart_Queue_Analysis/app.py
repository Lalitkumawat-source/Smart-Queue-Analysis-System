
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Queue Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM LIGHT THEME
# ==========================================

st.markdown("""
<style>
.stApp {
    background: #F5F7FB;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E5E7EB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #172554;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E2E8F0;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #64748B;
}

[data-testid="stMetricValue"] {
    color: #1E3A8A;
}

.stButton button, .stDownloadButton button {
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATA
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    BASE_DIR /
    "cleaned_data" /
    "clustered_queue_data.csv"
)

@st.cache_data
def load_data(path):
    data = pd.read_csv(path)

    required = [
        "location_type",
        "queue_length",
        "avg_waiting_time_min",
        "congestion_level"
    ]

    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    return data

try:
    df = load_data(DATA_FILE)
except Exception as error:
    st.error(f"Dataset loading error: {error}")
    st.stop()

# Raw data is used to provide realistic default values in the prediction form.
# The model applies its saved scaler before making a prediction.
RAW_DATA_FILE = BASE_DIR / "cleaned_data" / "master_queue_data.csv"

@st.cache_data
def load_raw_data(path):
    return pd.read_csv(path)

try:
    raw_df = load_raw_data(RAW_DATA_FILE)
except Exception as error:
    st.error(f"Raw dataset loading error: {error}")
    st.info("Make sure cleaned_data/master_queue_data.csv exists.")
    st.stop()

# ==========================================
# CONSTANTS
# ==========================================

CONGESTION_ORDER = [
    "Low Congestion",
    "Medium Congestion",
    "High Congestion"
]

CONGESTION_COLORS = {
    "Low Congestion": "#16A34A",
    "Medium Congestion": "#E9A23B",
    "High Congestion": "#DC2626"
}

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📊 Queue Intelligence")
st.sidebar.caption("Multi-location analytics platform")

st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Overview",
        "Location Analysis",
        "Congestion Insights",
        "Peak Hour Analysis",
        "Data Explorer",
        "ML Prediction"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Global Filters")

locations = sorted(df["location_type"].dropna().unique())

selected_locations = st.sidebar.multiselect(
    "Select Locations",
    locations,
    default=locations
)

selected_levels = st.sidebar.multiselect(
    "Congestion Level",
    CONGESTION_ORDER,
    default=CONGESTION_ORDER
)

# Apply filters
filtered_df = df[
    df["location_type"].isin(selected_locations) &
    df["congestion_level"].isin(selected_levels)
].copy()

st.sidebar.divider()
st.sidebar.caption("Powered by Python • Pandas • K-Means")

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def show_metrics(data):

    if data.empty:
        st.warning("No records available for these filters.")
        return

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Records",
        f"{len(data):,}"
    )

    c2.metric(
        "Average Queue",
        f"{data['queue_length'].mean():.1f}"
    )

    c3.metric(
        "Average Waiting Time",
        f"{data['avg_waiting_time_min'].mean():.1f} min"
    )

    high = (
        data["congestion_level"] == "High Congestion"
    ).sum()

    c4.metric(
        "High Congestion",
        f"{high:,}"
    )


def show_empty(data):
    if data.empty:
        st.warning("No data found. Please change your filters.")
        return True
    return False


def show_congestion_chart(data):

    counts = (
        data["congestion_level"]
        .value_counts()
        .reindex(CONGESTION_ORDER, fill_value=0)
        .rename_axis("Congestion Level")
        .reset_index(name="Records")
    )

    fig = px.pie(
        counts,
        names="Congestion Level",
        values="Records",
        hole=0.55,
        color="Congestion Level",
        color_discrete_map=CONGESTION_COLORS
    )

    fig.update_layout(
        height=350,
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend_title_text=""
    )

    st.plotly_chart(fig, use_container_width=True)


def show_hourly_chart(data):

    if "hour" not in data.columns:
        st.info("Hour information is not available.")
        return

    hourly = (
        data.groupby("hour", as_index=False)
        ["queue_length"].mean()
        .sort_values("hour")
    )

    fig = px.line(
        hourly,
        x="hour",
        y="queue_length",
        markers=True,
        title="Average Queue Length by Hour"
    )

    fig.update_traces(line=dict(width=3))

    fig.update_layout(
        height=350,
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_title="Hour of Day",
        yaxis_title="Average Queue Length"
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Overview":

    st.title("Smart Queue Analysis System")

    st.caption(
        "Unsupervised Machine Learning for "
        "Multi-Location Queue Congestion Analysis"
    )

    st.divider()

    if show_empty(filtered_df):
        st.stop()

    show_metrics(filtered_df)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Congestion Distribution")
        show_congestion_chart(filtered_df)

    with col2:

        st.subheader("Location Comparison")

        location_summary = (
            filtered_df.groupby("location_type", as_index=False)
            .agg(
                Average_Queue=("queue_length", "mean"),
                Average_Waiting=("avg_waiting_time_min", "mean")
            )
        )

        fig = px.bar(
            location_summary,
            x="location_type",
            y="Average_Queue",
            color="location_type",
            title="Average Queue Length"
        )

        fig.update_layout(
            height=350,
            showlegend=False,
            paper_bgcolor="white",
            plot_bgcolor="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Queue and Waiting Time Relationship")

    fig = px.scatter(
        filtered_df,
        x="queue_length",
        y="avg_waiting_time_min",
        color="congestion_level",
        color_discrete_map=CONGESTION_COLORS,
        hover_data=["location_type"],
        opacity=0.65
    )

    fig.update_layout(
        height=420,
        paper_bgcolor="white",
        plot_bgcolor="white"
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# PAGE 2: LOCATION ANALYSIS
# ==========================================

elif page == "Location Analysis":

    st.title("Location-wise Analysis")

    if show_empty(filtered_df):
        st.stop()

    location = st.selectbox(
        "Choose Location",
        selected_locations if selected_locations
        else locations
    )

    location_df = filtered_df[
        filtered_df["location_type"] == location
    ]

    if show_empty(location_df):
        st.stop()

    st.subheader(f"{location} Performance")

    show_metrics(location_df)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Queue Distribution")

        fig = px.histogram(
            location_df,
            x="queue_length",
            nbins=30,
            title="Queue Length Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Congestion Categories")
        show_congestion_chart(location_df)

    st.subheader("Queue Length vs Waiting Time")

    fig = px.scatter(
        location_df,
        x="queue_length",
        y="avg_waiting_time_min",
        color="congestion_level",
        color_discrete_map=CONGESTION_COLORS
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# PAGE 3: CONGESTION INSIGHTS
# ==========================================

elif page == "Congestion Insights":

    st.title("Congestion Insights")

    if show_empty(filtered_df):
        st.stop()

    show_metrics(filtered_df)

    st.subheader("Location-wise Congestion")

    comparison = pd.crosstab(
        filtered_df["location_type"],
        filtered_df["congestion_level"]
    ).reindex(columns=CONGESTION_ORDER, fill_value=0)

    st.dataframe(comparison, use_container_width=True)

    fig = px.bar(
        comparison.reset_index().melt(
            id_vars="location_type",
            var_name="Congestion",
            value_name="Records"
        ),
        x="location_type",
        y="Records",
        color="Congestion",
        barmode="group",
        color_discrete_map=CONGESTION_COLORS
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Automatic Data Insights")

    high_records = (
        filtered_df[
            filtered_df["congestion_level"] == "High Congestion"
        ]
    )

    st.write(
        f"High congestion records: {len(high_records):,}"
    )

    if not high_records.empty:
        busiest = (
            high_records.groupby("location_type")
            ["queue_length"].mean()
            .idxmax()
        )

        st.info(
            f"{busiest} has the highest average queue "
            "among the locations with high-congestion records."
        )
    else:
        st.info("No high-congestion records in the selected data.")


# ==========================================
# PAGE 4: PEAK HOUR ANALYSIS
# ==========================================

elif page == "Peak Hour Analysis":

    st.title("Peak Hour Analysis")

    if show_empty(filtered_df):
        st.stop()

    if "hour" not in filtered_df.columns:
        st.warning(
            "The hour column is missing. "
            "Preserve it in the preprocessing pipeline first."
        )
        st.stop()

    hourly = (
        filtered_df.groupby(
            ["hour", "location_type"],
            as_index=False
        )["queue_length"].mean()
    )

    fig = px.line(
        hourly,
        x="hour",
        y="queue_length",
        color="location_type",
        markers=True,
        title="Queue Trends Across Locations"
    )

    fig.update_layout(
        height=450,
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_title="Hour of Day",
        yaxis_title="Average Queue Length"
    )

    st.plotly_chart(fig, use_container_width=True)

    peak = hourly.loc[
        hourly["queue_length"].idxmax()
    ]

    st.info(
        f"Highest average queue in this filtered data: "
        f"{peak['location_type']} at hour "
        f"{peak['hour']}:00."
    )


# ==========================================
# PAGE 5: DATA EXPLORER
# ==========================================

elif page == "Data Explorer":

    st.title("Dataset Explorer")

    if show_empty(filtered_df):
        st.stop()

    st.subheader("Dataset Information")

    st.write("Dataset Shape:", filtered_df.shape)

    st.write("Available Columns:")
    st.write(filtered_df.columns.tolist())

    st.divider()

    st.subheader("Queue Records")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Filtered Dataset",
        data=csv,
        file_name="smart_queue_analysis.csv",
        mime="text/csv"
    )

# ==========================================
# PAGE 6: ML PREDICTION WORKSPACE
# ==========================================

elif page == "ML Prediction":

    st.title("ML Prediction Workspace")
    st.caption(
        "Use a saved location-specific K-Means model to classify "
        "a new queue observation."
    )
    st.divider()

    prediction_locations = ["Bank", "College", "Hospital", "Railway"]
    location = st.selectbox(
        "Select Location",
        prediction_locations
    )

    model_file = BASE_DIR / "models" / f"{location.lower()}_model.pkl"

    if not model_file.exists():
        st.error(f"Model file not found: {model_file}")
        st.warning("Run train_models.py first to create the four model files.")
        st.stop()

    try:
        model_package = joblib.load(model_file)
    except Exception as error:
        st.error(f"Could not load the model: {error}")
        st.stop()

    features = model_package.get("features", [])

    if not features:
        st.error("The saved model package does not contain a features list.")
        st.stop()

    missing_features = [
        feature for feature in features if feature not in raw_df.columns
    ]
    if missing_features:
        st.error(
            "These model features are missing from master_queue_data.csv: "
            f"{missing_features}"
        )
        st.stop()

    # Match location names without depending on letter case.
    location_values = (
        raw_df["location_type"].astype(str).str.strip().str.lower()
    )
    location_raw = raw_df[location_values == location.lower()].copy()

    if location_raw.empty:
        st.error(
            f"No raw records were found for {location}. "
            "Check the values in the location_type column."
        )
        st.stop()

    st.write(
        "Enter the queue conditions below. Initial values are the "
        "historical median for the selected location."
    )

    for feature in features:
        location_raw[feature] = pd.to_numeric(
            location_raw[feature], errors="coerce"
        )

    default_values = {}
    for feature in features:
        median_value = location_raw[feature].median()
        if pd.isna(median_value):
            median_value = 0.0
        default_values[feature] = float(median_value)

    input_values = {}

    with st.form("queue_prediction_form"):
        st.subheader(f"{location} Queue Details")

        col1, col2 = st.columns(2)

        with col1:
            for feature in features[:3]:
                input_values[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=0.0,
                    value=default_values[feature],
                    step=1.0,
                    key=f"{location}_{feature}"
                )

        with col2:
            for feature in features[3:]:
                input_values[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=0.0,
                    value=default_values[feature],
                    step=1.0,
                    key=f"{location}_{feature}"
                )

        submitted = st.form_submit_button(
            "Analyze Queue",
            use_container_width=True
        )

    if submitted:
        # Preserve the exact feature order used during model training.
        input_data = pd.DataFrame(
            [[input_values[feature] for feature in features]],
            columns=features
        )

        try:
            scaled_input = model_package["scaler"].transform(input_data)
            predicted_cluster = int(
                model_package["model"].predict(scaled_input)[0]
            )

            congestion_mapping = model_package.get(
                "congestion_mapping", {}
            )
            predicted_level = congestion_mapping.get(
                predicted_cluster,
                congestion_mapping.get(
                    str(predicted_cluster),
                    f"Cluster {predicted_cluster}"
                )
            )

            st.divider()
            st.subheader("Prediction Result")

            if predicted_level == "High Congestion":
                st.error(f"Predicted Status: {predicted_level}")
            elif predicted_level == "Medium Congestion":
                st.warning(f"Predicted Status: {predicted_level}")
            elif predicted_level == "Low Congestion":
                st.success(f"Predicted Status: {predicted_level}")
            else:
                st.info(f"Predicted Cluster: {predicted_level}")

            result_col1, result_col2 = st.columns(2)
            result_col1.metric("Selected Location", location)
            result_col2.metric("Predicted Cluster", predicted_cluster)

            st.caption(
                "This result classifies the entered queue conditions using "
                "patterns learned from historical data. It is not a forecast "
                "of future waiting time."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Smart Queue Analysis System | "
    "Developed using Python, Pandas, Plotly, "
    "Streamlit and K-Means Clustering"
)
