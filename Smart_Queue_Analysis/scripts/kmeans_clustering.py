import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

# ==========================================================
# PROJECT PATHS
# ==========================================================

# This script is expected to be inside the scripts/ folder.
BASE_DIR = Path(__file__).resolve().parent.parent

SCALED_DATA_FILE = BASE_DIR / "cleaned_data" / "clustering_ready.csv"
RAW_DATA_FILE = BASE_DIR / "cleaned_data" / "master_queue_data.csv"
OUTPUT_FILE = BASE_DIR / "cleaned_data" / "clustered_queue_data.csv"

# ==========================================================
# LOAD DATA
# ==========================================================

scaled_df = pd.read_csv(SCALED_DATA_FILE)
raw_df = pd.read_csv(RAW_DATA_FILE)

features = [
    "arrivals_per_hour",
    "counters_open",
    "avg_service_time_min",
    "queue_length",
    "crowd_density_pct",
    "avg_waiting_time_min"
]

congestion_features = [
    "queue_length",
    "avg_waiting_time_min",
    "crowd_density_pct"
]

required_scaled = ["location_type"] + features
required_raw = ["location_type"] + congestion_features

missing_scaled = [col for col in required_scaled if col not in scaled_df.columns]
missing_raw = [col for col in required_raw if col not in raw_df.columns]

if missing_scaled:
    raise ValueError(
        f"Missing columns in clustering_ready.csv: {missing_scaled}"
    )

if missing_raw:
    raise ValueError(
        f"Missing columns in master_queue_data.csv: {missing_raw}"
    )

# The preprocessing script should preserve row order and row count.
# Check this before attaching cluster labels to the original measurements.
if len(scaled_df) != len(raw_df):
    raise ValueError(
        "The scaled and raw datasets have different row counts. "
        "Rerun data integration and feature preprocessing before clustering."
    )

if not (
    scaled_df["location_type"].astype(str).reset_index(drop=True)
    == raw_df["location_type"].astype(str).reset_index(drop=True)
).all():
    raise ValueError(
        "Location rows are not in the same order in both files. "
        "Check the preprocessing pipeline before clustering."
    )

# ==========================================================
# CLUSTER EACH LOCATION SEPARATELY
# ==========================================================

results = []

for location in raw_df["location_type"].dropna().unique():

    print(f"\\nProcessing: {location}")

    scaled_location = scaled_df[
        scaled_df["location_type"] == location
    ].copy()

    raw_location = raw_df[
        raw_df["location_type"] == location
    ].copy()

    # Reset indexes so rows match position by position.
    scaled_location = scaled_location.reset_index(drop=True)
    raw_location = raw_location.reset_index(drop=True)

    if len(scaled_location) != len(raw_location):
        raise ValueError(
            f"Row mismatch for location {location}. "
            "Check that preprocessing preserved row order."
        )

    X = scaled_location[features].apply(pd.to_numeric, errors="coerce")

    if X.isna().any().any():
        raise ValueError(
            f"Missing or non-numeric clustering values found for {location}. "
            "Rerun feature_preprocessing.py and check its missing-value handling."
        )

    if len(X) < 3:
        raise ValueError(
            f"Not enough records to create 3 clusters for {location}."
        )

    # K-Means uses standardized features, not raw measurements.
    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    raw_location["cluster"] = model.fit_predict(X)

    # ------------------------------------------------------
    # Assign meaningful congestion labels.
    # Normalize queue, waiting time and crowd density first
    # because they use different units.
    # ------------------------------------------------------

    congestion_data = raw_location[
        congestion_features
    ].apply(pd.to_numeric, errors="coerce")

    # Use median values if any raw congestion field is missing.
    congestion_data = congestion_data.fillna(
        congestion_data.median()
    )

    if congestion_data.isna().any().any():
        raise ValueError(
            f"Could not fill missing congestion values for {location}."
        )

    score_scaler = MinMaxScaler()
    normalized_congestion = pd.DataFrame(
        score_scaler.fit_transform(congestion_data),
        columns=congestion_features,
        index=raw_location.index
    )

    normalized_congestion["cluster"] = raw_location["cluster"].values

    cluster_scores = (
        normalized_congestion
        .groupby("cluster")[congestion_features]
        .mean()
        .mean(axis=1)
    )

    sorted_clusters = cluster_scores.sort_values().index.tolist()

    congestion_mapping = {
        sorted_clusters[0]: "Low Congestion",
        sorted_clusters[1]: "Medium Congestion",
        sorted_clusters[2]: "High Congestion"
    }

    raw_location["congestion_level"] = (
        raw_location["cluster"].map(congestion_mapping)
    )

    # Keep the original, unscaled columns in the output.
    results.append(raw_location)

# ==========================================================
# COMBINE AND SAVE
# ==========================================================

final_df = pd.concat(results, ignore_index=True)

final_df.to_csv(OUTPUT_FILE, index=False)

print("\\n" + "=" * 50)
print("K-MEANS CLUSTERING COMPLETED")
print("=" * 50)

print("\\nTotal Records:", len(final_df))

print("\\nCongestion Distribution:")
print(final_df["congestion_level"].value_counts())

print("\\nLocation-wise Congestion:")
print(
    pd.crosstab(
        final_df["location_type"],
        final_df["congestion_level"]
    )
)

print("\\nSaved successfully:", OUTPUT_FILE)
print("\\nDashboard values are preserved in their original units.")
