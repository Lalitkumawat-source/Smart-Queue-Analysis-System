
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "cleaned_data" / "clustering_ready.csv"
OUTPUT_FILE = BASE_DIR / "cleaned_data" / "clustered_queue_data.csv"

# Load preprocessed dataset
df = pd.read_csv(DATA_FILE)

# Features used for clustering
features = [
    "arrivals_per_hour",
    "counters_open",
    "avg_service_time_min",
    "queue_length",
    "crowd_density_pct",
    "avg_waiting_time_min"
]

# Store results
results = []

# Train separate K-Means models for each location
for location in df["location_type"].unique():

    print(f"\nProcessing: {location}")

    location_data = df[df["location_type"] == location].copy()

    X = location_data[features]

    # Apply K-Means
    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    location_data["cluster"] = model.fit_predict(X)

    # Calculate congestion score for each cluster
    cluster_scores = (
        location_data.groupby("cluster")[
            ["queue_length", "avg_waiting_time_min",
             "crowd_density_pct"]
        ]
        .mean()
        .mean(axis=1)
    )

    # Sort clusters from lowest to highest congestion
    sorted_clusters = cluster_scores.sort_values().index.tolist()

    congestion_mapping = {
        sorted_clusters[0]: "Low Congestion",
        sorted_clusters[1]: "Medium Congestion",
        sorted_clusters[2]: "High Congestion"
    }

    location_data["congestion_level"] = (
        location_data["cluster"].map(congestion_mapping)
    )

    results.append(location_data)

# Combine all clustered datasets
final_df = pd.concat(results, ignore_index=True)

# Save results
final_df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 45)
print("K-MEANS CLUSTERING COMPLETED")
print("=" * 45)

print("\nTotal Records:", len(final_df))

print("\nCongestion Distribution:")
print(final_df["congestion_level"].value_counts())

print("\nLocation-wise Congestion:")
print(
    pd.crosstab(
        final_df["location_type"],
        final_df["congestion_level"]
    )
)

print("\nSaved successfully:", OUTPUT_FILE)
