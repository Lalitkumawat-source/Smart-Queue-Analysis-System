
import pandas as pd
from pathlib import Path
from sklearn.metrics import silhouette_score, davies_bouldin_score

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "cleaned_data" / "clustering_ready.csv"
CLUSTER_FILE = BASE_DIR / "cleaned_data" / "clustered_queue_data.csv"

# Load datasets
df = pd.read_csv(DATA_FILE)
clustered_df = pd.read_csv(CLUSTER_FILE)

features = [
    "arrivals_per_hour",
    "counters_open",
    "avg_service_time_min",
    "queue_length",
    "crowd_density_pct",
    "avg_waiting_time_min"
]

print("MODEL EVALUATION")
print("=" * 45)

for location in clustered_df["location_type"].unique():

    location_data = clustered_df[
        clustered_df["location_type"] == location
    ]

    X = df.loc[location_data.index, features]
    labels = location_data["cluster"]

    print(f"\nLocation: {location}")

    if labels.nunique() < 2 or labels.nunique() >= len(X):
        print("Cannot calculate metrics for this clustering.")
        continue

    silhouette = silhouette_score(X, labels)
    db_index = davies_bouldin_score(X, labels)

    print("Silhouette Score:", round(silhouette, 4))
    print("Davies-Bouldin Index:", round(db_index, 4))

print("\nEvaluation Completed!")
