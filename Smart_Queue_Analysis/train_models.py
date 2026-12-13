
import pandas as pd
import joblib

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "cleaned_data" / "master_queue_data.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Load original dataset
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

# Indicators used to calculate congestion
congestion_features = [
    "queue_length",
    "avg_waiting_time_min",
    "crowd_density_pct"
]

# Train separate models for each location
for location in df["location_type"].dropna().unique():

    print(f"\nTraining model for: {location}")

    location_data = df[
        df["location_type"] == location
    ].copy()

    # Convert features into numeric values
    X = location_data[features].apply(
        pd.to_numeric, errors="coerce"
    )

    # Fill missing values
    X = X.fillna(X.median())

    # Check for remaining missing values
    X = X.fillna(0)

    # Standardize input features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train K-Means
    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    location_data["cluster"] = model.fit_predict(X_scaled)

    # Calculate average congestion indicators per cluster
    cluster_means = (
        location_data.assign(
            **{
                col: pd.to_numeric(
                    location_data[col], errors="coerce"
                )
                for col in congestion_features
            }
        )
        .groupby("cluster")[congestion_features]
        .mean()
    )

    # Normalize indicators so different units are comparable
    normalizer = MinMaxScaler()

    normalized_scores = normalizer.fit_transform(
        cluster_means
    )

    # Calculate combined congestion score
    cluster_scores = pd.Series(
        normalized_scores.mean(axis=1),
        index=cluster_means.index
    )

    # Rank clusters from lowest to highest congestion
    sorted_clusters = cluster_scores.sort_values().index.tolist()

    congestion_mapping = {
        sorted_clusters[0]: "Low Congestion",
        sorted_clusters[1]: "Medium Congestion",
        sorted_clusters[2]: "High Congestion"
    }

    # Save model package
    model_package = {
        "scaler": scaler,
        "model": model,
        "features": features,
        "congestion_mapping": congestion_mapping
    }

    model_path = MODEL_DIR / f"{location.lower()}_model.pkl"

    joblib.dump(model_package, model_path)

    print("Model saved:", model_path)
    print("Congestion mapping:", congestion_mapping)

print("\n" + "=" * 45)
print("ALL LOCATION MODELS TRAINED SUCCESSFULLY")
print("=" * 45)
