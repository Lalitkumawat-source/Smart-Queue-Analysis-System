
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "cleaned_data" / "master_queue_data.csv"
OUTPUT_FILE = BASE_DIR / "cleaned_data" / "clustering_ready.csv"

# Load dataset
df = pd.read_csv(DATA_FILE)

# Select important features
features = [
    "arrivals_per_hour",
    "counters_open",
    "avg_service_time_min",
    "queue_length",
    "crowd_density_pct",
    "avg_waiting_time_min"
]

# Check required columns
missing_columns = [col for col in features if col not in df.columns]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Keep location and selected features
data = df[["location_type", "hour"] + features].copy()

# Convert features to numeric
for col in features:
    data[col] = pd.to_numeric(data[col], errors="coerce")

# Handle missing values separately for each location
for location in data["location_type"].unique():
    mask = data["location_type"] == location

    for col in features:
        median_value = data.loc[mask, col].median()

        if pd.isna(median_value):
            raise ValueError(
                f"Column {col} has no valid values for {location}"
            )

        data.loc[mask, col] = data.loc[mask, col].fillna(median_value)

# Standardize features separately for each location
scaler = StandardScaler()

for location in data["location_type"].unique():
    mask = data["location_type"] == location

    data.loc[mask, features] = scaler.fit_transform(
        data.loc[mask, features]
    )

# Save prepared dataset
data.to_csv(OUTPUT_FILE, index=False)

print("FEATURE PREPROCESSING COMPLETED")
print("-" * 40)
print("Dataset Shape:", data.shape)
print("\nLocation Counts:")
print(data["location_type"].value_counts())
print("\nMissing Values:")
print(data[features].isnull().sum())
print("\nSaved:", OUTPUT_FILE)
