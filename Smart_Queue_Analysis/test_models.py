

import pandas as pd
import joblib

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "cleaned_data" / "master_queue_data.csv"
MODEL_DIR = BASE_DIR / "models"

df = pd.read_csv(DATA_FILE)

locations = ["Bank", "College", "Hospital", "Railway"]

features = [
    "arrivals_per_hour",
    "counters_open",
    "avg_service_time_min",
    "queue_length",
    "crowd_density_pct",
    "avg_waiting_time_min"
]

print("\n" + "=" * 50)
print("SMART QUEUE ANALYSIS - MODEL TESTING")
print("=" * 50)

for location in locations:

    print(f"\nTesting: {location}")

    model_path = MODEL_DIR / f"{location.lower()}_model.pkl"

    if not model_path.exists():
        print("ERROR: Model file not found!")
        continue

    package = joblib.load(model_path)

    location_data = df[
        df["location_type"].astype(str).str.lower()
        == location.lower()
    ]

    if location_data.empty:
        print("ERROR: Location data not found!")
        continue

    # Select one historical record
    sample = location_data[features].iloc[[0]].copy()

    # Convert values to numeric and handle missing data
    sample = sample.apply(pd.to_numeric, errors="coerce")

    if sample.isna().any().any():
        medians = location_data[features].apply(
            pd.to_numeric, errors="coerce"
        ).median()
        sample = sample.fillna(medians).fillna(0)

    # Apply saved scaler and model
    scaled_sample = package["scaler"].transform(sample)

    cluster = int(
        package["model"].predict(scaled_sample)[0]
    )

    congestion = package["congestion_mapping"][cluster]

    print("Prediction successful!")
    print("Cluster:", cluster)
    print("Congestion:", congestion)

    print("\nInput measurements:")
    print(sample.to_string(index=False))

print("\n" + "=" * 50)
print("MODEL TESTING COMPLETED")
print("=" * 50)
