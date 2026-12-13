
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project path
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "cleaned_data" / "clustered_queue_data.csv"

# Load clustered data
df = pd.read_csv(DATA_FILE)

sns.set_theme(style="whitegrid")

# 1. Congestion distribution
plt.figure(figsize=(9, 5))
sns.countplot(
    data=df,
    x="congestion_level",
    order=["Low Congestion", "Medium Congestion", "High Congestion"]
)
plt.title("Overall Congestion Distribution")
plt.xlabel("Congestion Level")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.show()

# 2. Location-wise congestion
plt.figure(figsize=(11, 6))
sns.countplot(
    data=df,
    x="location_type",
    hue="congestion_level",
    hue_order=["Low Congestion", "Medium Congestion", "High Congestion"]
)
plt.title("Congestion Comparison Across Locations")
plt.xlabel("Location Type")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.show()

# 3. Queue length vs waiting time
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="queue_length",
    y="avg_waiting_time_min",
    hue="congestion_level",
    hue_order=["Low Congestion", "Medium Congestion", "High Congestion"],
    alpha=0.6
)
plt.title("Queue Length vs Average Waiting Time")
plt.xlabel("Queue Length")
plt.ylabel("Average Waiting Time (Minutes)")
plt.tight_layout()
plt.show()

# 4. Average queue by hour and location
hourly_data = (
    df.groupby(["hour", "location_type"])["queue_length"]
    .mean()
    .reset_index()
)

# Check if hour exists
if "hour" in df.columns:
    plt.figure(figsize=(11, 6))
    sns.lineplot(
        data=hourly_data,
        x="hour",
        y="queue_length",
        hue="location_type"
    )
    plt.title("Average Queue Length by Hour")
    plt.xlabel("Hour")
    plt.ylabel("Average Queue Length")
    plt.tight_layout()
    plt.show()
else:
    print("Hour column not available.")

print("Cluster Visualization Completed!")
