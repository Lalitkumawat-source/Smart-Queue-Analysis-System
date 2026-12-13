
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "cleaned_data" / "master_queue_data.csv"

# Load dataset
df = pd.read_csv(DATA_FILE)

print("EDA ANALYSIS")
print("-" * 40)

# Basic information
print("Dataset Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nRecords by Location:")
print(df["location_type"].value_counts())

# Average queue length
print("\nAverage Queue Length:")
print(df.groupby("location_type")["queue_length"].mean())

# Average waiting time
print("\nAverage Waiting Time:")
print(df.groupby("location_type")["avg_waiting_time_min"].mean())

# Peak hours
print("\nAverage Queue by Hour:")
print(df.groupby("hour")["queue_length"].mean().sort_values(ascending=False))

# Visualization 1: Average queue length
plt.figure(figsize=(9, 5))
sns.barplot(data=df, x="location_type", y="queue_length")
plt.title("Average Queue Length by Location")
plt.xlabel("Location")
plt.ylabel("Queue Length")
plt.tight_layout()
plt.show()

# Visualization 2: Average waiting time
plt.figure(figsize=(9, 5))
sns.barplot(data=df, x="location_type", y="avg_waiting_time_min")
plt.title("Average Waiting Time by Location")
plt.xlabel("Location")
plt.ylabel("Waiting Time (Minutes)")
plt.tight_layout()
plt.show()

# Visualization 3: Queue by hour
plt.figure(figsize=(10, 5))
sns.lineplot(data=df, x="hour", y="queue_length", errorbar=None)
plt.title("Queue Length Across Hours")
plt.xlabel("Hour")
plt.ylabel("Queue Length")
plt.tight_layout()
plt.show()
