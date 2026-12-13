
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_DIR = BASE_DIR / "cleaned_data"

# Load cleaned datasets
bank = pd.read_csv(CLEAN_DIR / "bank_cleaned.csv")
college = pd.read_csv(CLEAN_DIR / "college_cleaned.csv")
hospital = pd.read_csv(CLEAN_DIR / "hospital_cleaned.csv")
railway = pd.read_csv(CLEAN_DIR / "railway_cleaned.csv")

# Combine datasets
master_df = pd.concat(
    [bank, college, hospital, railway],
    ignore_index=True,
    sort=False
)

# Save master dataset
output_file = CLEAN_DIR / "master_queue_data.csv"
master_df.to_csv(output_file, index=False)

# Display results
print("DATA INTEGRATION COMPLETED")
print("-" * 40)

print("Total records:", len(master_df))
print("Total columns:", len(master_df.columns))

print("\nRecords by location:")
print(master_df["location_type"].value_counts())

print("\nDataset shape:", master_df.shape)

print("\nSaved successfully:", output_file)

