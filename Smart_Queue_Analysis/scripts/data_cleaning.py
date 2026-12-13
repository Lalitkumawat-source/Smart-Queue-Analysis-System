
import pandas as pd
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "cleaned_data"

OUTPUT_DIR.mkdir(exist_ok=True)

# Dataset files
files = {
    "Bank": "bank_queue_data.csv",
    "College": "college_queue_data.csv",
    "Hospital": "hospital_queue_data.csv",
    "Railway": "railway_queue_data.csv"
}

cleaned_datasets = []

for location, filename in files.items():

    print("\nProcessing:", location)

    file_path = DATA_DIR / filename

    # Load dataset
    df = pd.read_csv(file_path)

    print("Original shape:", df.shape)

    # Remove duplicate rows
    duplicates = df.duplicated().sum()
    df = df.drop_duplicates()

    print("Duplicates removed:", duplicates)

    # Check missing values
    print("Missing values before cleaning:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    # Fill missing numerical values using median
    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns

    for col in numeric_columns:
        df[col] = df[col].fillna(df[col].median())

    # Fill missing categorical values using mode
    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for col in categorical_columns:
        if df[col].isnull().any():
            mode_value = df[col].mode()

            if not mode_value.empty:
                df[col] = df[col].fillna(mode_value.iloc[0])

    # Add location category
    df["location_type"] = location

    # Save cleaned dataset
    output_file = OUTPUT_DIR / f"{location.lower()}_cleaned.csv"
    df.to_csv(output_file, index=False)

    cleaned_datasets.append(df)

    print("Final shape:", df.shape)
    print("Saved:", output_file)

print("\nAll four datasets processed successfully!")
