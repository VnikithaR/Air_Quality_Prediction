
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = (
    BASE_DIR / "data" / "raw" / "additional_air_quality.csv.csv"
)
OUTPUT_PATH = (
    BASE_DIR / "data" / "processed" / "new_dataset_ml.csv"
)

df = pd.read_csv(INPUT_PATH)

# Clean and sort records
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["city"] = df["city"].astype("string").str.strip()

df = df.dropna(subset=["date", "city"])
df = df.sort_values(["city", "date"]).reset_index(drop=True)

# Predict tomorrow's india_aqi using today's measurements
df["Next_Date"] = df.groupby("city")["date"].shift(-1)
df["Next_Day_AQI"] = df.groupby("city")["india_aqi"].shift(-1)

# Keep only records where the next observation is exactly one day later
valid_next_day = (
    df["Next_Date"] == df["date"] + pd.Timedelta(days=1)
)

# Features available from the current day
feature_columns = [
    "city",
    "pm2_5_mean",
    "pm2_5_max",
    "pm10_mean",
    "pm10_max",
    "no2_mean",
    "so2_mean",
    "o3_8h_max",
    "co_8h_max",
    "dust_mean",
    "aod_mean",
]

# Exclude records without a valid next-day target
ml_df = df.loc[
    valid_next_day,
    ["date"] + feature_columns + ["Next_Day_AQI"]
].copy()

# Check required feature and target values
numeric_columns = [
    column for column in feature_columns if column != "city"
]

print("\nMISSING VALUES BEFORE SAVING")
print(ml_df[feature_columns + ["Next_Day_AQI"]].isna().sum().to_string())

# Save the prepared dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
ml_df.to_csv(OUTPUT_PATH, index=False)

print("\nNEW ML DATASET SUMMARY")
print("Original rows:", len(df))
print("Prepared rows:", len(ml_df))
print("Cities:", ml_df["city"].nunique())
print("First date:", ml_df["date"].min().date())
print("Last date:", ml_df["date"].max().date())
print("Features:", len(feature_columns))
print("Target: Next_Day_AQI")
print("\nTarget statistics:")
print(ml_df["Next_Day_AQI"].describe().round(2).to_string())

print("\nSaved to:", OUTPUT_PATH)
