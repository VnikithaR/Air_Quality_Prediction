
import pandas as pd
from pathlib import Path

INPUT_FILE = Path("data/processed/cleaned_city_day.csv")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "ml_dataset.csv"

df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
df = df.sort_values(["City", "Date"]).copy()

# Features available on the current day
feature_cols = [
    "PM2.5", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3",
    "Benzene", "Toluene", "Xylene"
]

# Build a target table containing the next calendar day's AQI
target = df[["City", "Date", "AQI"]].copy()
target["Date"] = target["Date"] - pd.Timedelta(days=1)
target = target.rename(columns={"AQI": "Next_Day_AQI"})

# Match each day's measurements to the following day's AQI
ml_df = df[["City", "Date"] + feature_cols].merge(
    target,
    on=["City", "Date"],
    how="inner"
)

# Remove rows where the prediction target is missing
ml_df = ml_df.dropna(subset=["Next_Day_AQI"])

# Keep rows even if pollutant features are missing.
# The ML pipeline will handle those missing values.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ml_df.to_csv(OUTPUT_FILE, index=False)

print("ML dataset preparation completed!")
print("Dataset shape:", ml_df.shape)
print("Number of cities:", ml_df["City"].nunique())
print("Date range:", ml_df["Date"].min(), "to", ml_df["Date"].max())
print("Missing target values:", ml_df["Next_Day_AQI"].isna().sum())
print("Saved to:", OUTPUT_FILE)
print("\nSample records:")
print(ml_df.head())
