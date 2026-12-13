
import pandas as pd
from pathlib import Path

# File paths
INPUT_FILE = Path("data/raw/city_day.csv")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "cleaned_city_day.csv"

# Load dataset
df = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", df.shape)

# Convert Date to datetime
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Remove rows with invalid dates
df = df.dropna(subset=["Date"])

# Remove duplicate records
df = df.drop_duplicates()

# Sort by city and date
df = df.sort_values(["City", "Date"]).reset_index(drop=True)

# Convert pollutant and AQI columns to numeric
numeric_cols = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene",
    "Xylene", "AQI"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Keep rows with a known AQI target
# Do not fill missing AQI values with zero
df = df.dropna(subset=["AQI"])

# Save cleaned dataset
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

print("\nPreprocessing completed!")
print("Cleaned dataset shape:", df.shape)
print("Saved to:", OUTPUT_FILE)
print("\nRemaining missing values:")
print(df.isnull().sum())
