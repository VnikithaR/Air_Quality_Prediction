
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw" / "additional_air_quality.csv.csv"

df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["city"] = df["city"].astype("string").str.strip()

print("\n1. BASIC VALIDATION")
print("Rows:", len(df))
print("Invalid dates:", df["date"].isna().sum())
print("Missing city names:", df["city"].isna().sum())
print("Duplicate city-date pairs:",
      df.duplicated(subset=["city", "date"]).sum())

print("\n2. RECORD COUNTS BY CITY")
city_counts = df.groupby("city").size().sort_values()
print(city_counts.to_string())
print("\nCities with fewer than 365 records:",
      int((city_counts < 365).sum()))

print("\n3. DATE GAPS")
valid = df.dropna(subset=["date", "city"]).copy()
valid = valid.sort_values(["city", "date"])

valid["days_since_previous"] = (
    valid.groupby("city")["date"].diff().dt.days
)

print("Date gap distribution (days):")
print(
    valid["days_since_previous"]
    .value_counts()
    .sort_index()
    .head(15)
    .to_string()
)

print("\nCity-date pairs with gaps greater than one day:")
print(
    int((valid["days_since_previous"] > 1).sum())
)

print("\n4. AQI TARGET COMPARISON")
targets = ["india_aqi", "india_aqi_pm"]
print(df[targets].describe().round(2).to_string())

print("\nCorrelation between the two targets:")
print(df[targets].corr().round(3).to_string())

print("\nRecords where targets differ:")
print(int((df["india_aqi"] != df["india_aqi_pm"]).sum()))

print("\n5. TARGET DISTRIBUTION")
for target in targets:
    print(f"\n{target}:")
    print(
        df[target]
        .value_counts(bins=[0, 50, 100, 200, 300, 400, 500])
        .sort_index()
        .to_string()
    )

print("\n6. SAMPLE ROWS FOR SHARED CITIES")
shared_cities = [
    "Ahmedabad", "Bengaluru", "Chennai", "Delhi", "Hyderabad"
]

sample = df[df["city"].isin(shared_cities)].head(10)

columns = [
    "date", "city", "pm2_5_mean", "pm10_mean",
    "no2_mean", "so2_mean", "india_aqi", "india_aqi_pm"
]
print(sample[columns].to_string(index=False))

print("\nValidation complete. No files were modified.")
