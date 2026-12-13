
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"

old_path = RAW_DIR / "city_day.csv"
new_path = RAW_DIR / "additional_air_quality.csv.csv"

old = pd.read_csv(old_path, low_memory=False)
new = pd.read_csv(new_path, low_memory=False)

old["Date"] = pd.to_datetime(old["Date"], errors="coerce")
new["date"] = pd.to_datetime(new["date"], errors="coerce")

def report(name, df, date_col, city_col, target_col):
    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)

    print("Rows:", len(df))
    print("Date range:", df[date_col].min(), "to", df[date_col].max())
    print("Unique cities:", df[city_col].nunique())
    print("Example cities:", sorted(
        df[city_col].dropna().astype(str).unique()
    )[:15])

    if target_col in df.columns:
        target = pd.to_numeric(df[target_col], errors="coerce")
        print(f"{target_col} summary:")
        print(target.describe().round(2).to_string())

report("ORIGINAL DATASET", old, "Date", "City", "AQI")
report("NEW DATASET", new, "date", "city", "india_aqi")

old_cities = set(
    old["City"].dropna().astype(str).str.strip().str.casefold()
)
new_cities = set(
    new["city"].dropna().astype(str).str.strip().str.casefold()
)

print("\nCITY OVERLAP")
print("Cities in both datasets:", len(old_cities & new_cities))
print("Only in original:", len(old_cities - new_cities))
print("Only in new:", len(new_cities - old_cities))

print("\nNEW DATASET TARGET CHECK")
print("india_aqi values outside 0-500:",
      ((new["india_aqi"] < 0) | (new["india_aqi"] > 500)).sum())

print("india_aqi_pm values outside 0-500:",
      ((new["india_aqi_pm"] < 0) | (new["india_aqi_pm"] > 500)).sum())

print("\nMonthly new-dataset record counts:")
print(
    new.dropna(subset=["date"])
       .assign(month=lambda x: x["date"].dt.to_period("M").astype(str))
       .groupby("month")
       .size()
       .to_string()
)
