
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Paths
INPUT_FILE = Path("data/processed/cleaned_city_day.csv")
OUTPUT_DIR = Path("reports/eda")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned data
df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])

sns.set_theme(style="whitegrid")

print("Dataset shape:", df.shape)
print("\nAQI summary:")
print(df["AQI"].describe())

print("\nAQI categories:")
print(df["AQI_Bucket"].value_counts())

# 1. AQI distribution
plt.figure(figsize=(9, 5))
sns.histplot(df["AQI"].dropna(), bins=40, kde=True)
plt.title("Distribution of Air Quality Index (AQI)")
plt.xlabel("AQI")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "aqi_distribution.png")
plt.close()

# 2. Monthly average AQI trend
monthly_aqi = (
    df.groupby(df["Date"].dt.to_period("M"))["AQI"]
    .mean()
    .sort_index()
)

plt.figure(figsize=(12, 5))
monthly_aqi.index = monthly_aqi.index.astype(str)
monthly_aqi.plot()
plt.title("Monthly Average AQI Trend")
plt.xlabel("Month")
plt.ylabel("Average AQI")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "monthly_aqi_trend.png")
plt.close()

# 3. Ten cities with highest average AQI
city_aqi = (
    df.groupby("City")["AQI"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10, 6))
city_aqi.sort_values().plot(kind="barh")
plt.title("10 Cities with Highest Average AQI")
plt.xlabel("Average AQI")
plt.ylabel("City")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "city_aqi_comparison.png")
plt.close()

# 4. Correlation between AQI and pollutant measurements
pollutants = [
    "PM2.5", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3", "Benzene",
    "Toluene", "Xylene", "AQI"
]

correlation = df[pollutants].corr()

plt.figure(figsize=(12, 9))
sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    annot=False,
    linewidths=0.3
)
plt.title("Correlation Between AQI and Pollutants")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "pollutant_correlation.png")
plt.close()

print("\nEDA completed successfully!")
print("Charts saved in:", OUTPUT_DIR)
