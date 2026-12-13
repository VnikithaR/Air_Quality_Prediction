
import pandas as pd

df = pd.read_csv("data/processed/ml_dataset.csv")

print("Next-day AQI statistics:")
print(df["Next_Day_AQI"].describe())

print("\nHighest next-day AQI values:")
print(
    df[["City", "Date", "Next_Day_AQI"]]
    .sort_values("Next_Day_AQI", ascending=False)
    .head(10)
)

print("\nPollutant statistics:")
print(df[
    ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
     "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
].describe())
