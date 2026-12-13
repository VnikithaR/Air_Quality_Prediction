
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "ml" / "aqi_model_new_dataset.pkl"
DATA_PATH = BASE_DIR / "data" / "processed" / "new_dataset_ml.csv"

model = joblib.load(MODEL_PATH)
data = pd.read_csv(DATA_PATH, parse_dates=["date"])

cities = sorted(data["city"].dropna().unique())

print("\nAIR QUALITY PREDICTION")
print("-" * 35)

for index, city_name in enumerate(cities, start=1):
    print(f"{index:2}. {city_name}")

while True:
    choice = input("\nEnter city number or city name: ").strip()

    if choice.isdigit() and 1 <= int(choice) <= len(cities):
        city = cities[int(choice) - 1]
        break

    matches = [name for name in cities if name.lower() == choice.lower()]
    if matches:
        city = matches[0]
        break

    print("Invalid choice. Enter a listed number or city name.")

# Get latest available feature record for the selected city
city_data = data[data["city"] == city].sort_values("date")
latest = city_data.iloc[-1]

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

input_data = pd.DataFrame(
    [{column: latest[column] for column in feature_columns}]
)

prediction = float(model.predict(input_data)[0])

print("\nPREDICTION RESULT")
print("-" * 35)
print("City:", city)
print("Latest available measurements date:", latest["date"].date())
print(f"Estimated next-day AQI: {prediction:.2f}")
print(f"Rounded AQI estimate: {round(prediction)}")

print("\nNote: This uses historical dataset measurements,")
print("not live pollution data. Actual AQI may differ.")
