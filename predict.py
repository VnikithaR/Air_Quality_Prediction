
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

MODEL_FILE = Path("ml/aqi_model.pkl")

if not MODEL_FILE.exists():
    raise FileNotFoundError(
        "Trained model not found. Run python train_model.py first."
    )

model = joblib.load(MODEL_FILE)

pollutants = [
    "PM2.5", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3",
    "Benzene", "Toluene", "Xylene"
]

def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    return "Severe"

print("\n===================================")
print("   AIR QUALITY PREDICTION SYSTEM")
print("===================================")

city = input("Enter city name (e.g., Delhi): ").strip()

if not city:
    city = "Delhi"

print("\nEnter the current day's pollutant measurements.")
print("Press Enter to leave a value missing.\n")

values = {}

for pollutant in pollutants:
    while True:
        value = input(f"{pollutant}: ").strip()

        if value == "":
            values[pollutant] = np.nan
            break

        try:
            number = float(value)
            if number < 0:
                print("Please enter a non-negative value.")
                continue
            values[pollutant] = number
            break
        except ValueError:
            print("Invalid number. Please try again.")

input_data = pd.DataFrame([{
    "City": city,
    **values
}])

predicted_aqi = float(model.predict(input_data)[0])
predicted_aqi = max(0, predicted_aqi)
category = get_aqi_category(predicted_aqi)

print("\n===================================")
print("       PREDICTION RESULT")
print("===================================")
print("City:", city)
print(f"Predicted next-day AQI: {predicted_aqi:.2f}")
print("Predicted AQI category:", category)
print("===================================")
print("\nNote: This is an ML-based estimate,")
print("not an official AQI measurement.")
