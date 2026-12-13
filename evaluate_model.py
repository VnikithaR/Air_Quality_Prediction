
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_FILE = Path("data/processed/ml_dataset.csv")
MODEL_FILE = Path("ml/aqi_model.pkl")

df = pd.read_csv(DATA_FILE, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

features = [
    "City", "PM2.5", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3",
    "Benzene", "Toluene", "Xylene"
]

split_index = int(len(df) * 0.80)
test = df.iloc[split_index:].copy()

X_test = test[features]
y_test = test["Next_Day_AQI"]

model = joblib.load(MODEL_FILE)
predictions = model.predict(X_test)

results = pd.DataFrame({
    "City": test["City"].values,
    "Date": test["Date"].values,
    "Actual_AQI": y_test.values,
    "Predicted_AQI": predictions
})

print("Overall test metrics")
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))
print("R2:", round(r2_score(y_test, predictions), 4))

print("\nError by actual AQI range")
results["AQI_Range"] = pd.cut(
    results["Actual_AQI"],
    bins=[-np.inf, 100, 200, 300, 500, np.inf],
    labels=["0-100", "101-200", "201-300", "301-500", "Above 500"]
)

for category, group in results.groupby("AQI_Range", observed=False):
    if len(group) > 0:
        print(
            f"{category}: records={len(group)}, "
            f"MAE={mean_absolute_error(group['Actual_AQI'], group['Predicted_AQI']):.2f}"
        )

print("\nLargest actual AQI values in test set")
print(
    results.sort_values("Actual_AQI", ascending=False)
    [["City", "Date", "Actual_AQI", "Predicted_AQI"]]
    .head(10).to_string(index=False)
)
