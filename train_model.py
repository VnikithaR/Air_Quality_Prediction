
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# File paths
DATA_FILE = Path("data/processed/ml_dataset.csv")
MODEL_DIR = Path("ml")
REPORT_DIR = Path("reports/model")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_FILE, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

feature_cols = [
    "City", "PM2.5", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3",
    "Benzene", "Toluene", "Xylene"
]
target_col = "Next_Day_AQI"

X = df[feature_cols]
y = df[target_col]

# Chronological split: first 80% for training, last 20% for testing
split_index = int(len(df) * 0.80)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

# Preprocessing: impute missing values and encode city
numeric_features = [col for col in feature_cols if col != "City"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, ["City"])
])

# Baseline model for comparison
baseline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", DummyRegressor(strategy="mean"))
])

# Random Forest model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=2
    ))
])

print("Training baseline model...")
baseline.fit(X_train, y_train)
baseline_predictions = baseline.predict(X_test)

print("Training Random Forest model...")
model.fit(X_train, y_train)
predictions = model.predict(X_test)

def show_metrics(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print(f"\n{name}")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²:   {r2:.4f}")

show_metrics("Baseline Model", y_test, baseline_predictions)
show_metrics("Random Forest Model", y_test, predictions)

# Save the trained pipeline
joblib.dump(model, MODEL_DIR / "aqi_model.pkl")
print("\nModel saved to:", MODEL_DIR / "aqi_model.pkl")

# Save test predictions for analysis
results = pd.DataFrame({
    "Actual_AQI": y_test.to_numpy(),
    "Predicted_AQI": predictions
})
results.to_csv(REPORT_DIR / "test_predictions.csv", index=False)

# Actual vs predicted chart
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.4)
min_value = min(y_test.min(), predictions.min())
max_value = max(y_test.max(), predictions.max())
plt.plot([min_value, max_value], [min_value, max_value], "r--")
plt.xlabel("Actual Next-Day AQI")
plt.ylabel("Predicted Next-Day AQI")
plt.title("Actual vs Predicted Next-Day AQI")
plt.tight_layout()
plt.savefig(REPORT_DIR / "actual_vs_predicted.png")
plt.close()

print("Prediction results saved to:", REPORT_DIR / "test_predictions.csv")
print("Evaluation chart saved to:", REPORT_DIR / "actual_vs_predicted.png")
print("\nModel training and evaluation completed!")
