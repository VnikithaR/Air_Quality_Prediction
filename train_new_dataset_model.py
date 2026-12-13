
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed" / "new_dataset_ml.csv"
MODEL_PATH = BASE_DIR / "ml" / "aqi_model_new_dataset.pkl"
REPORT_DIR = BASE_DIR / "reports" / "model"

# Load prepared data
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

numeric_features = [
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
categorical_features = ["city"]
feature_columns = categorical_features + numeric_features
target_column = "Next_Day_AQI"

# Split chronologically by unique dates.
# Leave a one-day boundary gap so training labels do not overlap
# the first test date.
unique_dates = np.sort(df["date"].dropna().unique())
cutoff_index = int(len(unique_dates) * 0.80)
test_start = pd.Timestamp(unique_dates[cutoff_index])

train_end_exclusive = test_start - pd.Timedelta(days=1)

train_df = df[df["date"] < train_end_exclusive].copy()
test_df = df[df["date"] >= test_start].copy()

if train_df.empty or test_df.empty:
    raise ValueError("Training or testing data is empty. Check the date split.")

X_train = train_df[feature_columns]
y_train = train_df[target_column]

X_test = test_df[feature_columns]
y_test = test_df[target_column]

# Preprocess numeric and city features
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features,
        ),
        (
            "city",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
    ]
)

# Build model pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
                min_samples_leaf=2,
            ),
        ),
    ]
)

print("Training Random Forest model...")
print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Last training feature date:", train_df["date"].max().date())
print("First testing feature date:", test_df["date"].min().date())

model.fit(X_train, y_train)

# Evaluate only on the later test period
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nTEST SET RESULTS")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2:   {r2:.4f}")

# Save model separately; do not overwrite the existing model
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)

# Save metrics
REPORT_DIR.mkdir(parents=True, exist_ok=True)

metrics = pd.DataFrame(
    [
        {
            "Model": "Random Forest - New Dataset",
            "Train_Records": len(train_df),
            "Test_Records": len(test_df),
            "Test_Start_Date": test_df["date"].min().date(),
            "Test_End_Date": test_df["date"].max().date(),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        }
    ]
)

metrics_path = REPORT_DIR / "new_dataset_model_metrics.csv"
metrics.to_csv(metrics_path, index=False)

# Save individual test predictions for later analysis
prediction_results = pd.DataFrame(
    {
        "date": test_df["date"].values,
        "city": test_df["city"].values,
        "actual_next_day_aqi": y_test.values,
        "predicted_next_day_aqi": predictions,
    }
)

prediction_path = REPORT_DIR / "new_dataset_test_predictions.csv"
prediction_results.to_csv(prediction_path, index=False)

print("\nSAVED FILES")
print("Model:", MODEL_PATH)
print("Metrics:", metrics_path)
print("Test predictions:", prediction_path)

print("\nModel training and evaluation complete.")
print("These results apply to the new dataset and its target definition.")
