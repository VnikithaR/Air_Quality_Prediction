
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent

PREDICTIONS_PATH = (
    BASE_DIR / "reports" / "model" / "new_dataset_test_predictions.csv"
)
MODEL_PATH = BASE_DIR / "ml" / "aqi_model_new_dataset.pkl"
REPORT_DIR = BASE_DIR / "reports" / "model"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load saved test predictions
df = pd.read_csv(PREDICTIONS_PATH)

actual = df["actual_next_day_aqi"]
predicted = df["predicted_next_day_aqi"]

# Compare against a simple baseline that predicts the test-set mean
baseline_prediction = np.full(len(actual), actual.mean())

print("\n1. MODEL VS BASELINE")
print(f"Random Forest MAE: {mean_absolute_error(actual, predicted):.2f}")
print(f"Baseline MAE:      {mean_absolute_error(actual, baseline_prediction):.2f}")
print(f"Random Forest RMSE: {np.sqrt(mean_squared_error(actual, predicted)):.2f}")
print(f"Baseline RMSE:      {np.sqrt(mean_squared_error(actual, baseline_prediction)):.2f}")
print(f"Random Forest R2:   {r2_score(actual, predicted):.4f}")
print(f"Baseline R2:        {r2_score(actual, baseline_prediction):.4f}")

# Analyze performance across actual AQI ranges
bins = [0, 50, 100, 200, 300, 400, 500]
labels = ["0-50", "51-100", "101-200", "201-300", "301-400", "401-500"]

df["AQI_Band"] = pd.cut(
    actual,
    bins=bins,
    labels=labels,
    include_lowest=True,
)

band_results = []

for band, group in df.groupby("AQI_Band", observed=False):
    if group.empty:
        continue

    band_results.append(
        {
            "AQI_Band": str(band),
            "Records": len(group),
            "MAE": mean_absolute_error(
                group["actual_next_day_aqi"],
                group["predicted_next_day_aqi"],
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    group["actual_next_day_aqi"],
                    group["predicted_next_day_aqi"],
                )
            ),
        }
    )

band_df = pd.DataFrame(band_results)
band_path = REPORT_DIR / "new_dataset_error_by_aqi_band.csv"
band_df.to_csv(band_path, index=False)

print("\n2. ERROR BY ACTUAL AQI BAND")
print(band_df.round(2).to_string(index=False))

# Load model and extract Random Forest feature importance
model = joblib.load(MODEL_PATH)

preprocessor = model.named_steps["preprocessor"]
regressor = model.named_steps["regressor"]

feature_names = preprocessor.get_feature_names_out()
importances = regressor.feature_importances_

importance_df = pd.DataFrame(
    {
        "Feature": feature_names,
        "Importance": importances,
    }
).sort_values("Importance", ascending=False)

importance_path = REPORT_DIR / "new_dataset_feature_importance.csv"
importance_df.to_csv(importance_path, index=False)

print("\n3. TOP 10 MODEL FEATURES")
print(importance_df.head(10).round(4).to_string(index=False))

# Plot actual vs predicted
plt.figure(figsize=(8, 6))
plt.scatter(actual, predicted, alpha=0.25)
plt.plot([0, 500], [0, 500], linestyle="--")
plt.xlim(0, 500)
plt.ylim(0, 500)
plt.xlabel("Actual Next-Day AQI")
plt.ylabel("Predicted Next-Day AQI")
plt.title("New Dataset: Actual vs Predicted AQI")
plt.tight_layout()
plt.savefig(
    REPORT_DIR / "new_dataset_actual_vs_predicted.png",
    dpi=150,
)
plt.close()

# Plot feature importance
top_features = importance_df.head(10).sort_values("Importance")

plt.figure(figsize=(9, 6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.xlabel("Feature Importance")
plt.title("Top 10 Random Forest Features")
plt.tight_layout()
plt.savefig(
    REPORT_DIR / "new_dataset_feature_importance.png",
    dpi=150,
)
plt.close()

print("\nSaved reports:")
print(band_path)
print(importance_path)
print(REPORT_DIR / "new_dataset_actual_vs_predicted.png")
print(REPORT_DIR / "new_dataset_feature_importance.png")
print("\nAnalysis complete.")
