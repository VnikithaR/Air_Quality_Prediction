
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[2]
REPORT_DIR = BASE_DIR / "reports" / "model"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Graph 1: Compare models trained on the original dataset
comparison_path = REPORT_DIR / "model_comparison.csv"

if comparison_path.exists():
    comparison = pd.read_csv(comparison_path)

    plt.figure(figsize=(9, 5))
    plt.bar(comparison["Model"], comparison["MAE"])
    plt.title("Original Dataset: Model Comparison (MAE)")
    plt.xlabel("Model")
    plt.ylabel("Mean Absolute Error (lower is better)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "original_model_comparison.png", dpi=200)
    plt.close()
    print("Created original_model_comparison.png")
else:
    print("Missing model_comparison.csv")

# Graph 2: Error across AQI bands for the new model
error_path = REPORT_DIR / "new_dataset_error_by_aqi_band.csv"

if error_path.exists():
    errors = pd.read_csv(error_path)

    plt.figure(figsize=(8, 5))
    plt.bar(errors["AQI_Band"].astype(str), errors["MAE"])
    plt.title("New Dataset: Prediction Error by AQI Band")
    plt.xlabel("Actual AQI Band")
    plt.ylabel("Mean Absolute Error (lower is better)")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "new_model_error_by_aqi_band.png", dpi=200)
    plt.close()
    print("Created new_model_error_by_aqi_band.png")
else:
    print("Missing new_dataset_error_by_aqi_band.csv")

# Graph 3: Feature importance for the new model
importance_path = REPORT_DIR / "new_dataset_feature_importance.csv"

if importance_path.exists():
    importance = pd.read_csv(importance_path)

    # Show only the ten most important features
    top = importance.sort_values(
        "Importance", ascending=False
    ).head(10).sort_values("Importance")

    plt.figure(figsize=(9, 6))
    plt.barh(top["Feature"], top["Importance"])
    plt.title("New Dataset: Top 10 Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "new_model_feature_importance.png", dpi=200)
    plt.close()
    print("Created new_model_feature_importance.png")
else:
    print("Missing new_dataset_feature_importance.csv")

print("\nGraph generation finished.")
