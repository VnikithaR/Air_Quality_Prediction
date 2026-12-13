
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
REPORT_DIR = BASE_DIR / "reports" / "model"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

files_to_check = {
    "Original model comparison": REPORT_DIR / "model_comparison.csv",
    "New dataset model metrics": REPORT_DIR / "new_dataset_model_metrics.csv",
    "New dataset AQI-band errors": REPORT_DIR / "new_dataset_error_by_aqi_band.csv",
    "New dataset feature importance": REPORT_DIR / "new_dataset_feature_importance.csv",
}

report_lines = [
    "ML-BASED AIR QUALITY PREDICTION SYSTEM",
    "FINAL MODEL EVALUATION REPORT",
    "=" * 55,
    "",
    "Note: The models use different datasets and prediction targets.",
    "Their metrics should not be treated as a direct comparison.",
    "",
]

for title, file_path in files_to_check.items():
    report_lines.append(title)
    report_lines.append("-" * 55)

    if file_path.exists():
        try:
            df = pd.read_csv(file_path)
            report_lines.append(df.to_string(index=False))
        except Exception as exc:
            report_lines.append(f"Could not read file: {exc}")
    else:
        report_lines.append(f"File not found: {file_path.name}")

    report_lines.append("")

output_path = REPORT_DIR / "final_model_evaluation_report.txt"
output_path.write_text("\n".join(report_lines), encoding="utf-8")

print("Final evaluation report created:")
print(output_path)
print("\nReport preview:\n")
print("\n".join(report_lines[:25]))
