
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "ml_dataset.csv"
REPORT_DIR = BASE_DIR / "reports" / "model"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Next_Day_AQI"
POLLUTANTS = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"
]


def build_pipeline(model, numeric_features, categorical_features):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", model)
    ])


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = df.sort_values(["Date", "City"]).reset_index(drop=True)

    feature_columns = ["City"] + POLLUTANTS
    df = df.dropna(subset=[TARGET])

    X = df[feature_columns]
    y = df[TARGET]

    # Chronological holdout: earlier records for training,
    # later records for testing.
    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    numeric_features = POLLUTANTS
    categorical_features = ["City"]

    models = {
        "Dummy Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            random_state=42,
            min_samples_leaf=2
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2
        )
    }

    results = []

    for name, estimator in models.items():
        print(f"Training and evaluating: {name}")

        pipeline = build_pipeline(
            estimator,
            numeric_features,
            categorical_features
        )

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)

        results.append({
            "Model": name,
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "R2": round(r2, 4)
        })

    results_df = pd.DataFrame(results).sort_values(
        "MAE", ascending=True
    )

    output_csv = REPORT_DIR / "model_comparison.csv"
    results_df.to_csv(output_csv, index=False)

    print("\nMODEL COMPARISON RESULTS")
    print(results_df.to_string(index=False))
    print(f"\nResults saved to: {output_csv}")

    # Plot model errors; lower is better.
    plot_df = results_df.sort_values("MAE")

    plt.figure(figsize=(10, 6))
    plt.bar(plot_df["Model"], plot_df["MAE"])
    plt.title("Model Comparison - Mean Absolute Error")
    plt.xlabel("Machine Learning Model")
    plt.ylabel("Mean Absolute Error (AQI points)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    chart_path = REPORT_DIR / "model_comparison.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()

    print(f"Comparison chart saved to: {chart_path}")


if __name__ == "__main__":
    main()
