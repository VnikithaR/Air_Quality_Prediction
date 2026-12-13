from flask import Flask, render_template, request

import sqlite3
import json
from datetime import datetime
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

app = Flask(__name__)

# --------------------------------------------------
# File paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "ml" / "aqi_model.pkl"
DATA_PATH = BASE_DIR / "data" / "processed" / "ml_dataset.csv"
HISTORY_DATA_PATH = (
    BASE_DIR / "data" / "processed" / "cleaned_city_day.csv"
)
DB_PATH = BASE_DIR / "air_quality.db"

NEW_MODEL_PATH = BASE_DIR / "ml" / "aqi_model_new_dataset.pkl"
NEW_DATA_PATH = (
    BASE_DIR / "data" / "processed" / "new_dataset_ml.csv"
)
# --------------------------------------------------
# Database connection and initialization
# --------------------------------------------------

def get_db_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with get_db_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                city TEXT NOT NULL,
                predicted_aqi REAL NOT NULL,
                category TEXT NOT NULL,
                pollutant_data TEXT,
                created_at TEXT NOT NULL
            )
        """)


init_db()


# --------------------------------------------------
# Load trained model and dataset
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"ML dataset not found: {DATA_PATH}"
    )

model = joblib.load(MODEL_PATH)
dataset = pd.read_csv(DATA_PATH)

if "City" not in dataset.columns:
    raise ValueError(
        "The ML dataset must contain a 'City' column."
    )

cities = sorted(
    dataset["City"].dropna().unique().tolist()
)


# Pollutant inputs expected by the prediction form
POLLUTANTS = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"
]


# --------------------------------------------------
# AQI category helper
# --------------------------------------------------

def get_category(aqi):
    if aqi > 500:
        return "Above standard AQI scale"
    elif aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    else:
        return "Severe"


# --------------------------------------------------
# Home page and AQI prediction
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    form_values = {}

    if request.method == "POST":
        city = request.form.get("city", "").strip()
        form_values["city"] = city

        try:
            # Validate selected city
            if city not in cities:
                raise ValueError(
                    "Please select a city from the list."
                )

            input_values = {"City": city}

            # Read and validate pollutant measurements
            for pollutant in POLLUTANTS:
                raw_value = request.form.get(
                    pollutant, ""
                ).strip()

                form_values[pollutant] = raw_value

                # Missing measurements are represented by NaN.
                # The model pipeline must support missing values.
                if raw_value == "":
                    input_values[pollutant] = np.nan
                    continue

                try:
                    value = float(raw_value)
                except ValueError:
                    raise ValueError(
                        f"{pollutant} must contain a valid number."
                    )

                if not np.isfinite(value) or value < 0:
                    raise ValueError(
                        f"{pollutant} must be a finite, "
                        "non-negative number."
                    )

                input_values[pollutant] = value

            # Build model input
            input_df = pd.DataFrame([input_values])

            # Generate prediction
            prediction = float(model.predict(input_df)[0])

            if not np.isfinite(prediction):
                raise ValueError(
                    "The model returned an invalid prediction."
                )

            # Prevent negative AQI values
            prediction = max(0.0, prediction)

            predicted_category = get_category(prediction)

            # Build result for templates/index.html
            result = {
                "city": city,
                "aqi": round(prediction, 2),
                "category": predicted_category,
                "out_of_range": prediction > 500,
                "message": (
                    "This prediction is above the standard "
                    "0–500 AQI scale. Treat it cautiously and "
                    "verify the input measurements."
                    if prediction > 500
                    else
                    "This is a machine-learning estimate, "
                    "not an official measured AQI reading."
                )
            }

            # Prepare pollutant measurements for database storage
            saved_pollutants = {
                key: (
                    None if pd.isna(value) else float(value)
                )
                for key, value in input_values.items()
                if key != "City"
            }

            # Save prediction to SQLite
            with get_db_connection() as connection:
                connection.execute(
                    """
                    INSERT INTO predictions (
                        city,
                        predicted_aqi,
                        category,
                        pollutant_data,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        city,
                        round(prediction, 2),
                        predicted_category,
                        json.dumps(saved_pollutants),
                        datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    )
                )

        except (ValueError, TypeError) as exc:
            error = str(exc) or (
                "Please check your input values."
            )

    return render_template(
        "index.html",
        cities=cities,
        pollutants=POLLUTANTS,
        result=result,
        error=error,
        form_values=form_values
    )


# --------------------------------------------------
# Dashboard
# --------------------------------------------------

@app.route("/dashboard")
def dashboard():

    if not HISTORY_DATA_PATH.exists():
        return (
            f"Dashboard dataset not found: {HISTORY_DATA_PATH}",
            500
        )

    # Load historical air quality data
    history_data = pd.read_csv(
        HISTORY_DATA_PATH,
        parse_dates=["Date"]
    )

    required_columns = {"Date", "City", "AQI"}

    if not required_columns.issubset(history_data.columns):
        return (
            "Dashboard dataset must contain Date, City, and AQI columns.",
            500
        )

    history_data = history_data.dropna(
        subset=["AQI", "Date", "City"]
    ).copy()

    if history_data.empty:
        average_aqi = 0
        total_records = 0
        total_cities = 0
        months = []
        monthly_values = []
        city_names = []
        city_values = []
        category_names = []
        category_values = []

    else:
        # Summary cards
        average_aqi = round(
            float(history_data["AQI"].mean()), 2
        )

        total_records = int(len(history_data))
        total_cities = int(history_data["City"].nunique())

        # Monthly average AQI
        history_data["Month"] = (
            history_data["Date"]
            .dt.to_period("M")
            .astype(str)
        )

        monthly_data = (
            history_data.groupby("Month")["AQI"]
            .mean()
            .round(2)
        )

        months = monthly_data.index.tolist()
        monthly_values = monthly_data.tolist()

        # Top 10 cities by average AQI
        city_data = (
            history_data.groupby("City")["AQI"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .round(2)
            .sort_values()
        )

        city_names = city_data.index.tolist()
        city_values = city_data.tolist()

        # AQI category distribution
        category_order = [
            "Good",
            "Satisfactory",
            "Moderate",
            "Poor",
            "Very Poor",
            "Severe"
        ]

        if "AQI_Bucket" in history_data.columns:
            category_data = (
                history_data["AQI_Bucket"]
                .value_counts()
                .reindex(category_order, fill_value=0)
            )

            category_names = category_data.index.tolist()
            category_values = category_data.tolist()

        else:
            # Derive categories if AQI_Bucket is unavailable
            category_data = history_data["AQI"].apply(
                get_category
            )

            category_data = category_data.replace(
                "Above standard AQI scale", "Severe"
            )

            category_data = (
                category_data.value_counts()
                .reindex(category_order, fill_value=0)
            )

            category_names = category_data.index.tolist()
            category_values = category_data.tolist()

    return render_template(
        "dashboard.html",
        average_aqi=average_aqi,
        total_records=total_records,
        total_cities=total_cities,
        months=months,
        monthly_values=monthly_values,
        city_names=city_names,
        city_values=city_values,
        category_names=category_names,
        category_values=category_values
    )


# --------------------------------------------------
# Prediction history and trend chart
# --------------------------------------------------

@app.route("/history")
def history():

    with get_db_connection() as connection:
        predictions = connection.execute(
            """
            SELECT
                id,
                city,
                predicted_aqi,
                category,
                pollutant_data,
                created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT 200
            """
        ).fetchall()

    # Convert SQLite rows to dictionaries for template rendering
    predictions = [
        dict(row) for row in predictions
    ]

    # The table remains newest-first.
    # The chart displays oldest-to-newest.
    chart_predictions = list(reversed(predictions))

    chart_labels = [
        row["created_at"]
        for row in chart_predictions
    ]

    chart_values = [
        round(float(row["predicted_aqi"]), 2)
        for row in chart_predictions
    ]

    chart_cities = [
        row["city"]
        for row in chart_predictions
    ]

    return render_template(
        "history.html",
        predictions=predictions,
        chart_labels=chart_labels,
        chart_values=chart_values,
        chart_cities=chart_cities
    )

@app.route("/new-prediction", methods=["GET", "POST"])
def new_prediction():
    cities = []
    prediction = None
    selected_city = ""
    data_date = None
    rounded_prediction = None
    error = None

    try:
        new_model = joblib.load(NEW_MODEL_PATH)
        data = pd.read_csv(NEW_DATA_PATH, parse_dates=["date"])
        cities = sorted(data["city"].dropna().unique().tolist())

        if request.method == "POST":
            selected_city = request.form.get("city", "").strip()

            if selected_city not in cities:
                error = "Please select a valid city."
            else:
                city_data = data[data["city"] == selected_city]
                latest = city_data.sort_values("date").iloc[-1]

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

                input_data = pd.DataFrame([
                    {
                        column: latest[column]
                        for column in feature_columns
                    }
                ])

                prediction = float(new_model.predict(input_data)[0])
                rounded_prediction = round(prediction)
                data_date = latest["date"].strftime("%Y-%m-%d")

    except (OSError, ValueError, KeyError) as exc:
        app.logger.exception("New dataset prediction failed")
        error = "Unable to load the new prediction model or dataset."

    return render_template(
        "new_prediction.html",
        cities=cities,
        prediction=prediction,
        selected_city=selected_city,
        data_date=data_date,
        rounded_prediction=rounded_prediction,
        error=error,
    )
# --------------------------------------------------
# Run Flask application
# --------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)