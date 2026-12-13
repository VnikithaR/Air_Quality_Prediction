# ML-Based Air Quality Prediction System

## 1. Project Overview

The ML-Based Air Quality Prediction System is a machine learning web application that estimates next-day Air Quality Index (AQI) using historical air quality data. It provides a web interface for predictions, historical prediction records, charts, and model evaluation.

The project uses Python, Flask, Pandas, Scikit-learn, SQLite, and Chart.js.

## 2. Objectives

- Analyze historical air quality datasets.
- Preprocess and prepare data for machine learning.
- Train and evaluate regression models.
- Estimate next-day AQI using pollutant measurements.
- Display predictions and historical information through a web interface.
- Store prediction history in an SQLite database.
- Visualize model performance and prediction errors.

## 3. Technologies Used

| Component | Technology |
|---|---|
| Programming language | Python |
| Backend framework | Flask |
| Frontend | HTML, CSS, JavaScript, Bootstrap |
| Machine learning | Scikit-learn |
| Data processing | Pandas, NumPy |
| Visualization | Matplotlib, Chart.js |
| Database | SQLite |
| Model storage | Joblib |
| Development environment | Visual Studio Code |

## 4. Main Features

- AQI prediction using a trained Random Forest model.
- Separate next-day prediction page using the additional dataset.
- City selection for the additional dataset prediction.
- Historical prediction records.
- Dashboard with charts.
- Input validation and error handling.
- Warning and disclaimer for estimated AQI values.
- Model comparison and feature importance analysis.

## 5. Project Structure

```text
Air_Quality_Prediction/
├── app.py
├── preprocess.py
├── prepare_ml_data.py
├── prepare_new_ml_data.py
├── train_model.py
├── train_new_dataset_model.py
├── predict.py
├── predict_new_dataset.py
├── evaluate_model.py
├── compare_models.py
├── analyze_new_model.py
├── validate_new_dataset.py
├── air_quality.db
├── data/
│   ├── raw/
│   └── processed/
├── ml/
│   ├── aqi_model.pkl
│   └── aqi_model_new_dataset.pkl
├── reports/
│   ├── eda/
│   └── model/
├── templates/
├── docs/
└── .venv/
```

This is a representative structure. Keep only filenames and folders that actually exist in your project.

## 6. Requirements

- Windows 10 or later
- Python 3.10 or another Python version compatible with the installed packages
- pip
- A web browser
- Project datasets and trained model files

## 7. Installation and Execution

Open PowerShell in the project directory.

### Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If setting up the project on a new computer, create a new virtual environment first:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies listed in `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
```

Start the web application:

```powershell
python app.py
```

Open the application in a browser:

http://127.0.0.1:5000

## 8. Model Evaluation

The original dataset experiment recorded the following results:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 19.55 | 36.23 | 0.8382 |
| Linear Regression | 24.81 | 39.29 | 0.8097 |
| Decision Tree | 28.15 | 48.69 | 0.7078 |

The additional dataset Random Forest model recorded an MAE of 21.39, an RMSE of 33.13, and an R² score of 0.7883 on its test set.

The models use different datasets and prediction targets. Their metrics are not a direct head-to-head comparison. Prediction errors are higher for the extreme AQI range.

## 9. Limitations

- Predictions depend on the quality and coverage of historical data.
- The additional dataset prediction uses the latest available historical feature record for the selected city.
- The application does not automatically retrieve live pollutant measurements.
- Accuracy may vary across cities and AQI ranges.
- Predictions are estimates, not official AQI readings or health advisories.

## 10. Future Enhancements

- Integration with a reliable live air quality API.
- Improved time-series forecasting models.
- More extensive testing on independent datasets.
- Improved handling of extreme pollution events.
- Deployment to a cloud hosting platform.
- Additional visualizations and downloadable reports.

## 11. Disclaimer

This application is developed for academic and educational purposes. Predicted AQI values are estimates and should not replace official air quality monitoring data or public health guidance.