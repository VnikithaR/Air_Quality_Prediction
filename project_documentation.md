# Model Evaluation and Experimental Results

## 1. Experimental Setup

The Air Quality Prediction System uses machine learning to estimate next-day Air Quality Index (AQI) values from historical air quality observations.

Two datasets were used in the project:

- **Original dataset:** Historical city-wise air quality observations from 2015 to 2020.
- **Additional dataset:** City-wise air quality observations from August 2022 to October 2026.

Separate prediction pipelines were trained because the datasets contain different features and use different target definitions.

## 2. Algorithms Evaluated

The original dataset experiment compared the following algorithms:

1. Random Forest Regressor
2. Linear Regression
3. Decision Tree Regressor
4. Dummy Regressor baseline

The Random Forest model achieved the lowest MAE among these evaluated models.

## 3. Original Dataset Model Comparison

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Random Forest | 19.55 | 36.23 | 0.8382 |
| Linear Regression | 24.81 | 39.29 | 0.8097 |
| Decision Tree | 28.15 | 48.69 | 0.7078 |
| Dummy Baseline | 89.84 | 106.12 | -0.3879 |

The Random Forest model performed best among the evaluated algorithms on the original dataset test split. Its R² score indicates that it explained approximately 83.82% of the target variance on that test split.

## 4. Additional Dataset Model Results

A Random Forest Regressor was trained using a chronological training and testing split.

| Evaluation detail | Result |
|---|---|
| Training records | 61,000 |
| Testing records | 15,300 |
| Test period | December 2025 to October 2026 |
| MAE | 21.39 |
| RMSE | 33.13 |
| R² Score | 0.7883 |

The model obtained an R² score of 0.7883 on the test set. Its MAE was approximately 21.39 AQI units. These metrics describe performance on the evaluated test data and do not guarantee the same accuracy for future predictions.

## 5. Error Analysis by AQI Band

The additional dataset model's prediction errors varied across AQI ranges.

| Actual AQI band | Records | MAE |
|---|---:|---:|
| 0–50 | 214 | 6.37 |
| 51–100 | 3,202 | 11.86 |
| 101–200 | 9,128 | 18.88 |
| 201–300 | 2,011 | 35.33 |
| 301–400 | 576 | 47.89 |
| 401–500 | 169 | 100.43 |

The error analysis shows that prediction errors increased substantially in the highest AQI band. Therefore, the model should be used as an estimation tool rather than as a substitute for official air quality measurements or health advisories.

## 6. Feature Importance

The feature importance analysis identified the following leading features:

- Maximum eight-hour ozone value (`o3_8h_max`)
- Mean PM2.5 value (`pm2_5_mean`)
- Mean PM10 value (`pm10_mean`)
- Maximum PM2.5 value (`pm2_5_max`)
- Maximum PM10 value (`pm10_max`)

The ozone feature had the highest reported importance in this Random Forest model. Feature importance indicates how the model used its inputs; it does not establish that a feature causes changes in AQI.

## 7. Conclusion

The experiments demonstrate that Random Forest regression can estimate next-day AQI from historical air quality features. The original dataset experiment showed better results than the other evaluated algorithms on its test split. The additional dataset model also achieved useful predictive performance, although errors were higher for elevated and extreme AQI values.

The system combines data preprocessing, model training, prediction, visualizations, and a Flask-based web interface. Future improvements may include additional independent datasets, more rigorous time-series validation, better representation of extreme pollution events, and integration with a reliable live air quality data source.