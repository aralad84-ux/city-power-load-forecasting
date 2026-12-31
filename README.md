# City Power Load Forecasting & Peak Management

A day-ahead machine learning pipeline that forecasts hourly electricity demand for a city, flags peak hours and suggests a battery schedule to reduce the daily peak. Built with scikit-learn and Streamlit.

![Prediction page](screenshots/prediction.png)

## Live Demo

You can try the project online:

[Launch the App](https://city-power-load-forecasting-3fko5tmm9zvvs86eq3ev3p.streamlit.app/)

## The problem
Electricity supply must match demand at every moment. Knowing tomorrow's peak hours in advance gives a grid operator time to prepare reserve capacity or shift load.

## Pipeline
`Data → Clustering → Day-type classification → Regression → Peak detection → Battery control`

| Step | Method | Purpose |
|---|---|---|
| Data preparation | Hourly resampling, 24 h and 168 h lag features | Capture daily and weekly habits |
| Clustering | KMeans (compared with Agglomerative and DBSCAN) | Label days as low, medium or high demand |
| Day-type classification | Bagging of decision trees | Predict the type of the coming day |
| Regression | Degree-2 polynomial linear regression | Forecast each hour's load |
| Peak detection | Bagging of logistic regression | Flag hours above the 75th percentile |
| Reinforcement learning | Tabular Q-learning (NumPy) | Schedule a simulated 16 MWh battery |

## Results (held-out days)
| Metric | Value |
|---|---|
| Regression R² | 0.977 (naive "same as yesterday": 0.954) |
| Regression RMSE | 2.57 MW |
| R² on a time-ordered split (last 20% of the year) | 0.976 (naive: 0.948) |
| Day-type accuracy | 90.3% |
| Peak-hour accuracy / F1 / AUC | 97.8% / 0.954 / 0.998 |
| Average daily peak reduction with battery | 4.1% (simulation) |

![Clustering](fig_clustering.png)
![Regression](fig_regression.png)
![Classification](fig_classification.png)
![Reinforcement learning](fig_reinforcement.png)
![Overfitting check](fig_overfit.png)

## Run it locally
```bash
pip install -r requirements.txt
python ml.py                      # trains the models; close the plot windows to finish
streamlit run app_en.py           # English interface
streamlit run app.py              # Persian interface
```

## Project structure
- `ml.py`: data preparation, training, evaluation and plots
- `app_en.py`, `app.py`: Streamlit interfaces (English, Persian)
- `power.csv`: dataset

## Limitations
- One city and one year of data.
- Evaluation uses the observed weather of the day, not a weather forecast.
- In manual prediction mode, recent load is estimated from monthly and weekday averages (R² about 0.95).
- The month feature was removed from regression after inspecting the time-ordered test, so that score is slightly optimistic.
- Bagging and the clustering feature add very little accuracy.
- The battery is a simplified simulation.

## Data
Salam, A. & El Hibaoui, A. (2018). *Power Consumption of Tetouan City* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5B034. Licensed under CC BY 4.0. The data is aggregated here to hourly values and summed across the three zones.

## Author
Negar Malekzadeh, computer Engineering student
