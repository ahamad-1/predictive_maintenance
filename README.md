# 🏭 Project Overheat: Predictive Maintenance AI

A machine learning model that predicts catastrophic motor failures in automated warehouse sorting robots **24 hours before they happen**, so repairs can be scheduled proactively instead of after a \$50,000-per-minute shutdown.

## Problem
Drive motors in sorting robots overheat and fail unexpectedly. IoT sensors log temperature, vibration and voltage every hour (10,000 hours of data, only 15 failures).

## Approach
1. **Rolling-window features:** 12-hour rolling mean of temperature and 12-hour rolling standard deviation of vibration, to capture sustained degradation rather than one-off spikes.
2. **Target shifting:** the failure label is shifted back 24 hours, so the model predicts the future instead of the present.
3. **Chronological split:** the first 80% of the timeline is used for training and the last 20% for testing, with no shuffling, to prevent time leakage.
4. **Imbalance handling:** a Random Forest with `class_weight='balanced'`, since failures are extremely rare.
5. **Explainability:** feature importances show which sensor metrics lead a failure.

## Results
- Caught 2 of 3 failures in the test period (recall 0.67) with 3 false alarms in about 2,000 hours.
- Top indicators: raw vibration (38%), 12-hour average temperature (30%), raw temperature (23%), 12-hour vibration variability (6%). Voltage contributed little (3%).
- **Caveat:** only 3 failures fall in the test set, so results are indicative and should be re-validated on more data.

## Files
- `predictive_maintenance_final.ipynb`: full analysis notebook
- `iot_sensor_telemetry.csv`: sensor dataset

## How to run
Open the notebook in Google Colab or Jupyter, make sure the CSV is in the same folder, and run all cells.

**Tech stack:** Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn
