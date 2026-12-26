# End-to-End Customer Churn Prediction Pipeline

Predicts whether an online-store customer will stop placing completed orders in the 90 days after a snapshot date.

## Run
    pip install -r requirements.txt
    python generate_data.py      # builds data/customers.csv, data/orders.json, data/behavior.db
    python churn_pipeline.py     # ETL -> features -> model -> metrics, roc_curve.png, churn_model.joblib, warehouse.db

## Design
- Extract: CSV (profiles), nested JSON (orders > items, shipping), SQLite (sessions, support tickets)
- Transform: JSON flattening, SQL aggregation, behavioural features (recency, frequency, revenue, cancellation rate, trend, sessions, tickets)
- Load: feature tables saved to warehouse.db
- Model: Scikit-learn Pipeline (imputation, log transform, scaling, one-hot) + logistic regression, C tuned by 5-fold CV
- Leakage prevention: features use only data <= snapshot date; label uses only completed orders in the next 90 days; only previously active customers are scored; out-of-time validation (train 2026-01-01, test 2026-04-01)

## Results (synthetic data, seed 42)
See the printed output of churn_pipeline.py. Hold-out ROC-AUC and out-of-time ROC-AUC are both above 0.84.
