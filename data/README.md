# Data

This directory is intentionally gitignored to keep the repository lightweight.

## Getting the dataset

1. Go to Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Download `creditcard.csv` (144 MB)
3. Place it at `data/raw/creditcard.csv`

## Dataset summary

| Field         | Value                                  |
|---------------|----------------------------------------|
| Source        | ULB Machine Learning Group             |
| Transactions  | 284,807                                |
| Fraud cases   | 492 (0.172%)                           |
| Features      | V1–V28 (PCA), Amount, Time, Class      |
| Time period   | September 2013, European cardholders   |

V1–V28 are principal components obtained with PCA.
The only features which have not been transformed with PCA are `Time` and `Amount`.
`Class` is the response variable: 1 = fraud, 0 = legitimate.

## Training artifacts

`make train` writes (all gitignored):

- `models/model_bundle.joblib` — ONE file: fitted pipeline (Amount scaler + selected model), probability calibrator, feature schema, metadata
- `models/shap_explainer.pkl`  — SHAP explainer (only when the selected model is XGBoost)
- `reports/model_comparison.csv`, `reports/phase2_summary.json`, `reports/calibration.png`, `reports/shap_beeswarm.png`
- `mlflow.db` / `mlruns/`      — local MLflow tracking state
