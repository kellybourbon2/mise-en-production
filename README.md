dataset link : https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## To run the code : 

```bash
bash install.sh
uv run python -m credit_fraud.main
uv run uvicorn credit_fraud.api.app:app --app-dir src --reload
```

Then go to  PORTS, Forwarded Address, right click on the link, open in Browser

The deployment of the app is managed via the repo GitOps : https://github.com/remi-guy/mise-en-production-deployment.git


# Credit Card Fraud Detection – Deployment Project (S3 Data Source)
## Context

This project is part of a machine learning production course. It uses a credit card transactions dataset stored on an S3-compatible object storage. Fraudulent transactions are extremely rare (~0.17%), resulting in a highly imbalanced dataset.

The primary goal is to deploy an operational fraud detection model, not necessarily to maximize predictive performance.

## Script Overview

The Python script (fraud_detection_deployment_s3.py) implements a complete data-to-model pipeline:

- Environment Setup

Imports required libraries: pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn, s3fs

Sets plotting style and reproducible random seed

- Data Loading

Reads creditcard.csv from an S3 bucket using s3fs

Displays dataset preview, info, and checks for missing values

- Data Preprocessing

Robust scaling of Amount and Time to handle outliers

Removes original columns and inserts scaled features for clarity

Separates features (X) and target (y)

Stratified train-test split to maintain fraud proportion

- Cost-Sensitive Learning

Calculates scale_pos_weight for XGBoost based on class imbalance

Trains a weighted XGBoost model to penalize misclassification of frauds

- Evaluates performance using:

Recall, Precision, F1-score

ROC-AUC, PR-AUC

Visualizes confusion matrix

- Hyperparameter Optimization

Performs RandomizedSearchCV to tune XGBoost parameters (n_estimators, learning_rate, max_depth, etc.)

Evaluates the optimized model

Generates confusion matrix for optimized predictions

- Threshold Tuning & Business Impact

Calculates Precision-Recall curve

Finds optimal classification threshold to maximize F1-score

Generates confusion matrix and metrics at the optimal threshold

- Provides business interpretation:
    Total blocked transactions

True positives (fraud correctly detected)

False positives (legitimate transactions blocked)

Missed frauds (false negatives)

## Deployment Goal

End-to-end pipeline: S3 data → preprocessing → model → fraud prediction

Reusable and shareable model for multiple users

Balances security (catch all frauds) vs customer reliability (avoid false alerts)

## Expected Outcome

A trained XGBoost model ready to process new transactions

Optimal threshold for business trade-offs

Visualizations: PR curve, confusion matrices

Key performance metrics and business impact insights

## Usage Instructions

- Install dependencies:

pip install matplotlib numpy pandas scikit-learn seaborn xgboost s3fs

- Configure S3 access:
Update the script with your bucket and path:

MY_BUCKET = "remiguy"
CHEMIN_FICHIER = "diffusion/mep/data/raw/creditcard.csv"

- Run the script:

python fraud_detection_deployment_s3.py

- Outputs generated:

Confusion matrices (weighted and optimized XGBoost)

Precision-Recall curve with optimal F1 threshold

Business metrics: blocked transactions, detected frauds, false positives, missed frauds

Best hyperparameters for XGBoost

- Using the trained model on new data:

from joblib import load

best_xgb = load("best_xgb.joblib")
y_probs = best_xgb.predict_proba(new_data)[:, 1]

Apply optimal threshold
y_pred = (y_probs >= best_threshold).astype(int)

# Notes

Dataset is highly imbalanced → precision, recall, and PR-AUC are more informative than accuracy

Optimal threshold allows fine-tuning the trade-off between financial risk (missed frauds) and commercial risk (false positives)





