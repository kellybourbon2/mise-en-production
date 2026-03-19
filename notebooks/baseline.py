# 1. Environment Setup

import duckdb
import warnings

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (recall_score, precision_score, f1_score,
                             roc_auc_score, average_precision_score,
                             confusion_matrix, precision_recall_curve)
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

sns.set(style="whitegrid", palette="muted")
pd.set_option('display.max_columns', None)
SEED = 42

# 2. Data Loading

MY_BUCKET = "remiguy"
CHEMIN_PARQUET = "diffusion/mep/data/raw/creditcard.parquet"

try:
    con = duckdb.connect(database=":memory:")
    query_definition = f"SELECT * FROM read_parquet('s3://{MY_BUCKET}/{CHEMIN_PARQUET}')"
    df = con.sql(query_definition).to_df()

except Exception as e:
    print(f"Error while loading data: {e}")
    raise

# Data preview
print(f"Dataset dimensions: {df.shape}")
print(df.head())

# Checking types and missing values
print("\nDataset Info:")
df.info()

# Checking for null values (normally none in this clean dataset)
print("\nMissing values:")
print(df.isnull().sum().max())


# 3. Data Preprocessing

# **Robust Scaling:** The `Amount` variable contains extreme values (outliers).
# **Stratified Split:** During the Train/Test split, we use the `stratify` option.
# This ensures that the proportion of frauds (0.17%) is kept identical in both datasets.

# 3.1. Separating Features / Target
X = df.drop('Class', axis=1)
y = df['Class']

# 3.2. Stratified Split (Important to keep fraud proportion in test and train)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=SEED, stratify=y)

# 3.3. Scaling of Amount and Time with a Pipeline
numeric_to_scale = ['Amount', 'Time']
remaining_features = [col for col in X_train.columns if col not in numeric_to_scale]

preprocessor = ColumnTransformer(
    transformers=[
        ('scaled_amount_time', RobustScaler(), numeric_to_scale),
        ('remaining_features', 'passthrough', remaining_features)
    ]
)

print("Data ready for the model!")
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

#  4. Algorithmic Approach: Cost-Sensitive Learning

# We indicate to the model that a classification error on the minority class (fraud) carries a
# significantly higher cost than an error on the majority class.
# This cost is calculated as the inverse of the imbalance ratio.
# XGBoost: scale_pos_weight parameter


# 4.1. Calculate the weighting factor for XGBoost
count_neg = y_train.value_counts()[0]
count_pos = y_train.value_counts()[1]
scale_weight = count_neg / count_pos
print(f"Calculated weighting factor: {scale_weight:.2f}")

# 4.2. Train XGBoost with class weighting
xgb_model = Pipeline([
    ('preprocessor', preprocessor),
    ('model', XGBClassifier(
        scale_pos_weight=scale_weight,
        eval_metric='logloss',
        random_state=SEED
    ))
])

# 4.3. Training and evaluation
print("Training XGBoost (Weighted)...")
xgb_model.fit(X_train, y_train)

y_pred = xgb_model.predict(X_test)
y_prob = xgb_model.predict_proba(X_test)[:, 1]

results_weighted_df = pd.DataFrame([{
    "Model": "XGBoost (Weighted)",
    "Recall": recall_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred),
    "F1-Score": f1_score(y_test, y_pred),
    "ROC-AUC": roc_auc_score(y_test, y_prob),
    "PR-AUC": average_precision_score(y_test, y_prob)
}])

# 4.4. Confusion matrix
plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap="Blues", cbar=False)
plt.title("XGBoost (Weighted)")
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.tight_layout()
plt.show()

print(results_weighted_df)

# 4.5. Cross-validation

# To obtain a more robust estimate of the model performance, we perform a
# stratified cross-validation on the training set only.
# This avoids relying on a single train/test split and gives a better view
# of the model stability on imbalanced data.

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

scoring = {
    'recall': 'recall',
    'precision': 'precision',
    'f1': 'f1',
    'roc_auc': 'roc_auc',
    'pr_auc': 'average_precision'
}

cv_results = cross_validate(
    xgb_model,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=-1,
    return_train_score=False
)

cv_summary_df = pd.DataFrame([{
    "Model": "XGBoost (Weighted) - CV",
    "Recall_mean": cv_results['test_recall'].mean(),
    "Recall_std": cv_results['test_recall'].std(),
    "Precision_mean": cv_results['test_precision'].mean(),
    "Precision_std": cv_results['test_precision'].std(),
    "F1_mean": cv_results['test_f1'].mean(),
    "F1_std": cv_results['test_f1'].std(),
    "ROC-AUC_mean": cv_results['test_roc_auc'].mean(),
    "ROC-AUC_std": cv_results['test_roc_auc'].std(),
    "PR-AUC_mean": cv_results['test_pr_auc'].mean(),
    "PR-AUC_std": cv_results['test_pr_auc'].std()
}])

print("\n--- Cross-validation results (training set only) ---")
print(cv_summary_df)


# 5. Hyperparameter Optimization and Final Results

# XGBoost: We perform a random search (RandomizedSearchCV) to find
# the optimal combination of parameters (learning rate, regularization, depth),
# as this algorithm is highly sensitive to its configuration.


warnings.filterwarnings('ignore')

# --- 5.a. Fine-tuning XGBoost (weighted) ---

param_grid_xgb = {
    'model__n_estimators': [100, 200, 300],
    'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
    'model__max_depth': [3, 5, 7, 10],
    'model__subsample': [0.6, 0.8, 1.0],
    'model__colsample_bytree': [0.6, 0.8, 1.0],
    'model__gamma': [0, 0.1, 0.2, 0.5]
}

xgb_base = Pipeline([
    ('preprocessor', preprocessor),
    ('model', XGBClassifier(
        scale_pos_weight=scale_weight,
        eval_metric='logloss',
        random_state=SEED
    ))
])

random_search = RandomizedSearchCV(
    estimator=xgb_base,
    param_distributions=param_grid_xgb,
    n_iter=20,
    scoring='average_precision',  # PR-AUC
    cv=3,
    verbose=0,
    random_state=SEED,
    n_jobs=-1
)

print("--- Starting XGBoost optimization (silent) ---")
random_search.fit(X_train, y_train)
best_xgb = random_search.best_estimator_
print(f"Best parameters found for XGBoost: {random_search.best_params_}")

# --- 5.b. Evaluation ---

y_pred = best_xgb.predict(X_test)
y_prob = best_xgb.predict_proba(X_test)[:, 1]

results_final_df = pd.DataFrame([{
    "Model": "XGBoost (Optimized)",
    "Recall": recall_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred),
    "F1-Score": f1_score(y_test, y_pred),
    "ROC-AUC": roc_auc_score(y_test, y_prob),
    "PR-AUC": average_precision_score(y_test, y_prob)
}])

# --- 5.c. Confusion matrix ---

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap="Greens", cbar=False)
plt.title("XGBoost (Optimized)")
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.tight_layout()
plt.show()

print("\n--- Results of optimized XGBoost ---")
print(results_final_df)


# 6. Final Performance Analysis
# We optimized the XGBoost hyperparameters to maximize PR-AUC. Let's examine
# the performance of the best model on the test set.

# The final model choice always depends on a business trade-off between two risks:

# Financial Risk (False Negatives): Letting a fraud slip through and having to reimburse it.
# Commercial Risk (False Positives): Incorrectly blocking a legitimate customer,
# generating frustration, and risking churn.

# 6.1 Final predictions with the optimized model (default threshold of 0.5)
y_pred_final = best_xgb.predict(X_test)

# Retrieve scores
recall_final = recall_score(y_test, y_pred_final)
precision_final = precision_score(y_test, y_pred_final)

print("--- Champion Model Performance (Optimized XGBoost) ---")
print(f"Recall (Security): {recall_final*100:.2f}%")
print(f"Precision (Reliability): {precision_final*100:.2f}%")

# Confusion Matrix
plt.figure(figsize=(7, 5))
cm = confusion_matrix(y_test, y_pred_final)
sns.heatmap(cm, annot=True, fmt='d', cmap="Greens", cbar=False)
plt.title("Final Confusion Matrix")
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.show()

# Business Interpretation
tn, fp, fn, tp = cm.ravel()
print("--- Business Impact ---")
print(f"Blocked Transactions: {tp + fp}")
print(f"Of which actual frauds (TP): {tp}")
print(f"Of which blocking errors (FP): {fp}")
print(f"\nMissed Frauds (FN): {fn}")


y_scores = best_xgb.predict_proba(X_test)[:, 1]

# 6.2. Calculate PR Curve
precisions, recalls, thresholds = precision_recall_curve(y_test, y_scores)

# 6.3. Find the optimal threshold for F1
# F1 = 2 * (precision * recall) / (precision + recall)
f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1])
# Handle potential NaN if precision + recall is 0
f1_scores = np.nan_to_num(f1_scores)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

print(f"Optimal Threshold for F1: {best_threshold:.4f}")
print(f"Best F1 Score: {f1_scores[best_idx]:.4f}")

# 6.4. Generate optimized predictions
y_pred_opt = (y_scores >= best_threshold).astype(int)

# --- Visualization ---
fig, ax = plt.subplots(1, 2, figsize=(15, 6))

# Plot A: Precision-Recall Curve
ax[0].plot(recalls, precisions, label='XGBoost', color='teal', lw=2)
ax[0].scatter(recalls[:-1][best_idx], precisions[:-1][best_idx], marker='o',
            color='red', label=f'Best F1 (Threshold={best_threshold:.2f})', zorder=5)
ax[0].set_title('Precision-Recall Curve')
ax[0].set_xlabel('Recall')
ax[0].set_ylabel('Precision')
ax[0].legend()
ax[0].grid(alpha=0.3)

# Plot B: Confusion Matrix at Optimal Threshold
cm_opt = confusion_matrix(y_test, y_pred_opt)
sns.heatmap(cm_opt, annot=True, fmt='d', cmap="Blues", cbar=False, ax=ax[1])
ax[1].set_title(f"Confusion Matrix (Threshold: {best_threshold:.2f})")
ax[1].set_ylabel('True Class')
ax[1].set_xlabel('Predicted Class')

plt.tight_layout()
plt.show()

# --- Business Impact Interpretation ---
tn, fp, fn, tp = cm_opt.ravel()
print(f"--- Champion Model Performance (Optimized @ {best_threshold:.2f}) ---")
print(f"Recall: {recall_score(y_test, y_pred_opt)*100:.2f}%")
print(f"Precision: {precision_score(y_test, y_pred_opt)*100:.2f}%")
print("\n--- Business Impact ---")
print(f"Total Blocked: {tp + fp} | True Positives: {tp} | False Positives: {fp}")
print(f"Missed Frauds: {fn}")