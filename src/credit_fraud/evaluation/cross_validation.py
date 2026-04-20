"""
Cross-validation for the fraud detection model.
"""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from credit_fraud.config.settings import SEED
from credit_fraud.logger import get_logger

logger = get_logger(__name__)


def cross_validate_model(model, X_train, y_train, n_splits=5, seed=SEED):
    """
    Stratified cross-validation on the training set.

    Gives a more robust estimate of model performance than a single
    train/test split, especially on imbalanced data.

    Parameters :
    model : XGBClassifier
    X_train : pd.DataFrame
    y_train : pd.Series
    n_splits : int
    seed : int

    Returns :
    pd.DataFrame
        Summary table with mean and std for each metric.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    scoring = {
        "recall":    "recall",
        "precision": "precision",
        "f1":        "f1",
        "roc_auc":   "roc_auc",
        "pr_auc":    "average_precision",
    }

    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )

    summary = pd.DataFrame([{
        "Model":          "XGBoost (Weighted) - CV",
        "Recall_mean":    cv_results["test_recall"].mean(),
        "Recall_std":     cv_results["test_recall"].std(),
        "Precision_mean": cv_results["test_precision"].mean(),
        "Precision_std":  cv_results["test_precision"].std(),
        "F1_mean":        cv_results["test_f1"].mean(),
        "F1_std":         cv_results["test_f1"].std(),
        "ROC-AUC_mean":   cv_results["test_roc_auc"].mean(),
        "ROC-AUC_std":    cv_results["test_roc_auc"].std(),
        "PR-AUC_mean":    cv_results["test_pr_auc"].mean(),
        "PR-AUC_std":     cv_results["test_pr_auc"].std(),
    }])

    logger.info("--- Cross-validation results (training set only) ---")
    logger.info(summary.to_string(index=False))
    return summary
