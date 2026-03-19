"""
Model evaluation: scalar metrics + business impact summary.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    recall_score, precision_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix,
)
from credit_fraud.logger import get_logger
logger = get_logger(__name__)


class ModelScores:
    """All classification metrics in one place."""

    def __init__(self, model_name, recall, precision, f1, roc_auc, pr_auc):
        self.model_name = model_name
        self.recall     = recall
        self.precision  = precision
        self.f1         = f1
        self.roc_auc    = roc_auc
        self.pr_auc     = pr_auc

    def to_series(self):
        return pd.Series({
            "Model":     self.model_name,
            "Recall":    self.recall,
            "Precision": self.precision,
            "F1-Score":  self.f1,
            "ROC-AUC":   self.roc_auc,
            "PR-AUC":    self.pr_auc,
        })


class BusinessImpact:
    """Confusion-matrix breakdown in business terms."""

    def __init__(self, true_positives, false_positives, false_negatives, true_negatives):
        self.true_positives  = true_positives
        self.false_positives = false_positives
        self.false_negatives = false_negatives
        self.true_negatives  = true_negatives

    @property
    def total_blocked(self):
        return self.true_positives + self.false_positives

    def report(self):
        return (
            f"  Blocked transactions : {self.total_blocked:,}\n"
            f"    |-- Actual frauds (TP)   : {self.true_positives:,}\n"
            f"    |-- Wrongly blocked (FP) : {self.false_positives:,}\n"
            f"  Missed frauds (FN)   : {self.false_negatives:,}"
        )


def evaluate(model_name, y_true, y_pred, y_prob):
    """
    Compute all classification metrics from predictions.

    Parameters :
    model_name : str
    y_true : pd.Series
    y_pred : np.ndarray   Hard predictions (threshold 0.5 by default)
    y_prob : np.ndarray   Probability scores for the positive class

    Returns :
    ModelScores
    """
    scores = ModelScores(
        model_name=model_name,
        recall=recall_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred),
        f1=f1_score(y_true, y_pred),
        roc_auc=roc_auc_score(y_true, y_prob),
        pr_auc=average_precision_score(y_true, y_prob),
    )
    logger.info(
        f"{model_name} -> "
        f"Recall={scores.recall:.3f} | Precision={scores.precision:.3f} | "
        f"F1={scores.f1:.3f} | ROC-AUC={scores.roc_auc:.4f} | PR-AUC={scores.pr_auc:.4f}"
    )
    return scores


def business_impact(y_true, y_pred):
    """
    Extract TP / FP / FN / TN from the confusion matrix.

    Parameters :
    y_true : pd.Series
    y_pred : np.ndarray

    Returns :
    BusinessImpact
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    impact = BusinessImpact(
        true_positives=int(tp),
        false_positives=int(fp),
        false_negatives=int(fn),
        true_negatives=int(tn),
    )
    logger.info(f"Business impact:{impact.report()}")
    return impact