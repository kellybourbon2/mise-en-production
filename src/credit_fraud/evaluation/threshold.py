"""
Decision-threshold optimisation on the Precision-Recall curve.
"""

import numpy as np
from sklearn.metrics import precision_recall_curve
from credit_fraud.logger import get_logger
logger = get_logger(__name__)


class ThresholdResult:
    """Output of the threshold search."""

    def __init__(self, threshold, best_f1, precisions, recalls, thresholds, best_idx):
        self.threshold  = threshold
        self.best_f1    = best_f1
        self.precisions = precisions
        self.recalls    = recalls
        self.thresholds = thresholds
        self.best_idx   = best_idx

    def apply(self, y_scores):
        """Convert probability scores to hard labels using the optimal threshold."""
        return (y_scores >= self.threshold).astype(int)


def find_best_threshold(y_true, y_scores):
    """
    Find the probability threshold that maximises the F1 score.

    The default 0.5 threshold is rarely optimal for imbalanced datasets.
    By sweeping the Precision-Recall curve we find the point that best
    balances fraud detection (recall) against false alarms (precision).

    Parameters :
    y_true : pd.Series
    y_scores : np.ndarray   Predicted probabilities for the positive class

    Returns :
    ThresholdResult
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)

    # precision_recall_curve returns len(thresholds) == len(precisions) - 1
    # so we slice to keep arrays aligned
    denom    = precisions[:-1] + recalls[:-1]
    f1_scores = np.where(
        denom > 0,
        2 * (precisions[:-1] * recalls[:-1]) / denom,
        0.0,
    )

    best_idx      = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])
    best_f1        = float(f1_scores[best_idx])

    logger.info(f"Optimal threshold: {best_threshold:.4f} -> F1={best_f1:.4f}")

    return ThresholdResult(
        threshold=best_threshold,
        best_f1=best_f1,
        precisions=precisions,
        recalls=recalls,
        thresholds=thresholds,
        best_idx=best_idx,
    )