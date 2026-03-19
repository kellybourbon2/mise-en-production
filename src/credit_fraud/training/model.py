"""
XGBoost model factory with cost-sensitive (class-weighted) training.
"""

from xgboost import XGBClassifier

from credit_fraud.config.settings import model_cfg, SEED
from credit_fraud.logger import get_logger
logger = get_logger(__name__)


def compute_scale_pos_weight(y_train):
    """
    Compute the imbalance ratio used as scale_pos_weight in XGBoost.

    ratio = count(negatives) / count(positives)

    A higher ratio tells the model to penalise missed frauds more heavily,
    which is the right behaviour for fraud detection.

    Parameters :
    y_train : pd.Series
        Binary target column from the training set.

    Returns :
    float
    """
    counts = y_train.value_counts()
    ratio  = counts[0] / counts[1]
    logger.info(f"scale_pos_weight = {ratio:.2f} "
          f"(neg: {counts[0]:,}, pos: {counts[1]:,})")
    return ratio


def build_weighted_xgb(scale_pos_weight, cfg=None, seed=SEED):
    """
    Instantiate an XGBClassifier with class-weighting applied.

    Parameters :
    scale_pos_weight : float
        Output of compute_scale_pos_weight().
    cfg : ModelConfig, optional
    seed : int

    Returns :
    XGBClassifier
        Untrained model ready for .fit().
    """
    if cfg is None:
        cfg = model_cfg

    return XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric=cfg.eval_metric,
        random_state=seed,
    )