"""
Hyperparameter optimisation via RandomizedSearchCV.
"""

import warnings

from sklearn.model_selection import RandomizedSearchCV

from credit_fraud.config.settings import SEED, tuning_cfg
from credit_fraud.logger import get_logger

logger = get_logger(__name__)


def tune_xgb(base_model, X_train, y_train, cfg=None, seed=SEED):
    """
    Run a randomised hyperparameter search over XGBoost.

    Maximises PR-AUC (average_precision) by default, which is the right
    metric for highly imbalanced datasets.

    Parameters :
    base_model : XGBClassifier
        Model instance to optimise (already has scale_pos_weight set).
    X_train : pd.DataFrame
    y_train : pd.Series
    cfg : TuningConfig, optional
    seed : int

    Returns :
    best_model : XGBClassifier
        Refitted best estimator.
    best_params : dict
        Winning hyperparameter combination.
    """
    if cfg is None:
        cfg = tuning_cfg

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=cfg.param_grid,
            n_iter=cfg.n_iter,
            scoring=cfg.scoring,
            cv=cfg.cv,
            verbose=0,
            random_state=seed,
            n_jobs=cfg.n_jobs,
        )

        logger.info(
            "Starting RandomizedSearchCV (n_iter=%d, cv=%d, scoring=%s) ...",
            cfg.n_iter,
            cfg.cv,
            cfg.scoring,
        )
        search.fit(X_train, y_train)

    logger.info(f"Best params: {search.best_params_}")
    logger.info(f"Best CV score ({cfg.scoring}): {search.best_score_:.4f}")

    return search.best_estimator_, search.best_params_
