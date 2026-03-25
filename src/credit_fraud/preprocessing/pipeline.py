"""
Preprocessing: robust scaling + stratified train/test split.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from credit_fraud.config.settings import preprocessing_cfg, SEED
from credit_fraud.logger import get_logger
logger = get_logger(__name__)


class SplitData:
    """
    Container for the four arrays produced by a train/test split.
    Plain class so anyone can read and understand it easily.
    """
    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train
        self.X_test  = X_test
        self.y_train = y_train
        self.y_test  = y_test


def scale_features(df, cfg=None):
    """
    Apply RobustScaler to the columns listed in cfg.columns_to_scale.

    The original columns are dropped and replaced by scaled_<column>
    columns inserted at position 0.

    Parameters :
    df : pd.DataFrame
    cfg : PreprocessingConfig, optional

    Returns :
    pd.DataFrame
    """
    if cfg is None:
        cfg = preprocessing_cfg

    scaler = RobustScaler()
    df = df.copy()

    scaled_cols = {}
    for col in cfg.columns_to_scale:
        scaled_cols[f"scaled_{col.lower()}"] = scaler.fit_transform(
            df[[col]]
        ).ravel()

    df.drop(list(cfg.columns_to_scale), axis=1, inplace=True)

    for scaled_col, values in reversed(list(scaled_cols.items())):
        df.insert(0, scaled_col, values)

    logger.info(f"Scaled columns: {list(scaled_cols.keys())}")
    return df


def split_data(df, cfg=None, seed=SEED):
    """
    Separate features from target, then do a stratified train/test split.

    Stratification keeps the fraud ratio (~0.17%) identical in both sets.

    Parameters :
    df : pd.DataFrame
    cfg : PreprocessingConfig, optional
    seed : int

    Returns :
    SplitData
    """
    if cfg is None:
        cfg = preprocessing_cfg

    X = df.drop(cfg.target_column, axis=1)
    y = df[cfg.target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg.test_size,
        random_state=seed,
        stratify=y,
    )

    logger.info(
        f"Split -> train: {X_train.shape}, test: {X_test.shape} "
        f"| fraud rate train: {y_train.mean()*100:.3f}% "
        f"| fraud rate test: {y_test.mean()*100:.3f}%"
    )
    return SplitData(X_train, X_test, y_train, y_test)


def preprocess(df, cfg=None, seed=SEED):
    if cfg is None:
        cfg = preprocessing_cfg

    # 1. split first
    split = split_data(df, cfg, seed)

    # 2. fit scaler on train only
    scaler = RobustScaler()
    
    X_train = split.X_train.copy()
    X_test  = split.X_test.copy()

    for col in cfg.columns_to_scale:
        scaler.fit(X_train[[col]])
        X_train[f"scaled_{col.lower()}"] = scaler.transform(X_train[[col]])
        X_test[f"scaled_{col.lower()}"]  = scaler.transform(X_test[[col]])
    
    X_train.drop(list(cfg.columns_to_scale), axis=1, inplace=True)
    X_test.drop(list(cfg.columns_to_scale), axis=1, inplace=True)

    split.X_train = X_train
    split.X_test  = X_test

    return split