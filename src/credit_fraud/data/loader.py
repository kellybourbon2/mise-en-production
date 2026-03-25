# src/credit_fraud/data/loader.py

import duckdb
import pandas as pd

from credit_fraud.config.settings import s3_config
from credit_fraud.logger import get_logger
logger = get_logger(__name__)


def load_parquet_from_s3(cfg=None):
    """
    Load a Parquet file from S3 using DuckDB (faster than pandas for large files).

    Parameters
    cfg : S3Config, optional

    Returns
    pd.DataFrame
    """
    if cfg is None:
        cfg = s3_config

    full_path = f"s3://{cfg.bucket}/{cfg.file_path}"

    try:
        
        con = duckdb.connect(database=":memory:")
        query = f"SELECT * FROM read_parquet('{full_path}')"
        df = con.sql(query).to_df()
    except Exception as exc:
        raise FileNotFoundError(
            f"File not found on S3: {full_path}. "
            "Check bucket name and file path in config/settings.py."
        ) from exc

    logger.info(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns from {full_path}")
    return df