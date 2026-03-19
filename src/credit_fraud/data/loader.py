"""
Data loading from S3.
"""

import pandas as pd
import s3fs

from credit_fraud.config.settings import s3_config


def load_csv_from_s3(cfg=None):
    """
    Load a CSV file from an S3-compatible object store.

    Parameters :
    cfg : S3Config, optional
        Storage configuration. Defaults to the singleton from settings.

    Returns :
    pd.DataFrame
        Raw dataframe as-loaded from the CSV.
    """
    if cfg is None:
        cfg = s3_config

    fs = s3fs.S3FileSystem(
        client_kwargs={"endpoint_url": cfg.endpoint_url}
    )

    full_path = f"s3://{cfg.bucket}/{cfg.file_path}"

    try:
        with fs.open(full_path) as f:
            df = pd.read_csv(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"File not found on S3: {full_path}. "
            "Check bucket name and file path in config/settings.py."
        ) from exc

    print(f"[loader] Loaded {df.shape[0]:,} rows x {df.shape[1]} columns from {full_path}")
    return df