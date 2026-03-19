"""
Centralized configuration for the credit fraud detection pipeline.
"""

# Reproducibility
SEED = 42

# Storage
class S3Config:
    def __init__(self):
        self.bucket       = "remiguy"
        self.file_path    = "diffusion/mep/data/raw/creditcard.parquet"
        self.endpoint_url = "https://minio.lab.sspcloud.fr"

# Preprocessing
class PreprocessingConfig:
    def __init__(self):
        self.test_size        = 0.2
        self.columns_to_scale = ("Amount", "Time")
        self.target_column    = "Class"

# Model
class ModelConfig:
    def __init__(self):
        self.eval_metric = "logloss"

# Hyperparameter search space
class TuningConfig:
    def __init__(self):
        self.n_iter  = 20
        self.cv      = 3
        self.scoring = "average_precision"  # PR-AUC
        self.n_jobs  = -1
        self.param_grid = {
            "n_estimators":     [100, 200, 300],
            "learning_rate":    [0.01, 0.05, 0.1, 0.2],
            "max_depth":        [3, 5, 7, 10],
            "subsample":        [0.6, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "gamma":            [0, 0.1, 0.2, 0.5],
        }

# Singletons
s3_config         = S3Config()
preprocessing_cfg = PreprocessingConfig()
model_cfg         = ModelConfig()
tuning_cfg        = TuningConfig()