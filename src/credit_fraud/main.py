"""
Main pipeline orchestrator for the credit-card fraud detection project.

Run:
    python -m credit_fraud.main
"""

import joblib
import pandas as pd

from credit_fraud.data.loader import load_parquet_from_s3
from credit_fraud.evaluation.cross_validation import cross_validate_model
from credit_fraud.evaluation.metrics import business_impact, evaluate
from credit_fraud.evaluation.threshold import find_best_threshold
from credit_fraud.logger import get_logger, setup_logging
from credit_fraud.preprocessing.pipeline import preprocess
from credit_fraud.training.model import build_weighted_xgb, compute_scale_pos_weight
from credit_fraud.training.tuning import tune_xgb

setup_logging()
logger = get_logger("credit_fraud.main")


def run_pipeline():
    # 1. Load raw data
    df = load_parquet_from_s3()

    # 2. Preprocess: scale then stratified split
    split = preprocess(df)

    # 3. Baseline model (cost-sensitive, default hyperparameters)
    scale_weight = compute_scale_pos_weight(split.y_train)
    base_model = build_weighted_xgb(scale_weight)

    logger.info("Training baseline XGBoost ...")
    base_model.fit(split.X_train, split.y_train)

    cv_summary = cross_validate_model(base_model, split.X_train, split.y_train)
    logger.info("Cross-validation summary:\n%s", cv_summary)

    y_pred_base = base_model.predict(split.X_test)
    y_prob_base = base_model.predict_proba(split.X_test)[:, 1]

    baseline_scores = evaluate("XGBoost (Weighted)", split.y_test, y_pred_base, y_prob_base)

    # 4. Hyperparameter optimisation
    best_model, best_params = tune_xgb(
        build_weighted_xgb(scale_weight),  # fresh instance to tune
        split.X_train,
        split.y_train,
    )

    y_pred_opt = best_model.predict(split.X_test)
    y_prob_opt = best_model.predict_proba(split.X_test)[:, 1]

    optimised_scores = evaluate("XGBoost (Optimised)", split.y_test, y_pred_opt, y_prob_opt)

    # 5. Threshold optimisation
    threshold_result = find_best_threshold(split.y_test, y_prob_opt)

    y_pred_thresh = threshold_result.apply(y_prob_opt)
    threshold_scores = evaluate(
        f"XGBoost (threshold={threshold_result.threshold:.2f})",
        split.y_test,
        y_pred_thresh,
        y_prob_opt,
    )

    impact = business_impact(split.y_test, y_pred_thresh)
    logger.info("Business impact:\n%s", impact)

    # 6. Summary table
    summary = pd.DataFrame([
        baseline_scores.to_series(),
        optimised_scores.to_series(),
        threshold_scores.to_series(),
    ])
    logger.info("=== Final Results ===")
    logger.info(summary.to_string(index=False))

    # 7. Save best model and threshold
    artifact = {
        "model": best_model,
        "threshold": threshold_result.threshold
    }
    joblib.dump(artifact, "src/models/model.joblib")
    logger.info(
        "Model and threshold (%.4f) saved to src/models/model.joblib",
        threshold_result.threshold,
    )


if __name__ == "__main__":
    run_pipeline()
