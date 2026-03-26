"""
FastAPI application exposing the fraud detection model.
"""

import os
import joblib
import pandas as pd
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from credit_fraud.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "model.joblib"
MODEL_PATH = os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)

app = FastAPI(
    title="Credit Fraud Detection API",
    root_path="/proxy/8000",
)

try:
    print(f"Loading artifact from: {MODEL_PATH}")
    artifact = joblib.load(MODEL_PATH)
    
    model = artifact["model"]
    THRESHOLD = artifact["threshold"]
    
    logger.info(f"Model successfully loaded. Active threshold is: {THRESHOLD:.4f}")
    
except Exception as e:
    logger.error(f"CRITICAL ERROR loading model from {MODEL_PATH}: {e}")
    model = None
    THRESHOLD = 0.5  


class TransactionInput(BaseModel):
    scaled_time: float
    scaled_amount: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

@app.get("/", response_class=HTMLResponse)
def root():
    return """
    <html>
        <body>
            <h1>Credit fraud detection API is running</h1>
            <h2>API running...</h2>
        </body>
    </html>
    """


FEATURES = [
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28",
    "scaled_amount", "scaled_time"
]


@app.post("/predict")
def predict(transaction: TransactionInput):

    if model is None:
        logger.error("Prediction requested but model is unavailable.")
        raise HTTPException(status_code=503, detail="Model is currently unavailable.")

    data = pd.DataFrame([transaction.model_dump()])
    data = data[FEATURES]

    fraud_probability = float(model.predict_proba(data)[0, 1])
    prediction = int(fraud_probability >= THRESHOLD)

    decision = "BLOCK" if prediction == 1 else "ALLOW"
    logger.info(f"Prediction made: proba={fraud_probability:.4f} | decision={decision}")    

    return {
        "fraud_probability": fraud_probability,
        "threshold": THRESHOLD,
        "prediction": prediction,
        "decision": decision
    }