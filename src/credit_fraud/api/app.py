"""
FastAPI application exposing the fraud detection model.
"""

import joblib
import pandas as pd

from fastapi.responses import HTMLResponse
from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path

THRESHOLD = 0.9084

app = FastAPI(
    title="Credit Fraud Detection API",
    root_path="/proxy/8000",
)


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "model.joblib"

print("Loading model from:", MODEL_PATH)  # debug

model = joblib.load(MODEL_PATH)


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
    data = pd.DataFrame([transaction.model_dump()])

    
    data = data[FEATURES]

    fraud_probability = model.predict_proba(data)[0, 1]
    prediction = int(fraud_probability >= THRESHOLD)

    return {
    "fraud_probability": float(fraud_probability),
    "threshold": THRESHOLD,
    "prediction": prediction,
    "decision": "BLOCK" if prediction == 1 else "ALLOW"
}