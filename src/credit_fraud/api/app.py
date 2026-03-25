from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("models/model.joblib")

@app.get("/")
def root():
    return {"message": "Fraud detection API is running"}

@app.post("/predict")
def predict(data: dict):
    # VERY SIMPLE version for now
    values = list(data.values())
    X = np.array(values).reshape(1, -1)

    proba = model.predict_proba(X)[0, 1]

    return {
        "fraud_probability": float(proba),
        "is_fraud": bool(proba > 0.5)
    }