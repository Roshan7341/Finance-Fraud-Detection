from __future__ import annotations
import os, json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from joblib import load

app = FastAPI(title="Fraud Detection API", version="0.1.0")

ART_DIR = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
MODEL_PATH = ART_DIR / "model.joblib"
META_PATH = ART_DIR / "metadata.json"

pipe = None
threshold = 0.7

class TxnPayload(BaseModel):
    transaction_amount: float = Field(..., ge=0)
    merchant_category: str
    device_trust_score: float = Field(..., ge=0.0, le=1.0)
    num_recent_transactions: int = Field(..., ge=0)
    account_age_days: int = Field(..., ge=1)
    transaction_hour: int = Field(..., ge=0, le=23)
    is_international: int = Field(..., ge=0, le=1)
    card_present: int = Field(..., ge=0, le=1)
    failed_logins_24h: int = Field(..., ge=0)

@app.on_event("startup")
def _load_model() -> None:
    global pipe, threshold
    if not MODEL_PATH.exists():
        raise RuntimeError("Model not found. Run `make train` first.")
    pipe = load(MODEL_PATH)
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text())
        threshold = float(meta.get("threshold", threshold))

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": pipe is not None, "threshold": threshold}

@app.post("/predict")
def predict(payload: TxnPayload) -> dict:
    if pipe is None:
        raise HTTPException(500, "Model not loaded.")
    try:
        X = [payload.model_dump()]
        proba = float(pipe.predict_proba(X)[0][1])
        return {"fraud_probability": round(proba, 4), "fraudulent": proba >= threshold, "threshold": threshold}
    except Exception as e:
        raise HTTPException(400, f"Prediction failed: {e}")
