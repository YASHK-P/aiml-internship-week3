"""Serving the churn model.

    uvicorn app.main:app --reload --port 8000
    then open http://localhost:8000/docs

The model is loaded once when the server starts, not on every request.
Loading it per request would work and would be about a hundred times
slower, which is the sort of thing nobody notices until there is traffic.
"""
import os
import sys
import json
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .schemas import Customer, Prediction

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL_PATH = ROOT / "ml" / "model.joblib"
PREDICTION_LOG = ROOT / "backend" / "prediction_log.jsonl"

# Where to draw the line between "leave them alone" and "call them".
# 0.5 is a default, not a decision. See docs/choosing-a-threshold.md.
THRESHOLD = float(os.environ.get("CHURN_THRESHOLD", "0.5"))

state: dict = {"model": None}

def log_prediction(customer: Customer, probability: float):
    """Save each prediction so it can be monitored later."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "inputs": customer.model_dump(),
        "probability": probability,
        "threshold": THRESHOLD,
        "predicted_churn": probability >= THRESHOLD,
    }

    PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)

    with PREDICTION_LOG.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        state["model"] = joblib.load(MODEL_PATH)
        print(f"Loaded model from {MODEL_PATH.name}. Threshold {THRESHOLD}.")
    else:
        print(f"No model at {MODEL_PATH}. Run python ml/train.py first.")
    yield


app = FastAPI(title="Churn Prediction API", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled(request, exc):
    return JSONResponse(status_code=500,
                        content={"detail": f"{type(exc).__name__}: {exc}"})


def band(p: float) -> str:
    """Words a human can act on, instead of a number they have to interpret."""
    if p >= 0.70:
        return "high"
    if p >= 0.40:
        return "medium"
    return "low"


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": state["model"] is not None,
        "threshold": THRESHOLD,
    }


@app.post("/api/predict", response_model=Prediction)
def predict(customer: Customer):
    """Predict whether one customer will churn.

    Takes the raw customer fields, exactly as they appear in the csv. The
    saved pipeline does its own encoding, so nothing has to be prepared
    here. That is the whole reason the encoder was saved with the model.

    Anything that is not a real value for a field is rejected with a 422
    before the model ever sees it.
    """
    if state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="No model is loaded. Run python ml/train.py, then restart.")

    row = pd.DataFrame([customer.model_dump()])
    probability = float(state["model"].predict_proba(row)[0][1])
    
    log_prediction(customer, probability)

    return {
        "churn": probability >= THRESHOLD,
        "probability": round(probability, 4),
        "threshold": THRESHOLD,
        "band": band(probability),
    }
