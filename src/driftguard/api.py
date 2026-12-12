from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import hashlib
import json

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]


class DeliveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    distance_km: float = Field(ge=0, le=5000)
    package_weight_kg: float = Field(ge=0.01, le=100)
    warehouse_load: float = Field(ge=0, le=1)
    promised_delivery_days: Literal[2, 3, 5, 7]
    carrier: Literal["alpha", "beta", "gamma"]
    shipping_mode: Literal["standard", "express"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    pointer = ROOT / "models/champion.json"
    if not pointer.exists():
        raise RuntimeError("No champion found. Run the training pipeline.")

    metadata = json.loads(pointer.read_text(encoding="utf-8"))
    artifact = ROOT / "models" / metadata["artifact"]

    app.state.model = joblib.load(artifact)
    app.state.metadata = metadata
    app.state.model_sha256 = hashlib.sha256(
        artifact.read_bytes()
    ).hexdigest()

    yield


app = FastAPI(title="DriftGuard API", version="0.1.0", lifespan=lifespan)


@app.get("/")
def home():
    return {"service": "DriftGuard", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_type": app.state.metadata["model_type"],
        "model_sha256": app.state.model_sha256,
    }


@app.get("/model")
def model_info():
    return {
        **app.state.metadata,
        "model_sha256": app.state.model_sha256,
        "decision_threshold": 0.5,
    }


@app.post("/predict")
def predict(delivery: DeliveryRequest):
    frame = pd.DataFrame([delivery.model_dump()])
    probability = float(app.state.model.predict_proba(frame)[0, 1])

    return {
        "late_probability": probability,
        "predicted_late": probability >= 0.5,
        "decision_threshold": 0.5,
        "model_sha256": app.state.model_sha256,
    }
