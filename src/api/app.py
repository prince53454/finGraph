from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import os
import sqlite3

from src.services.inference import ModelInferenceService

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_FILE = os.path.join(BASE_DIR, "database", "fingraph.db")

inference_service = ModelInferenceService()
inference_service.load_artifacts()

app = FastAPI(
    title="FinGraph AI REST API",
    description="Research API for graph-based financial transaction risk scoring.",
    version="1.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    txId: str = Field(..., min_length=1, max_length=256)
    # Same already-preprocessed 168-column graph vector used in evaluation.
    raw_features: List[float] = Field(..., min_length=168, max_length=168)
    model_name: Optional[str] = "Random Forest"


def get_db():
    os.makedirs(os.path.dirname(DB_FILE), exist_ok=True)
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


@app.get("/")
def root():
    return {"service": "FinGraph AI", "docs": "/docs", "health": "/api/health"}


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "model_ready": inference_service.is_ready,
        "model_name": "FinGraph AI Random Forest",
        "models_loaded": {
            "logistic_regression": False,
            "random_forest": inference_service.is_ready,
            "xgboost": False,
        },
        "artifacts_present": {
            "feature_scaler": inference_service.scaler_artifact_present,
        },
        "feature_count": len(inference_service.feature_indices) if inference_service.feature_indices is not None else 0,
        "input_feature_count": 168,
        "threshold": inference_service.threshold,
        "artifact_error": inference_service.load_error,
    }


@app.post("/api/predict")
def predict(req: PredictRequest, db=Depends(get_db)):
    if req.model_name != "Random Forest":
        raise HTTPException(status_code=400, detail="Only the final Random Forest model is currently deployed.")
    try:
        result = inference_service.predict_transaction(req.raw_features, req.model_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        cursor = db.cursor()
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS prediction_records (
                txId TEXT PRIMARY KEY,
                predicted_risk_score REAL NOT NULL,
                predicted_class INTEGER NOT NULL,
                model_version TEXT NOT NULL
            )"""
        )
        cursor.execute(
            """INSERT OR REPLACE INTO prediction_records
               (txId, predicted_risk_score, predicted_class, model_version)
               VALUES (?, ?, ?, ?)""",
            (req.txId, result["risk_score"], result["predicted_class"], result["model_version"]),
        )
        db.commit()
    except sqlite3.Error:
        db.rollback()
        # Prediction remains valid if optional history persistence is unavailable.
    return result
