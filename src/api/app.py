from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import os
import sqlite3
import datetime

# The Dockerfile starts Uvicorn from the repository root (/app).
# Import the inference service through the src package so imports resolve
# consistently in Render and locally.
from src.services.inference import ModelInferenceService

db_file = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../database/fingraph.db")
)
inference_service = ModelInferenceService()
inference_service.load_artifacts()

app = FastAPI(title="FinGraph AI REST API", version="1.0.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    txId: str
    raw_features: List[float] = Field(..., min_items=168, max_items=168)
    model_name: Optional[str] = "Random Forest"

def get_db():
    os.makedirs(os.path.dirname(db_file), exist_ok=True)
    conn = sqlite3.connect(db_file)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "models_loaded": {
            "scaler": inference_service.scaler is not None,
            "logistic_regression": "Logistic Regression" in inference_service.models,
            "random_forest": "Random Forest" in inference_service.models,
            "xgboost": "XGBoost" in inference_service.models
        }
    }

@app.post("/api/predict")
def predict(req: PredictRequest, db=Depends(get_db)):
    res = inference_service.predict_transaction(req.raw_features, req.model_name)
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
        "INSERT OR REPLACE INTO prediction_records "
        "(txId, predicted_risk_score, predicted_class, model_version) "
        "VALUES (?, ?, ?, ?)",
        (req.txId, res["risk_score"], res["predicted_class"], res["model_version"])
    )
    db.commit()
    return res
