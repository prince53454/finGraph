from fastapi import FastAPI, Depends, HTTPException, status, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import os
import sys
import sqlite3
import datetime

sys.path.insert(0, os.path.abspath('FinGraph_AI/src'))
from services.inference import ModelInferenceService
	ype_db = "FinGraph_AI/src/database/fingraph.db"
inference_service = ModelInferenceService()
inference_service.load_artifacts()

app = FastAPI(title="FinGraph AI Production REST API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    txId: str
    raw_features: List[float] = Field(..., min_items=168, max_items=168)
    model_name: Optional[str] = "Random Forest"

def get_db():
    conn = sqlite3.connect(type_db)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "models_loaded": {
            "scaler": inference_service.scaler is not None,
            "logistic_regression": "Logistic Regression" in inference_service.models,
            "random_forest": "Random Forest" in inference_service.models,
            "xgboost": "XGBoost" in inference_service.models,
            "pyg_graph": False
        }
    }

@app.post("/api/predict")
def predict(req: PredictRequest, db=Depends(get_db)):
    res = inference_service.predict_transaction(req.raw_features, req.model_name)
    cursor = db.cursor()
    cursor.execute(
        "INSERT OR REPLACE INTO prediction_records (txId, predicted_risk_score, predicted_class, model_version) VALUES (?, ?, ?, ?)",
        (req.txId, res['risk_score'], res['predicted_class'], res['model_version'])
    )
    db.commit()
    return res
