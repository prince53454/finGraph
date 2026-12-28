import os
import joblib
import numpy as np
from pathlib import Path

class ModelInferenceService:
    def __init__(self):
        self.scaler = None
        self.models = {}
        self.artifact_dir = Path("artifacts")

    def load_artifacts(self):
        paths = {
            "Logistic Regression": "logistic_regression_model.joblib",
            "Random Forest": "random_forest_model.joblib",
            "XGBoost": "xgboost_model.joblib"
        }
        scaler_path = self.artifact_dir / "model_scaler.joblib"
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
        for name, filename in paths.items():
            path = self.artifact_dir / filename
            if path.exists():
                self.models[name] = joblib.load(path)
        return self.models

    def predict_transaction(self, raw_features, model_name="Random Forest"):
        if not self.models:
            self.load_artifacts()
        if model_name not in self.models:
            raise ValueError(f"Model unavailable: {model_name}")
        if self.scaler is None:
            raise RuntimeError("Model scaler not loaded")
        features = np.asarray(raw_features, dtype=np.float64)
        if features.shape != (168,):
            raise ValueError("Expected exactly 168 features")
        X = self.scaler.transform(features.reshape(1, -1))
        probability = float(self.models[model_name].predict_proba(X)[0, 1])
        predicted_class = int(probability >= 0.5)
        return {
            "risk_score": probability,
            "predicted_class": predicted_class,
            "model_version": f"{model_name}_verified"
        }
