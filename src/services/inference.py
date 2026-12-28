"""Inference for the frozen FinGraph AI Random Forest research model.

The API accepts the same 168-dimensional, already-preprocessed graph feature
vector used by the evaluation pipeline. The persisted model consumes the
90 columns listed in artifacts/final_model_config.json. Inputs must not be
scaled again because they are already in the saved-split representation.
"""
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np


class ModelInferenceService:
    def __init__(self) -> None:
        self.artifact_dir = Path(__file__).resolve().parents[2] / "artifacts"
        self.model: Any | None = None
        self.scaler_artifact_present = False
        self.feature_indices: np.ndarray | None = None
        self.threshold = 0.5
        self.config: dict[str, Any] = {}
        self.load_error: str | None = None

    def load_artifacts(self) -> bool:
        self.model = None
        self.feature_indices = None
        self.load_error = None
        try:
            model_path = self.artifact_dir / "fingraph_rf_90_features.joblib"
            config_path = self.artifact_dir / "final_model_config.json"
            scaler_path = self.artifact_dir / "feature_scaler.joblib"
            missing = [p.name for p in (model_path, config_path) if not p.is_file()]
            if missing:
                raise FileNotFoundError("Required model artifact(s) missing: " + ", ".join(missing))

            with config_path.open("r", encoding="utf-8") as handle:
                config = json.load(handle)
            indices = np.asarray(config.get("feature_indices", []), dtype=np.int64)
            expected_count = int(config.get("feature_count", 90))
            threshold = float(config.get("threshold", 0.5))
            if indices.ndim != 1 or len(indices) != expected_count:
                raise ValueError(f"Config expects {expected_count} feature indices; found {len(indices)}.")
            if len(indices) == 0 or np.any(indices < 0) or len(np.unique(indices)) != len(indices):
                raise ValueError("Feature indices must be unique, non-negative values.")
            if not 0.0 <= threshold <= 1.0:
                raise ValueError("Configured threshold must be between 0 and 1.")

            model = joblib.load(model_path)
            model_features = int(getattr(model, "n_features_in_", expected_count))
            if model_features != expected_count:
                raise ValueError(f"Model expects {model_features} columns but config selects {expected_count}.")
            if not hasattr(model, "predict_proba"):
                raise TypeError("Final Random Forest artifact does not expose predict_proba().")

            self.config = config
            self.feature_indices = indices
            self.threshold = threshold
            self.model = model
            # Kept as a reproducibility artifact; inputs are already preprocessed.
            self.scaler_artifact_present = scaler_path.is_file()
            return True
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
            self.model = None
            return False

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.feature_indices is not None

    def predict_transaction(self, raw_features, model_name="Random Forest"):
        if model_name != "Random Forest":
            raise ValueError("Only the final Random Forest model is deployed.")
        if not self.is_ready:
            self.load_artifacts()
        if not self.is_ready or self.feature_indices is None or self.model is None:
            raise RuntimeError(self.load_error or "Final Random Forest model is unavailable.")

        features = np.asarray(raw_features, dtype=np.float64)
        if features.ndim != 1 or features.size != 168:
            raise ValueError(f"Expected exactly 168 preprocessed features; received {features.size}.")
        if not np.isfinite(features).all():
            raise ValueError("Feature vector contains NaN or infinite values.")

        selected = features[self.feature_indices].reshape(1, -1)
        probabilities = self.model.predict_proba(selected)[0]
        classes = list(getattr(self.model, "classes_", [0, 1]))
        try:
            positive_index = classes.index(1)
        except ValueError as exc:
            raise RuntimeError("The trained model has no positive class labelled 1.") from exc

        score = float(probabilities[positive_index])
        return {
            "risk_score": score,
            "predicted_class": int(score >= self.threshold),
            "threshold": self.threshold,
            "model_version": "FinGraph-RF-90-v1",
            "feature_count": int(len(self.feature_indices)),
        }
