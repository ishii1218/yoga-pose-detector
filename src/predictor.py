from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import joblib
import numpy as np


class YogaPosePredictor:
    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}. Train the model first using training/train_model.py"
            )
        self.model = joblib.load(self.model_path)
        self.classes_ = list(getattr(self.model, "classes_", []))
        self.expected_features = getattr(self.model, "n_features_in_", None)

    def predict(self, features: Sequence[float]) -> Tuple[str, float, Dict[str, float]]:
        x = np.asarray(features, dtype=np.float64).reshape(1, -1)
        if self.expected_features is not None and x.shape[1] != int(self.expected_features):
            raise ValueError(
                f"Model expects {self.expected_features} features, but the pipeline produced {x.shape[1]}. "
                "Retrain the model using the enhanced training script."
            )

        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(x)[0]
            best_index = int(np.argmax(probabilities))
            pose_name = str(self.model.classes_[best_index])
            confidence = float(probabilities[best_index] * 100.0)
            all_probabilities = {
                str(label): float(probability * 100.0)
                for label, probability in zip(self.model.classes_, probabilities)
            }
            return pose_name, confidence, all_probabilities

        pose_name = str(self.model.predict(x)[0])
        return pose_name, 100.0, {pose_name: 100.0}
