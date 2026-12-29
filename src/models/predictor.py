from pathlib import Path

import joblib
import pandas as pd
import numpy as np


class CTRPredictor:

    def __init__(self, model_path=None):

        project_root = Path(__file__).resolve().parents[2]

        if model_path is None:
            model_path = (
                project_root /
                "models" /
                "final_ctr_model.joblib"
            )

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        self.model = joblib.load(self.model_path)

        self.feature_names = [
            f"intCol_{i}" for i in range(13)
        ] + [
            f"catCol_{i}" for i in range(26)
        ]

    def prepare_input(self, data):

        if isinstance(data, dict):
            data = pd.DataFrame([data])

        elif not isinstance(data, pd.DataFrame):
            raise TypeError(
                "Input must be a dictionary or DataFrame"
            )

        missing_columns = [
            col for col in self.feature_names
            if col not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing features: {missing_columns}"
            )

        return data[self.feature_names].copy()

    def predict(self, data):

        prepared_data = self.prepare_input(data)

        probabilities = self.model.predict_proba(
            prepared_data
        )[:, 1]

        if not np.all(np.isfinite(probabilities)):
            raise ValueError("Invalid CTR predictions")

        return np.clip(probabilities, 0, 1)

    def predict_single(self, data):

        probabilities = self.predict(data)

        if len(probabilities) != 1:
            raise ValueError(
                "Expected exactly one impression"
            )

        return float(probabilities[0])