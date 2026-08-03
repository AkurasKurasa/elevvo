from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.schema import SensorReading

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "model_artifacts"

_model = joblib.load(ARTIFACT_DIR / "model.pkl")
_scaler = joblib.load(ARTIFACT_DIR / "scaler.pkl")
_type_encoder = joblib.load(ARTIFACT_DIR / "type_encoder.pkl")

FEATURE_ORDER = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "temp_diff",
    "power",
    "torque_wear",
    "type_encoded",
]


def _engineer_features(reading: SensorReading) -> pd.DataFrame:
    temp_diff = reading.process_temperature_k - reading.air_temperature_k
    power = reading.torque_nm * reading.rotational_speed_rpm * (2 * np.pi / 60)
    torque_wear = reading.torque_nm * reading.tool_wear_min
    type_encoded = _type_encoder.transform([reading.product_type])[0]

    row = {
        "Air temperature [K]": reading.air_temperature_k,
        "Process temperature [K]": reading.process_temperature_k,
        "Rotational speed [rpm]": reading.rotational_speed_rpm,
        "Torque [Nm]": reading.torque_nm,
        "Tool wear [min]": reading.tool_wear_min,
        "temp_diff": temp_diff,
        "power": power,
        "torque_wear": torque_wear,
        "type_encoded": type_encoded,
    }
    return pd.DataFrame([row])[FEATURE_ORDER]


def predict(reading: SensorReading) -> dict:
    X = _engineer_features(reading)
    X_scaled = _scaler.transform(X)

    proba = _model.predict_proba(X_scaled)[0]
    classes = _model.classes_

    probabilities = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}
    best_idx = int(np.argmax(proba))

    return {
        "failure_type": classes[best_idx],
        "confidence": round(float(proba[best_idx]), 4),
        "probabilities": probabilities,
    }
