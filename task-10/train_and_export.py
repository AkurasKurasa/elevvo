"""Retrains the Task 9 predictive-maintenance model and exports serving artifacts.

Run once (or whenever ai4i2020.csv changes) to populate model_artifacts/.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_PATH = "../task-9/ai4i2020.csv"
ARTIFACT_DIR = "model_artifacts"

FAILURE_FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
FAILURE_NAMES = {
    "TWF": "Tool Wear Failure",
    "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure",
    "OSF": "Overstrain Failure",
    "RNF": "Random Failure",
}

RAW_FEATURE_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
ENGINEERED_FEATURE_ORDER = [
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


def get_failure_type(row):
    for flag in FAILURE_FLAGS:
        if row[flag] == 1:
            return FAILURE_NAMES[flag]
    return "No Failure"


def engineer_features(df: pd.DataFrame, type_encoder: LabelEncoder) -> pd.DataFrame:
    out = df.copy()
    out["temp_diff"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["power"] = out["Torque [Nm]"] * out["Rotational speed [rpm]"] * (2 * np.pi / 60)
    out["torque_wear"] = out["Torque [Nm]"] * out["Tool wear [min]"]
    out["type_encoded"] = type_encoder.transform(out["Type"])
    return out[ENGINEERED_FEATURE_ORDER]


def main():
    df = pd.read_csv(DATA_PATH)
    df["failure_type"] = df.apply(get_failure_type, axis=1)

    type_encoder = LabelEncoder()
    type_encoder.fit(df["Type"])

    X = engineer_features(df, type_encoder)
    y = df["failure_type"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)
    model.fit(X_train_scaled, y_train)

    test_acc = model.score(X_test_scaled, y_test)
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Classes: {list(model.classes_)}")

    joblib.dump(model, f"{ARTIFACT_DIR}/model.pkl")
    joblib.dump(scaler, f"{ARTIFACT_DIR}/scaler.pkl")
    joblib.dump(type_encoder, f"{ARTIFACT_DIR}/type_encoder.pkl")
    print(f"Artifacts saved to {ARTIFACT_DIR}/")


if __name__ == "__main__":
    main()
