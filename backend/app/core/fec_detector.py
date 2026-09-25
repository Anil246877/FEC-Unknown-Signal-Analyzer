
from pathlib import Path
import joblib
import numpy as np
from app.core.features import FEATURE_NAMES

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "fec_model.pkl"


def detect_fec(features):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Run training/train_model.py first."
        )

    model = joblib.load(MODEL_PATH)
    X = np.array([[features[name] for name in FEATURE_NAMES]], dtype=float)

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]

    candidates = [
        {"scheme": cls, "confidence": round(float(prob) * 100, 2)}
        for cls, prob in zip(model.classes_, probabilities)
    ]
    candidates.sort(key=lambda x: x["confidence"], reverse=True)

    return {
        "detected_scheme": str(prediction),
        "confidence": candidates[0]["confidence"],
        "candidates": candidates,
    }
