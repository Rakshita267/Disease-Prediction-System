from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "disease_model.pkl"

def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError("Model not found. Run: python train_model.py")
    return joblib.load(MODEL_PATH)

def predict_one(data):
    model = load_model()
    frame = pd.DataFrame([data])
    predicted = str(model.predict(frame)[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = round(float(max(model.predict_proba(frame)[0])) * 100, 1)
    return predicted, confidence
