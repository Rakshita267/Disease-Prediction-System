from pathlib import Path
import json
import pandas as pd
from flask import Flask, render_template, request
from predict import load_model, predict_one

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)

def read_metrics():
    path = BASE_DIR / "models" / "metrics.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/analytics")
def analytics():
    data_path = BASE_DIR / "dataset" / "disease_dataset.csv"
    df = pd.read_csv(data_path)
    counts = df["Disease"].value_counts().to_dict()
    metrics = read_metrics()
    return render_template("analytics.html", counts=counts, metrics=metrics, total=len(df))

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = {
            "Age": int(request.form["Age"]),
            "Gender": request.form["Gender"],
            "Fever": int(request.form.get("Fever", 0)),
            "Cough": int(request.form.get("Cough", 0)),
            "Headache": int(request.form.get("Headache", 0)),
            "Fatigue": int(request.form.get("Fatigue", 0)),
            "Sore_Throat": int(request.form.get("Sore_Throat", 0)),
            "Sneezing": int(request.form.get("Sneezing", 0)),
            "Nausea": int(request.form.get("Nausea", 0)),
            "Body_Pain": int(request.form.get("Body_Pain", 0)),
            "Blood_Pressure": float(request.form["Blood_Pressure"]),
            "Sugar_Level": float(request.form["Sugar_Level"]),
            "Cholesterol": float(request.form["Cholesterol"]),
        }
        result, confidence = predict_one(data)
        return render_template("result.html", result=result, confidence=confidence)
    except (ValueError, KeyError, RuntimeError) as exc:
        return render_template("result.html", error=str(exc)), 400

if __name__ == "__main__":
    # Local development only. Do not expose the Flask development server publicly.
    app.run(debug=True)
