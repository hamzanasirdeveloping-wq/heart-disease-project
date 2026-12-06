"""Simple Flask API for the educational heart-disease classification pipeline."""
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, request, jsonify

MODEL_PATH = Path("models/heart_disease_pipeline.pkl")
FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

app = Flask(__name__)
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

@app.get("/")
def home():
    return jsonify({
        "message": "Heart Disease Classification API",
        "status": "model loaded" if model is not None else "model not found; train first",
        "notice": "Educational output only. Not a diagnosis."
    })

@app.post("/predict")
def predict():
    if model is None:
        return jsonify({"error": "Model not found. Run python train_and_save.py first."}), 503
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send one JSON object."}), 400
    missing = [feature for feature in FEATURES if feature not in data]
    if missing:
        return jsonify({"error": "Missing fields", "fields": missing}), 400
    try:
        patient = pd.DataFrame([[data[f] for f in FEATURES]], columns=FEATURES)
        prediction = int(model.predict(patient)[0])
        response = {
            "predicted_class": prediction,
            "meaning": (
                "Positive class according to the selected dataset label"
                if prediction == 1 else
                "Negative class according to the selected dataset label"
            ),
            "notice": "Educational output only. Not a diagnosis or a real medical risk estimate."
        }
        if hasattr(model, "predict_proba"):
            response["model_probability"] = [
                round(float(value), 4) for value in model.predict_proba(patient)[0]
            ]
        return jsonify(response)
    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
