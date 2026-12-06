from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template

MODEL_PATH = Path("models/heart_disease_pipeline.pkl")
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

app = Flask(__name__)
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

@app.get("/")
def home():
    return render_template("index.html", model_ready=model is not None)

@app.get("/api/status")
def status():
    return jsonify({"status": "ready" if model is not None else "model_missing"})

@app.post("/predict")
def predict():
    if model is None:
        return jsonify({"error": "Model not found. Run python train_and_save.py first."}), 503
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send one JSON object."}), 400
    missing = [f for f in FEATURES if f not in data]
    if missing:
        return jsonify({"error": "Missing fields", "fields": missing}), 400
    try:
        patient = pd.DataFrame([[data[f] for f in FEATURES]], columns=FEATURES)
        prediction = int(model.predict(patient)[0])
        result = {
            "predicted_class": prediction,
            "meaning": "Positive class according to the dataset label" if prediction == 1
                       else "Negative class according to the dataset label",
            "notice": "Educational output only. Not a diagnosis or real medical risk estimate."
        }
        if hasattr(model, "predict_proba"):
            result["model_probability"] = [round(float(v), 4) for v in model.predict_proba(patient)[0]]
        return jsonify(result)
    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
