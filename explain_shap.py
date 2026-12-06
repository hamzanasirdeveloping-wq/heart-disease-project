"""Create SHAP summary and waterfall explanations for the selected pipeline."""
from pathlib import Path
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

DATA = Path("dataset/heart_disease.csv")
MODEL = Path("models/heart_disease_pipeline.pkl")
OUT = Path("graphs")
FEATURES = [
    "age", "trestbps", "chol", "thalach", "oldpeak",
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"
]

def main():
    if not DATA.exists() or not MODEL.exists():
        raise FileNotFoundError("Run create_dataset.py and train_and_save.py first.")
    df = pd.read_csv(DATA)
    X = df[FEATURES]
    y = df["target"]
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = joblib.load(MODEL)
    background = X_train.sample(min(30, len(X_train)), random_state=42)
    examples = X_test.sample(min(10, len(X_test)), random_state=42)

    print("Calculating SHAP values. This may take a few minutes...")
    explainer = shap.Explainer(model.predict_proba, background)
    values = explainer(examples)
    positive_values = values[:, :, 1]

    plt.figure()
    shap.plots.beeswarm(positive_values, show=False)
    plt.tight_layout()
    plt.savefig(OUT / "shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.plots.waterfall(positive_values[0], show=False)
    plt.tight_layout()
    plt.savefig(OUT / "shap_waterfall.png", dpi=160, bbox_inches="tight")
    plt.close()
    print("Saved graphs/shap_summary.png and graphs/shap_waterfall.png")
    print("SHAP explains model behavior; it does not establish medical causation.")

if __name__ == "__main__":
    main()
