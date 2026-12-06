"""Train, compare, evaluate, and save complete preprocessing/model pipelines."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

DATA = Path("dataset/heart_disease.csv")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = NUMERIC + CATEGORICAL

def main():
    if not DATA.exists():
        raise FileNotFoundError("Dataset not found. Run: python create_dataset.py")
    df = pd.read_csv(DATA)
    required = FEATURES + ["target"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    X = df[FEATURES].copy()
    y = pd.to_numeric(df["target"], errors="coerce")
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid].astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("The target must contain both binary classes 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])

    models = {
        "Logistic Regression": Pipeline([
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))
        ]),
        "Random Forest": Pipeline([
            ("preprocess", preprocessor),
            ("model", RandomForestClassifier(
                n_estimators=300, random_state=42, class_weight="balanced"
            ))
        ])
    }

    results = {}
    fitted = {}
    for name, pipeline in models.items():
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            "classification_report": classification_report(
                y_test, predictions, zero_division=0, output_dict=True
            )
        }
        results[name] = metrics
        fitted[name] = pipeline
        print(name, {k: v for k, v in metrics.items() if k != "classification_report"})
        print(classification_report(y_test, predictions, zero_division=0))

    # Select by F1 for this educational demonstration, not accuracy alone.
    best_name = max(results, key=lambda name: results[name]["f1_score"])
    best_pipeline = fitted[best_name]
    joblib.dump(best_pipeline, MODEL_DIR / "heart_disease_pipeline.pkl")
    joblib.dump(fitted["Logistic Regression"], MODEL_DIR / "logistic_regression_pipeline.pkl")
    joblib.dump(fitted["Random Forest"], MODEL_DIR / "random_forest_pipeline.pkl")

    summary = {
        "selected_model": best_name,
        "selection_reason": "Highest F1-score on the held-out test split in this run.",
        "target_mapping": "0 = original UCI target 0; 1 = original UCI target 1, 2, 3, or 4.",
        "test_records": int(len(y_test)),
        "metrics": results
    }
    with open(REPORT_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSelected model: {best_name}")
    print("Saved complete pipelines in models/ and metrics in reports/model_metrics.json")
    print("These results are for this dataset split only, not clinical performance.")

if __name__ == "__main__":
    main()
