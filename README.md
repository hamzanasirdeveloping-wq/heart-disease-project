# Heart Disease Risk Prediction System

An educational machine-learning classification project based on the UCI Cleveland Heart Disease dataset. It demonstrates dataset preparation, exploratory analysis, model comparison, evaluation, a Flask API, and SHAP explanations.

> **Important:** This project is for learning only. It does not diagnose heart disease, estimate a person's real medical risk, or replace a qualified health professional. Never use it for treatment or emergency-care decisions.

## 1. Project structure

```text
Heart_Disease_Project/
├── dataset/
│   └── heart_disease.csv              # created by create_dataset.py
├── notebooks/
│   └── heart_disease_analysis.ipynb
├── models/                             # trained model files are created here
├── graphs/                             # charts and SHAP plots are saved here
├── reports/
│   └── model_metrics.json              # evaluation results
├── create_dataset.py
├── analyze_and_visualize.py
├── train_and_save.py
├── explain_shap.py
├── app (1).py
├── run_all.py
├── requirements.txt
├── README.md
└── REPORT.md
```

## 2. Requirements and installation

Use Python 3.10 or newer. Open a terminal in this project folder.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\\Scripts\\Activate.ps1
```

**Windows Command Prompt**
```bat
.venv\\Scripts\\activate.bat
```

Install packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Run the complete project

The dataset is downloaded from the UCI Machine Learning Repository when you run the script. An internet connection is required for this first step.

```bash
python run_all.py
```

This creates the dataset, five required visualizations, trained pipelines, and evaluation results. SHAP is separate because it can take longer:

```bash
python explain_shap.py
```

## 4. Start the Flask API

After training, run:

```bash
python "app (1).py"
```

Open `http://127.0.0.1:5000/` in your browser. The prediction endpoint is:

`POST http://127.0.0.1:5000/predict`

Example JSON body (illustrative format only; use codes and ranges documented by the dataset):

```json
{
  "age": 54, "sex": 1, "cp": 0, "trestbps": 130,
  "chol": 246, "fbs": 0, "restecg": 1, "thalach": 150,
  "exang": 0, "oldpeak": 1.0, "slope": 1, "ca": 0, "thal": 2
}
```

Example response shape:

```json
{
  "predicted_class": 0,
  "meaning": "Negative class according to the selected dataset label",
  "notice": "Educational output only. Not a diagnosis or a real medical risk estimate.",
  "model_probability": [0.7, 0.3]
}
```

The numbers above are examples of response format, not actual model results.

## 5. Dataset and target

Dataset: UCI Machine Learning Repository, Heart Disease dataset, Cleveland processed subset.

Source: https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data

The original `num` target is mapped as follows:
- Original `num = 0` becomes `target = 0`.
- Original `num = 1, 2, 3, or 4` becomes `target = 1`.

The project guide describes this as a classroom conversion. It is a dataset label, not a clinical diagnosis. Check the dataset documentation and licensing/terms before redistribution.

## 6. Required graphs

The analysis script creates:
- `graphs/target_count.png`
- `graphs/age_distribution.png`
- `graphs/cholesterol_distribution.png`
- `graphs/heart_rate_comparison.png`
- `graphs/correlation_heatmap.png`

SHAP adds:
- `graphs/shap_summary.png`
- `graphs/shap_waterfall.png`

## 7. Model evaluation

The project trains Logistic Regression and Random Forest using preprocessing pipelines. It reports accuracy, precision, recall, F1-score, confusion matrices, and classification reports. The selected model is the one with the higher F1-score on the held-out test split in that run. Results can vary with dataset version and software versions.

## 8. Important limitations

The Cleveland subset is small and intended for classroom practice. A random test split does not establish clinical validity or generalization to other populations. The data may contain historical coding conventions, missing values, and class imbalance. SHAP describes how the fitted model uses input features; it does not prove causation. The API output must not be used for medical decisions.
