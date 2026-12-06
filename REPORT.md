# Project Report: Heart Disease Risk Prediction System

## 1. Background
This project demonstrates how structured health-related records can be explored and used in a supervised machine-learning classification exercise. The system predicts a binary label derived from the selected dataset's original target field.

**Educational limitation:** The output is not a diagnosis or an estimate of an individual's real medical risk. It must not be used for treatment, emergency-care, or other medical decisions.

## 2. Problem statement
Build a classification workflow that accepts the selected dataset features and predicts the binary class derived from the original Cleveland dataset target.

## 3. Dataset
The project uses the processed Cleveland subset of the UCI Heart Disease dataset. The commonly used subset contains 303 records. The download script records the dataset in `dataset/heart_disease.csv`.

Target mapping:
- Original target 0 -> binary target 0.
- Original target 1, 2, 3, or 4 -> binary target 1.

One row represents one record in the source dataset. The source dataset's documentation should be consulted for variable definitions and codes.

## 4. Data inspection and preparation
The analysis script displays the first records, shape, data types, descriptive statistics, and missing-value counts. The training pipeline imputes numeric missing values with the median and categorical missing values with the most frequent value. Numeric features are standardized and categorical features are one-hot encoded. Preprocessing is fitted only on the training data through a Scikit-learn Pipeline.

## 5. Exploratory visualization
Five charts are generated:
1. Target class count.
2. Age distribution.
3. Cholesterol distribution.
4. Maximum heart rate comparison across target classes.
5. Correlation heatmap for numeric columns.

Write observations from the actual generated graphs here. A correlation does not establish cause and effect.

## 6. Models
Two classifiers are trained:
- Logistic Regression.
- Random Forest.

Both use the same preprocessing approach. The models are evaluated on a stratified 20% test split with a fixed random state.

## 7. Evaluation
The scripts calculate accuracy, precision, recall, F1-score, confusion matrices, and classification reports. Actual values are saved to `reports/model_metrics.json` after running the training script.

Selected model: see `selected_model` in `reports/model_metrics.json`. The script selects the model with the higher F1-score on this particular held-out split. Explain the trade-offs and the effects of false positives and false negatives when presenting the results.

## 8. Flask API
The Flask application loads the complete saved pipeline and exposes `POST /predict`. It checks that all expected feature fields are present, creates a one-row DataFrame, and returns the predicted dataset class and model probabilities when available.

## 9. SHAP explanation
The SHAP script creates a beeswarm summary plot and a waterfall plot for the positive-class output. The summary plot describes feature contributions across selected records; the waterfall plot explains contributions for one record. SHAP describes model behavior, not medical causation.

## 10. Limitations and conclusion
The dataset is small, historical, and suitable for classroom practice rather than clinical claims. Dataset coding, missing values, class balance, sample selection, and the random split affect results. The project demonstrates a complete educational workflow from data preparation to a prediction API and model explanation. Further validation on larger, independent, representative datasets would be necessary before any real-world research conclusions; this student project is not a medical tool.

## 11. Run record
Complete this section after running the project:
- Run date:
- Python version:
- Dataset rows and columns:
- Logistic Regression metrics:
- Random Forest metrics:
- Selected model and reason:
- Observations from the five charts:
- Observations from SHAP plots:
