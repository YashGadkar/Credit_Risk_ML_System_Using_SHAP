# Explainable Credit Risk Assessment System

## 1. Problem Statement

Financial lenders face high costs from unpredicted loan defaults while working with imbalanced borrower datasets (21.82% historical default rate across 32,581 records). Class-weighted tree ensembles improve default detection but distort probability scales. This project addresses both challenges by:

1. Training and hyperparameter-tuning an **XGBoost** pipeline with median imputation and one-hot encoding.
2. Calibrating predicted probabilities using **5-fold Sigmoid (Platt) Scaling** (`CalibratedClassifierCV`).
3. Optimizing the classification threshold (`0.5666`) on the Precision-Recall curve to maximize F1-score.
4. Providing global and applicant-level **SHAP** attributions so every risk score (`loan_status`: `0 = No Default`, `1 = Loan Default`) is interpretable.

---

## 2. Machine Learning Workflow

1. **Data Validation & Cleaning** (`CREDIT_RISK.ipynb`): Removed duplicate rows and unrealistic outliers (`18 <= person_age <= 100`, `person_emp_length <= person_age`, `person_emp_length <= 60`, `loan_amnt > 0`), yielding **31,525** valid records from **32,581** raw rows.
2. **Preprocessing Pipeline**: Stratified 80/20 split (`25,220` train / `6,305` test) with `ColumnTransformer`:
   - **7 Numerical Features**: `SimpleImputer(strategy="median")`
   - **4 Categorical Features**: `SimpleImputer(strategy="constant", fill_value="Missing")` + `OneHotEncoder(handle_unknown="ignore")` → **26** encoded model features.
3. **Model Selection & Tuning**: Evaluated Logistic Regression vs. XGBoost via 5-fold Stratified CV, then tuned `XGBClassifier` (`scale_pos_weight ≈ 3.6312`) using 150-iteration `RandomizedSearchCV` (`scoring="average_precision"`).
4. **Probability Calibration**: Wrapped the best pipeline in `CalibratedClassifierCV(method="sigmoid", cv=5)` and saved as `Credit_Risk_Model.pkl`.
5. **Threshold Optimization**: Selected `0.5665846458515807` maximizing F1-score on the calibrated test probabilities and saved as `Best_Threshold.pkl`.
6. **SHAP Explainability**: Computed 5-fold ensemble TreeSHAP values for global feature importance and local risk-increasing / risk-decreasing applicant drivers.

---

## 3. Technologies Used

- **ML & Backend**: Python 3.10, FastAPI, Uvicorn, Pandas, NumPy, Scikit-learn (`1.6.1`), XGBoost, Joblib, SHAP
- **Frontend**: React 19, Vite, Tailwind CSS v4, Recharts, Lucide Icons

---

## 4. Project Structure

```text
Credit_Risk/
├── CREDIT_RISK.ipynb          # Complete ML exploration, training, calibration & SHAP notebook
├── credit_risk_dataset.csv    # Original credit risk dataset (32,581 rows)
├── Credit_Risk_Model.pkl      # Saved CalibratedClassifierCV (5-fold XGBoost pipeline)
├── Best_Threshold.pkl         # Saved optimized classification threshold (0.5666)
├── app.py                     # Lightweight FastAPI backend + SHAP endpoints
├── requirements.txt           # Python dependencies (pinned scikit-learn==1.6.1)
├── frontend/
│   ├── src/
│   │   ├── App.jsx            # App shell, navigation, API integration
│   │   ├── components.jsx     # Reusable UI cards, probability bar, SHAP & workflow components
│   │   ├── pages.jsx          # Dashboard, Assessment Form, Explainability & Performance views
│   │   └── index.css          # Tailwind CSS v4 base styles
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
├── README.md
└── .gitignore
```

---

## 5. Model Evaluation Summary

Evaluated on the stratified holdout test set (**6,305** samples: `4,943` No Default, `1,362` Loan Default) at the saved threshold **`0.5666`**:

| Metric / Model Stage | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Baseline Logistic Regression (5-fold CV) | 81.16% | 54.48% | 77.81% | 64.08% | 87.05% |
| Tuned XGBoost (Test, Default `0.50` cutoff) | 93.00% | 88.00% | 79.00% | 83.00% | — |
| **Calibrated Tuned XGBoost (Test, `0.5666` cutoff)** | **93.97%** | **94.88%** | **76.21%** | **84.53%** | **95.18%** |

**Confusion Matrix (Calibrated XGBoost @ `0.5666`):**
- True Negatives (`0 → 0`): **4,887** | False Positives (`0 → 1`): **56**
- False Negatives (`1 → 0`): **324** | True Positives (`1 → 1`): **1,038**
