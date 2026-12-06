# Explainable Credit Risk Assessment System

An interactive Machine Learning web application that demonstrates calibrated credit default risk prediction (`loan_status`) and transparent **TreeSHAP** explainability using a FastAPI backend and a React + Tailwind CSS + Recharts frontend.

> **Disclaimer:** This application demonstrates an ML-based credit default risk estimation model (`0 = No Default`, `1 = Loan Default`) for analytical purposes only and does not make automated loan approval or rejection decisions.

---

## Problem Statement

Financial lenders face high costs from unpredicted loan defaults while working with imbalanced borrower datasets (21.82% historical default rate across 32,581 records). Class-weighted tree ensembles improve default detection but distort probability scales. This project solves both challenges by:

1. Training and hyperparameter-tuning an **XGBoost** pipeline with median imputation and one-hot encoding.
2. Calibrating predicted probabilities using **5-fold Sigmoid (Platt) Scaling** (`CalibratedClassifierCV`).
3. Optimizing the classification threshold (`0.5666`) on the Precision-Recall curve to maximize F1-score.
4. Providing global and applicant-level **SHAP** attributions so every risk score is interpretable.

---

## Machine Learning Workflow

1. **Data Validation & Cleaning** (`CREDIT_RISK.ipynb`): Removed duplicate rows and unrealistic outliers (`18 <= person_age <= 100`, `person_emp_length <= person_age`, `person_emp_length <= 60`, `loan_amnt > 0`), yielding **31,525** valid records from **32,581** raw rows.
2. **Preprocessing Pipeline**: Stratified 80/20 split (`25,220` train / `6,305` test) with `ColumnTransformer`:
   - **7 Numerical Features**: `SimpleImputer(strategy="median")`
   - **4 Categorical Features**: `SimpleImputer(strategy="constant", fill_value="Missing")` + `OneHotEncoder(handle_unknown="ignore")` → **26** encoded model features.
3. **Model Selection & Tuning**: Evaluated Logistic Regression vs. XGBoost via 5-fold Stratified CV, then tuned `XGBClassifier` (`scale_pos_weight ≈ 3.6312`) using 150-iteration `RandomizedSearchCV` (`scoring="average_precision"`).
4. **Probability Calibration**: Wrapped the best pipeline in `CalibratedClassifierCV(method="sigmoid", cv=5)` and saved as `Credit_Risk_Model.pkl`.
5. **Threshold Optimization**: Selected `0.5665846458515807` maximizing F1-score on the calibrated test probabilities and saved as `Best_Threshold.pkl`.
6. **SHAP Explainability**: Computed 5-fold ensemble TreeSHAP values for global feature importance and local risk-increasing / risk-decreasing applicant drivers.

---

## Technologies Used

- **ML & Backend**: Python 3.10, FastAPI, Uvicorn, Pandas, NumPy, Scikit-learn (`1.6.1`), XGBoost, Joblib, SHAP
- **Frontend**: React 19, Vite, Tailwind CSS v4, Recharts, Lucide Icons

---

## Project Structure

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

## Installation Instructions

### Prerequisites
- Python **3.10** (recommended to match `scikit-learn==1.6.1` used when saving `Credit_Risk_Model.pkl`)
- Node.js **18+** and `npm`

### 1. Backend Setup
```bash
# Create and activate a Python 3.10 virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# Install backend dependencies
pip install -r requirements.txt
```

### 2. Frontend Setup
```bash
cd frontend
npm install
```

---

## Running the Application

### Start the Backend (FastAPI)
From the project root:
```bash
# Using the virtual environment
.\.venv\Scripts\python.exe -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
```
- API Docs (Swagger UI): `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

### Start the Frontend (React + Vite)
In a second terminal inside `frontend/`:
```bash
npm run dev
```
- Open `http://127.0.0.1:5173` in your browser.
- Optional: set `VITE_API_BASE_URL` in `frontend/.env` when deploying the backend to a separate host.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | API metadata and available routes |
| `GET` | `/health` | Verifies `Credit_Risk_Model.pkl` and `Best_Threshold.pkl` are loaded |
| `POST` | `/predict` | Returns calibrated default probability, class (`0`/`1`), risk tier, and threshold |
| `POST` | `/explain` | Returns local TreeSHAP contributions (risk-increasing & risk-decreasing drivers) |
| `GET` | `/explain/global` | Returns global mean `|SHAP|` feature importance across the test split (`6,305` rows) |
| `GET` | `/model-performance` | Returns Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, ROC, PR & Calibration curves |

---

## Model Evaluation Summary

Evaluated on the stratified holdout test set (**6,305** samples: `4,943` No Default, `1,362` Loan Default) at the saved threshold **`0.5666`**:

| Metric / Model Stage | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Baseline Logistic Regression (5-fold CV) | 81.16% | 54.48% | 77.81% | 64.08% | 87.05% |
| Tuned XGBoost (Test, Default `0.50` cutoff) | 93.00% | 88.00% | 79.00% | 83.00% | — |
| **Calibrated Tuned XGBoost (Test, `0.5666` cutoff)** | **93.97%** | **94.88%** | **76.21%** | **84.53%** | **95.18%** |

**Confusion Matrix (Calibrated XGBoost @ `0.5666`):**
- True Negatives (`0 → 0`): **4,887** | False Positives (`0 → 1`): **56**
- False Negatives (`1 → 0`): **324** | True Positives (`1 → 1`): **1,038**

---

## Screenshots

> Add screenshots of your running UI here after launching the app locally:
> - **Dashboard**: Overview, KPI cards, and ML workflow
> - **Credit Risk Assessment**: 11-feature applicant form, calibrated probability gauge, and local SHAP explanation
> - **SHAP Explainability**: Global feature importance across 11 input features and 26 encoded features
> - **Model Performance**: Confusion matrix, ROC curve, Precision-Recall curve, and Calibration curve

---

## Deployment Notes

- **Backend**: Run `uvicorn app:app --host 0.0.0.0 --port 8000` (e.g., on Render, Railway, or a VM) ensuring `Credit_Risk_Model.pkl`, `Best_Threshold.pkl`, and `credit_risk_dataset.csv` remain alongside `app.py` and `scikit-learn==1.6.1` is installed.
- **Frontend**: Run `npm run build` inside `frontend/` to generate `frontend/dist/` and deploy to Vercel, Netlify, or serve via a static CDN with `VITE_API_BASE_URL` pointing to your FastAPI URL (and add that frontend origin to `allow_origins` in `app.py`).
