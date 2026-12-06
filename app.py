"""
Explainable Credit Risk Assessment System - FastAPI Backend

Serves the saved calibrated XGBoost credit risk model (Credit_Risk_Model.pkl),
optimized classification threshold (Best_Threshold.pkl), model evaluation metrics
reproduced from CREDIT_RISK.ipynb, and SHAP explainability.
"""

from contextlib import asynccontextmanager
from pathlib import Path
import threading
from typing import Literal, Optional
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Credit_Risk_Model.pkl"
THRESHOLD_PATH = BASE_DIR / "Best_Threshold.pkl"
DATASET_PATH = BASE_DIR / "credit_risk_dataset.csv"

# Exact feature order expected by the saved preprocessing pipeline
FEATURE_COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

FEATURE_LABELS = {
    "person_age": "Applicant Age (years)",
    "person_income": "Annual Income ($)",
    "person_home_ownership": "Home Ownership",
    "person_emp_length": "Employment Length (years)",
    "loan_intent": "Loan Purpose",
    "loan_grade": "Loan Grade",
    "loan_amnt": "Loan Amount ($)",
    "loan_int_rate": "Interest Rate (%)",
    "loan_percent_income": "Loan-to-Income Ratio",
    "cb_person_default_on_file": "Historical Default on File",
    "cb_person_cred_hist_length": "Credit History Length (years)",
}

# Valid categorical values from credit_risk_dataset.csv and CREDIT_RISK.ipynb
HomeOwnershipType = Literal["MORTGAGE", "OTHER", "OWN", "RENT"]
LoanIntentType = Literal[
    "DEBTCONSOLIDATION",
    "EDUCATION",
    "HOMEIMPROVEMENT",
    "MEDICAL",
    "PERSONAL",
    "VENTURE",
]
LoanGradeType = Literal["A", "B", "C", "D", "E", "F", "G"]
DefaultOnFileType = Literal["N", "Y"]

# Application state loaded on startup
app_state: dict = {
    "model": None,
    "threshold": None,
    "load_error": None,
    "evaluation_cache": None,
    "global_shap_cache": None,
    "shap_lock": threading.Lock(),
}


class ApplicantInput(BaseModel):
    """Validated applicant payload matching the 11 features of the trained model."""

    person_age: int = Field(..., ge=18, le=100, description="Applicant age in years (18-100)")
    person_income: float = Field(..., gt=0, le=10_000_000, description="Annual income in USD (> 0)")
    person_home_ownership: HomeOwnershipType = Field(..., description="Home ownership status")
    person_emp_length: Optional[float] = Field(
        None, ge=0, le=60, description="Employment length in years (0-60)"
    )
    loan_intent: LoanIntentType = Field(..., description="Purpose of the loan")
    loan_grade: LoanGradeType = Field(..., description="Assigned credit loan grade (A-G)")
    loan_amnt: float = Field(..., gt=0, le=1_000_000, description="Requested loan amount in USD")
    loan_int_rate: Optional[float] = Field(
        None, ge=0.1, le=40.0, description="Loan interest rate percentage"
    )
    loan_percent_income: float = Field(
        ..., ge=0.0, le=1.0, description="Loan amount as a fraction of annual income (0.0-1.0)"
    )
    cb_person_default_on_file: DefaultOnFileType = Field(
        ..., description="Whether applicant has a historical default on credit bureau file (Y/N)"
    )
    cb_person_cred_hist_length: int = Field(
        ..., ge=0, le=80, description="Credit history length in years"
    )

    @model_validator(mode="after")
    def check_logical_consistency(self) -> "ApplicantInput":
        if self.person_emp_length is not None and self.person_emp_length > self.person_age:
            raise ValueError("Employment length cannot exceed applicant age.")
        return self


def load_artifacts() -> None:
    """Load the saved calibrated model and optimized classification threshold."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = joblib.load(MODEL_PATH)
        threshold = float(joblib.load(THRESHOLD_PATH))
        app_state["model"] = model
        app_state["threshold"] = threshold
        app_state["load_error"] = None
    except Exception as exc:
        app_state["model"] = None
        app_state["threshold"] = None
        app_state["load_error"] = str(exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Explainable Credit Risk Assessment API",
    description=(
        "REST API serving a calibrated XGBoost credit risk model, "
        "optimized classification threshold, evaluation metrics, and SHAP explainability."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_model():
    if app_state["model"] is None or app_state["threshold"] is None:
        detail = app_state["load_error"] or "Model artifacts are not loaded."
        raise HTTPException(status_code=503, detail=f"Model unavailable: {detail}")
    return app_state["model"], app_state["threshold"]


def _applicant_to_dataframe(applicant: ApplicantInput) -> pd.DataFrame:
    """Convert validated applicant input to a DataFrame with exact column names, order, and dtypes."""
    record = {
        "person_age": int(applicant.person_age),
        "person_income": float(applicant.person_income),
        "person_home_ownership": str(applicant.person_home_ownership),
        "person_emp_length": (
            np.nan if applicant.person_emp_length is None else float(applicant.person_emp_length)
        ),
        "loan_intent": str(applicant.loan_intent),
        "loan_grade": str(applicant.loan_grade),
        "loan_amnt": float(applicant.loan_amnt),
        "loan_int_rate": (
            np.nan if applicant.loan_int_rate is None else float(applicant.loan_int_rate)
        ),
        "loan_percent_income": float(applicant.loan_percent_income),
        "cb_person_default_on_file": str(applicant.cb_person_default_on_file),
        "cb_person_cred_hist_length": int(applicant.cb_person_cred_hist_length),
    }
    return pd.DataFrame([record], columns=FEATURE_COLUMNS)


def _get_notebook_test_split() -> tuple[pd.DataFrame, pd.Series]:
    """Reproduce the exact data cleaning and stratified test split from CREDIT_RISK.ipynb."""
    if not DATASET_PATH.exists():
        raise HTTPException(status_code=404, detail="credit_risk_dataset.csv not found.")

    df = pd.read_csv(DATASET_PATH)
    df_copy = df.copy()
    df_copy.drop_duplicates(inplace=True)
    df_copy = df_copy[(df_copy["person_age"] >= 18) & (df_copy["person_age"] <= 100)]
    df_copy = df_copy[
        (df_copy["person_emp_length"] <= df_copy["person_age"])
        & (df_copy["person_emp_length"] <= 60)
    ]
    df_copy = df_copy[df_copy["loan_amnt"] > 0]

    X = df_copy.drop("loan_status", axis=1)[FEATURE_COLUMNS]
    y = df_copy["loan_status"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_test, y_test


def _predict_single(applicant: ApplicantInput) -> dict:
    model, threshold = _require_model()
    input_df = _applicant_to_dataframe(applicant)
    prob = float(model.predict_proba(input_df)[0, 1])
    predicted_class = int(prob >= threshold)
    risk_classification = "High Risk" if predicted_class == 1 else "Low Risk"

    return {
        "default_probability": round(prob, 6),
        "default_probability_percent": round(prob * 100, 2),
        "predicted_class": predicted_class,
        "predicted_label": "Loan Default (1)" if predicted_class == 1 else "No Default (0)",
        "risk_classification": risk_classification,
        "threshold": threshold,
        "threshold_percent": round(threshold * 100, 2),
        "disclaimer": (
            "This output provides an ML-based credit default risk estimate for analytical "
            "demonstration only and does not constitute an automated loan approval or rejection decision."
        ),
    }


@app.get("/")
def root():
    """Basic API information."""
    return {
        "name": "Explainable Credit Risk Assessment API",
        "version": "1.0.0",
        "target_variable": {
            "name": "loan_status",
            "0": "No default",
            "1": "Loan default",
        },
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "explain": "/explain",
            "explain_global": "/explain/global",
            "model_performance": "/model-performance",
        },
    }


@app.get("/health")
def health():
    """Check whether the saved model and classification threshold loaded successfully."""
    loaded = app_state["model"] is not None and app_state["threshold"] is not None
    if not loaded:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "model_loaded": app_state["model"] is not None,
                "threshold_loaded": app_state["threshold"] is not None,
                "error": app_state["load_error"],
            },
        )
    return {
        "status": "healthy",
        "model_loaded": True,
        "threshold_loaded": True,
        "model_type": type(app_state["model"]).__name__,
        "threshold": app_state["threshold"],
        "features_expected": FEATURE_COLUMNS,
    }


@app.post("/predict")
def predict(applicant: ApplicantInput):
    """Predict default probability and risk classification for a single applicant."""
    try:
        return _predict_single(applicant)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(exc)}")


@app.get("/model-performance")
def model_performance():
    """Return test-set evaluation metrics and curves reproduced from CREDIT_RISK.ipynb."""
    if app_state["evaluation_cache"] is not None:
        return app_state["evaluation_cache"]

    model, threshold = _require_model()
    X_test, y_test = _get_notebook_test_split()

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    # ROC curve (downsample cleanly for lightweight JSON rendering)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_step = max(1, len(fpr) // 120)
    roc_points = [
        {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
        for i in range(0, len(fpr), roc_step)
    ]
    if roc_points[-1]["fpr"] != 1.0 or roc_points[-1]["tpr"] != 1.0:
        roc_points.append({"fpr": 1.0, "tpr": 1.0})

    # Precision-Recall curve
    precisions, recalls, _ = precision_recall_curve(y_test, y_prob)
    pr_step = max(1, len(precisions) // 120)
    pr_points = [
        {"recall": round(float(recalls[i]), 4), "precision": round(float(precisions[i]), 4)}
        for i in range(0, len(precisions), pr_step)
    ]
    pr_points.sort(key=lambda p: p["recall"])

    # Calibration curve (10 bins)
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)
    calibration_points = [
        {
            "mean_predicted_probability": round(float(pp), 4),
            "fraction_of_positives": round(float(pt), 4),
        }
        for pp, pt in zip(prob_pred, prob_true)
    ]

    result = {
        "model_summary": {
            "algorithm": "Calibrated Tuned XGBoost Classifier",
            "calibration": "Sigmoid (Platt Scaling), 5-fold CV",
            "threshold": threshold,
            "test_samples": int(len(y_test)),
            "test_class_distribution": {
                "no_default_0": int((y_test == 0).sum()),
                "loan_default_1": int((y_test == 1).sum()),
            },
        },
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        },
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "curves": {
            "roc": roc_points,
            "precision_recall": pr_points,
            "calibration": calibration_points,
        },
        "model_comparison": [
            {
                "stage": "Baseline Logistic Regression (5-fold CV)",
                "roc_auc": 0.8705,
                "accuracy": 0.8116,
                "precision": 0.5448,
                "recall": 0.7781,
                "f1_score": 0.6408,
            },
            {
                "stage": "Baseline Logistic Regression (Test Set)",
                "roc_auc": None,
                "accuracy": 0.82,
                "precision": 0.56,
                "recall": 0.79,
                "f1_score": 0.65,
            },
            {
                "stage": "XGBoost Default Params (5-fold CV)",
                "roc_auc": 0.9471,
                "accuracy": 0.9180,
                "precision": 0.8191,
                "recall": 0.7963,
                "f1_score": 0.8073,
            },
            {
                "stage": "Tuned XGBoost (Test Set, Default 0.50)",
                "roc_auc": None,
                "accuracy": 0.93,
                "precision": 0.88,
                "recall": 0.79,
                "f1_score": 0.83,
            },
            {
                "stage": "Calibrated Tuned XGBoost (Test Set, Opt. Threshold)",
                "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred)), 4),
                "recall": round(float(recall_score(y_test, y_pred)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred)), 4),
            },
        ],
    }

    app_state["evaluation_cache"] = result
    return result


def _compute_ensemble_treeshap(
    X_df: pd.DataFrame,
) -> tuple[np.ndarray, float, list[str], np.ndarray]:
    """
    Compute 5-fold averaged TreeSHAP values using the saved calibrated model's
    preprocessing pipelines and XGBClassifier boosters.

    Tries shap.TreeExplainer first; if an XGBoost 3.x / SHAP base_score string
    format mismatch occurs, seamlessly uses XGBoost's native C++ TreeSHAP engine
    (pred_contribs=True) and returns identical log-odds SHAP attributions.
    """
    model, _ = _require_model()
    fold_shap_matrices = []
    fold_base_values = []
    feature_names: list[str] = []
    first_transformed = None

    for cal in model.calibrated_classifiers_:
        pipe = cal.estimator
        preprocessor = pipe.named_steps["preprocessor"]
        classifier = pipe.named_steps["classifier"]

        if not feature_names:
            feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

        X_trans = preprocessor.transform(X_df)
        if hasattr(X_trans, "toarray"):
            X_trans = X_trans.toarray()
        X_trans = np.asarray(X_trans, dtype=np.float32)

        if first_transformed is None:
            first_transformed = X_trans

        try:
            explainer = shap.TreeExplainer(classifier)
            shap_vals = np.asarray(explainer.shap_values(X_trans), dtype=np.float64)
            expected_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        except ValueError:
            contribs = classifier.get_booster().predict(
                xgb.DMatrix(X_trans), pred_contribs=True
            )
            shap_vals = np.asarray(contribs[:, :-1], dtype=np.float64)
            expected_val = float(np.mean(contribs[:, -1]))

        fold_shap_matrices.append(shap_vals)
        fold_base_values.append(expected_val)

    mean_shap = np.mean(fold_shap_matrices, axis=0)
    mean_base_value = float(np.mean(fold_base_values))
    return mean_shap, mean_base_value, feature_names, first_transformed


def _format_input_value(feature: str, value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Missing (imputed)"
    if feature in ("person_income", "loan_amnt"):
        return f"${float(value):,.0f}"
    if feature == "loan_int_rate":
        return f"{float(value):.2f}%"
    if feature == "loan_percent_income":
        return f"{float(value):.2f} ({float(value) * 100:.0f}%)"
    if feature in ("person_age", "cb_person_cred_hist_length"):
        return f"{int(value)} yrs"
    if feature == "person_emp_length":
        return f"{float(value):g} yrs"
    return str(value)


@app.post("/explain")
def explain_applicant(applicant: ApplicantInput):
    """Compute local TreeSHAP explanations for an applicant using the saved model."""
    try:
        input_df = _applicant_to_dataframe(applicant)
        mean_shap, base_value, feature_names, X_trans = _compute_ensemble_treeshap(input_df)
        row_shap = mean_shap[0]
        row_trans = X_trans[0]

        explanation_obj = shap.Explanation(
            values=row_shap,
            base_values=base_value,
            data=row_trans,
            feature_names=feature_names,
        )

        # Group one-hot encoded categorical attributions back to the 11 input features
        grouped_contributions = []
        raw_row = input_df.iloc[0]
        for col in FEATURE_COLUMNS:
            indices = [
                idx
                for idx, fn in enumerate(feature_names)
                if fn == f"num__{col}" or fn.startswith(f"cat__{col}_")
            ]
            shap_sum = float(np.sum(explanation_obj.values[indices]))
            grouped_contributions.append(
                {
                    "feature": col,
                    "label": FEATURE_LABELS[col],
                    "input_value": _format_input_value(col, raw_row[col]),
                    "shap_value": round(shap_sum, 6),
                    "abs_shap": round(abs(shap_sum), 6),
                    "direction": "increases_risk" if shap_sum >= 0 else "decreases_risk",
                }
            )

        grouped_contributions.sort(key=lambda item: item["abs_shap"], reverse=True)

        transformed_contributions = [
            {
                "feature": fname,
                "value": float(val),
                "shap_value": round(float(sval), 6),
                "direction": "increases_risk" if sval >= 0 else "decreases_risk",
            }
            for fname, val, sval in zip(feature_names, row_trans, explanation_obj.values)
        ]
        transformed_contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)

        risk_increasing = sorted(
            [item for item in grouped_contributions if item["shap_value"] > 0],
            key=lambda item: item["shap_value"],
            reverse=True,
        )
        risk_decreasing = sorted(
            [item for item in grouped_contributions if item["shap_value"] < 0],
            key=lambda item: item["shap_value"],
        )

        model_margin = float(base_value + np.sum(explanation_obj.values))

        return {
            "base_value": round(base_value, 6),
            "model_margin": round(model_margin, 6),
            "grouped_contributions": grouped_contributions,
            "transformed_contributions": transformed_contributions,
            "risk_increasing_factors": risk_increasing,
            "risk_decreasing_factors": risk_decreasing,
            "method": "5-Fold Averaged TreeSHAP (XGBClassifier Log-Odds Contributions)",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SHAP explanation failed: {str(exc)}")


@app.get("/explain/global")
def explain_global():
    """Return global mean(|SHAP|) feature importance computed on the holdout test split."""
    if app_state["global_shap_cache"] is not None:
        return app_state["global_shap_cache"]

    with app_state["shap_lock"]:
        if app_state["global_shap_cache"] is not None:
            return app_state["global_shap_cache"]

        X_test, _ = _get_notebook_test_split()
        mean_shap, _, feature_names, _ = _compute_ensemble_treeshap(X_test)

        mean_abs_transformed = np.abs(mean_shap).mean(axis=0)
        transformed_importance = [
            {
                "feature": fname,
                "mean_abs_shap": round(float(val), 6),
            }
            for fname, val in zip(feature_names, mean_abs_transformed)
        ]
        transformed_importance.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

        grouped_importance = []
        for col in FEATURE_COLUMNS:
            indices = [
                idx
                for idx, fn in enumerate(feature_names)
                if fn == f"num__{col}" or fn.startswith(f"cat__{col}_")
            ]
            grouped_mean_abs = float(np.abs(mean_shap[:, indices].sum(axis=1)).mean())
            grouped_importance.append(
                {
                    "feature": col,
                    "label": FEATURE_LABELS[col],
                    "mean_abs_shap": round(grouped_mean_abs, 6),
                }
            )
        grouped_importance.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

        result = {
            "sample_count": int(len(X_test)),
            "grouped_importance": grouped_importance,
            "transformed_importance": transformed_importance,
            "method": "Mean |TreeSHAP| across holdout test set (5-fold ensemble)",
        }
        app_state["global_shap_cache"] = result
        return result
