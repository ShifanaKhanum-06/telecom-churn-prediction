import json
import logging
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ─────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churn_api")

# ─────────────────────────────────────────
# ROBUST PATHS (works regardless of cwd)
# ─────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

app = FastAPI(
    title="Telecom Churn Intelligence API",
    description="Predicts customer churn risk with SHAP-based explanations.",
    version="1.0.0",
)

# ─────────────────────────────────────────
# LOAD MODEL ARTIFACTS ONCE AT STARTUP
# ─────────────────────────────────────────
try:
    model = joblib.load(os.path.join(MODELS_DIR, "xgboost_best.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    with open(os.path.join(MODELS_DIR, "feature_names.json"), "r") as f:
        feature_names = json.load(f)
    explainer = joblib.load(os.path.join(MODELS_DIR, "shap_explainer.pkl"))
    logger.info("Model artifacts loaded successfully.")
except FileNotFoundError as e:
    logger.critical(f"Could not load model artifacts: {e}")
    raise


# ─────────────────────────────────────────
# REQUEST SCHEMA (real validation, auto docs at /docs)
# ─────────────────────────────────────────
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=100)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    class Config:
        json_schema_extra = {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 79.85,
                "TotalCharges": 958.20,
            }
        }


@app.get("/")
def home():
    return {"message": "Churn Intelligence API running", "status": "healthy"}


@app.get("/health")
def health():
    """Lightweight health check for deployment platforms / uptime monitors."""
    return {"status": "ok", "model_loaded": model is not None}


# ─────────────────────────────────────────
# PREPROCESS (MATCH STREAMLIT)
# ─────────────────────────────────────────
def preprocess(data: dict):
    df = pd.DataFrame([data])

    # Fix numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    # Feature engineering
    tenure = df['tenure'].iloc[0]
    monthly = df['MonthlyCharges'].iloc[0]
    total = df['TotalCharges'].iloc[0]

    df['avg_monthly_revenue'] = total / tenure if tenure > 0 else monthly

    # One-hot encoding
    df = pd.get_dummies(df)

    # Match training features
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_names]

    # Scale
    df_scaled = scaler.transform(df)

    return pd.DataFrame(df_scaled, columns=feature_names)


# ─────────────────────────────────────────
# PREDICT API
# ─────────────────────────────────────────
@app.post("/predict")
def predict(data: CustomerData):
    try:
        X = preprocess(data.model_dump())

        # Prediction
        pred = int(model.predict(X)[0])
        prob = float(model.predict_proba(X)[0][1])

        # SHAP
        shap_values = explainer(X)
        shap_vals = shap_values.values[0]

        # Top features
        feature_impact = dict(zip(feature_names, shap_vals))

        sorted_features = sorted(
            feature_impact.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:5]

        explanations = [
            {
                "feature": f.replace("_", " "),
                "impact": float(v),
                "effect": "increases risk" if v > 0 else "reduces risk"
            }
            for f, v in sorted_features
        ]

        return {
            "prediction": pred,
            "probability": round(prob, 3),
            "risk_level": (
                "LOW" if prob < 0.3 else
                "MEDIUM" if prob < 0.7 else
                "HIGH"
            ),
            "explanations": explanations
        }

    except Exception as e:
        # Log full detail server-side; never leak internals to the client.
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please check your input values and try again.",
        ) from e