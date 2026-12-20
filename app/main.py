
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from app.schemas import (
    HeartDiseaseInput,
    PredictionResponse,
    HealthResponse
)


# -------------------------------------
# 1. Load the trained ML model
# -------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "model" / "heart_model.joblib"

model_artifact = joblib.load(MODEL_PATH)

model = model_artifact["model"]
FEATURES = model_artifact["features"]
MODEL_TYPE = model_artifact["model_type"]


# -------------------------------------
# 2. Create FastAPI application
# -------------------------------------

app = FastAPI(
    title="Heart Disease Prediction API",
    description="An educational Machine Learning API using Logistic Regression.",
    version="1.0.0"
)


# -------------------------------------
# 3. Homepage Endpoint
# -------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to Heart Disease Prediction API",
        "description": "An educational Machine Learning API using Logistic Regression.",
        "documentation": "/docs",
        "health_check": "/health",
        "model_information": "/info",
        "prediction_endpoint": "/predict"
    }


# -------------------------------------
# 4. Health Check Endpoint
# -------------------------------------

@app.get("/health", response_model=HealthResponse)
def health_check():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# -------------------------------------
# 5. Model Information Endpoint
# -------------------------------------

@app.get("/info")
def model_info():

    return {
        "model_type": MODEL_TYPE,
        "features": FEATURES,
        "number_of_features": len(FEATURES),
        "target": "heart disease presence or absence"
    }


# -------------------------------------
# 6. Prediction Endpoint
# -------------------------------------

@app.post("/predict", response_model=PredictionResponse)
def predict_heart_disease(data: HeartDiseaseInput):

    input_data = data.model_dump()

    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    return {
        "heart_disease": bool(prediction == 1),
        "probability": round(float(probability), 4)
    }
