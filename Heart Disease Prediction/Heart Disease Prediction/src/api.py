from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import numpy as np
from model_utils import load_artifacts

# Initialize FastAPI app
app = FastAPI(
    title="Heart Disease Prediction API",
    description="API for predicting heart disease risk using machine learning models",
    version="1.0.0"
)

# Load model artifacts on startup
model, scaler, metadata = load_artifacts()

if model is None:
    raise RuntimeError("Model artifacts not found. Please train the model first.")

# Pydantic model for request
class PredictionRequest(BaseModel):
    features: List[float]

@app.get("/")
def read_root():
    """Root endpoint"""
    return {"message": "Heart Disease Prediction API", "status": "running"}

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

@app.post("/predict")
def predict_heart_disease(request: PredictionRequest):
    """Predict heart disease risk"""
    try:
        # Convert features to numpy array and scale
        features = np.array(request.features).reshape(1, -1)

        if scaler:
            features_scaled = scaler.transform(features)
        else:
            features_scaled = features

        # Make prediction
        prediction = int(model.predict(features_scaled)[0])
        probability = float(model.predict_proba(features_scaled)[0][1])

        return {
            "prediction": prediction,
            "probability": probability,
            "risk_level": "High Risk" if prediction == 1 else "Low Risk"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/model-info")
def get_model_info():
    """Get information about the trained model"""
    if metadata:
        return {
            "chosen_model": metadata.get("chosen_model", "Unknown"),
            "evaluations": metadata.get("evaluations", {})
        }
    else:
        return {"message": "No metadata available"}