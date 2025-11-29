from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import joblib
import pandas as pd
import uvicorn
import os
import yaml
from datetime import datetime

app = FastAPI(
    title="Transaction Categorizer API",
    description="MLOps Pipeline for Personal Finance Transaction Categorization",
    version="1.0.0"
)

# Global variables for model and encoder
model_pipeline = None
label_encoder = None

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

@app.on_event("startup")
def load_model():
    """Load the trained model on startup"""
    global model_pipeline, label_encoder
    try:
        # Use the natural model with 88% accuracy
        model_path = "models/model_natural.joblib"
        encoder_path = "models/label_encoder_natural.joblib"
        
        if not os.path.exists(model_path):
            print(f"Warning: Model not found at {model_path}")
            print("Please train the model first using: python src/models/train_natural.py")
            return
            
        model_pipeline = joblib.load(model_path)
        label_encoder = joblib.load(encoder_path)
        print(f"✅ Model loaded successfully from {model_path}")
        print(f"✅ Categories: {list(label_encoder.classes_)}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")

class TransactionInput(BaseModel):
    """Input model for transaction prediction"""
    transaction_id: str = Field(default="TXN001", description="Unique transaction ID")
    date: str = Field(default="2024-01-15", description="Transaction date (YYYY-MM-DD)")
    amount: float = Field(..., description="Transaction amount", gt=0)
    transaction_description: str = Field(..., alias="Transaction Description", description="Merchant and description")
    type: str = Field(default="Expense", description="Transaction type (Income/Expense)")
    
    class Config:
        allow_population_by_field_name = True
        schema_extra = {
            "example": {
                "transaction_id": "TXN001",
                "date": "2024-01-15",
                "amount": 45.50,
                "Transaction Description": "Starbucks - Coffee",
                "type": "Expense"
            }
        }

class PredictionOutput(BaseModel):
    """Output model for prediction response"""
    transaction_id: str
    predicted_category: str
    confidence: float
    all_probabilities: dict
    timestamp: str

@app.get("/", tags=["Health"])
def root():
    """Root endpoint"""
    return {
        "message": "Transaction Categorizer API",
        "version": "1.0.0",
        "status": "running",
        "model": "Natural 88% Accuracy Model",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs"
        }
    }

@app.get("/health", tags=["Health"])
def health_check():
    """Health check endpoint"""
    model_status = "loaded" if model_pipeline is not None else "not_loaded"
    return {
        "status": "ok",
        "model_status": model_status,
        "categories": list(label_encoder.classes_) if label_encoder else None
    }

@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
def predict_transaction(transaction: TransactionInput):
    """
    Predict the category for a financial transaction.
    
    Returns the predicted category, confidence score, and probabilities for all categories.
    """
    if model_pipeline is None or label_encoder is None:
        raise HTTPException(
            status_code=503, 
            detail="Model not loaded. Please train the model first."
        )
    
    try:
        # Prepare input data
        data = transaction.dict(by_alias=True)
        
        # Add derived features
        trans_date = pd.to_datetime(data.get('date', '2024-01-01'))
        
        input_df = pd.DataFrame([{
            'Transaction Description': data['Transaction Description'],
            'Type': data.get('type', 'Expense'),
            'Amount': data['amount'],
            'month': trans_date.month,
            'day_of_week': trans_date.dayofweek,
            'is_weekend': 1 if trans_date.dayofweek >= 5 else 0
        }])
        
        # Predict
        prediction_encoded = model_pipeline.predict(input_df)[0]
        probabilities = model_pipeline.predict_proba(input_df)[0]
        
        # Decode
        predicted_category = label_encoder.inverse_transform([prediction_encoded])[0]
        confidence = float(max(probabilities))
        
        # All probabilities
        all_probs = {
            label_encoder.inverse_transform([i])[0]: float(prob) 
            for i, prob in enumerate(probabilities)
        }
        
        # Log prediction (monitoring)
        from src.monitoring.monitor import log_prediction
        log_prediction(data, predicted_category, confidence)
        
        return PredictionOutput(
            transaction_id=transaction.transaction_id,
            predicted_category=predicted_category,
            confidence=confidence,
            all_probabilities=all_probs,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
