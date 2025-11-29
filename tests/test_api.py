import pytest
from fastapi.testclient import TestClient
from src.api.main import app
import os

client = TestClient(app)

def test_root_endpoint():
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "version" in data

def test_health_check():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_status" in data

def test_prediction_endpoint_with_valid_data():
    """Test prediction with valid transaction data"""
    response = client.post("/predict", json={
        "transaction_id": "TEST001",
        "date": "2024-01-15",
        "amount": 45.50,
        "Transaction Description": "Starbucks - Coffee",
        "type": "Expense"
    })
    
    # Should return 200 if model is loaded, 503 if not
    assert response.status_code in [200, 503]
    
    if response.status_code == 200:
        data = response.json()
        assert "predicted_category" in data
        assert "confidence" in data
        assert "all_probabilities" in data
        assert 0 <= data["confidence"] <= 1

def test_prediction_endpoint_missing_required_field():
    """Test prediction with missing required field"""
    response = client.post("/predict", json={
        "date": "2024-01-15",
        "amount": 45.50,
        # Missing "Transaction Description"
        "type": "Expense"
    })
    assert response.status_code == 422  # Validation error

def test_prediction_endpoint_invalid_amount():
    """Test prediction with invalid amount"""
    response = client.post("/predict", json={
        "transaction_id": "TEST002",
        "date": "2024-01-15",
        "amount": -10,  # Negative amount
        "Transaction Description": "Test",
        "type": "Expense"
    })
    assert response.status_code == 422  # Validation error
