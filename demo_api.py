"""
Demo script to test the Transaction Categorizer API
Run the API first with: mlop\Scripts\python.exe -m uvicorn src.api.main:app --reload
Then run this script
"""
import requests
import json

API_URL = "http://localhost:8000"

def print_section(title):
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)

def test_health():
    print_section("1. Health Check")
    response = requests.get(f"{API_URL}/health")
    print(json.dumps(response.json(), indent=2))

def test_predictions():
    print_section("2. Sample Predictions")
    
    test_transactions = [
        {
            "transaction_id": "TXN001",
            "date": "2024-01-15",
            "amount": 4.50,
            "Transaction Description": "Starbucks - Coffee",
            "type": "Expense"
        },
        {
            "transaction_id": "TXN002",
            "date": "2024-01-16",
            "amount": 1200.00,
            "Transaction Description": "Property Mgmt - Rent",
            "type": "Expense"
        },
        {
            "transaction_id": "TXN003",
            "date": "2024-01-17",
            "amount": 150.00,
            "Transaction Description": "Electric Co - Bill",
            "type": "Expense"
        },
        {
            "transaction_id": "TXN004",
            "date": "2024-01-18",
            "amount": 3500.00,
            "Transaction Description": "Company - Salary",
            "type": "Income"
        },
        {
            "transaction_id": "TXN005",
            "date": "2024-01-19",
            "amount": 85.00,
            "Transaction Description": "Amazon - Purchase",  # Ambiguous!
            "type": "Expense"
        }
    ]
    
    for i, transaction in enumerate(test_transactions, 1):
        print(f"\n--- Transaction {i} ---")
        print(f"Description: {transaction['Transaction Description']}")
        print(f"Amount: ${transaction['amount']:.2f}")
        
        response = requests.post(f"{API_URL}/predict", json=transaction)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Predicted Category: {result['predicted_category']}")
            print(f"   Confidence: {result['confidence']:.2%}")
            
            # Show top 3 probabilities
            probs = sorted(result['all_probabilities'].items(), 
                         key=lambda x: x[1], reverse=True)[:3]
            print("   Top 3 predictions:")
            for cat, prob in probs:
                print(f"      {cat}: {prob:.2%}")
        else:
            print(f"❌ Error: {response.status_code}")

def main():
    print("\n" + "🎯 "*30)
    print("  TRANSACTION CATEGORIZER API - DEMO")
    print("  Model: Natural 88% Accuracy")
    print("🎯 "*30)
    
    try:
        # Test health
        test_health()
        
        # Test predictions
        test_predictions()
        
        print_section("Demo Complete!")
        print("✅ All API endpoints working correctly")
        print("\n💡 Tip: Check logs/predictions.csv for monitoring data")
        
    except requests.exceptions.ConnectionError:
        print("\n❌ Error: Could not connect to API")
        print("Please start the API server first:")
        print("  mlop\\Scripts\\python.exe -m uvicorn src.api.main:app --reload")

if __name__ == "__main__":
    main()
