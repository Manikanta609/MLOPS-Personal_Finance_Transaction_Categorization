import joblib
import pandas as pd
import yaml
import os

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

class TransactionClassifier:
    def __init__(self, config_path="configs/config.yaml"):
        self.config = load_config(config_path)
        self.model_path = self.config["paths"]["model_path"]
        self.model = None
        self._load_model()

    def _load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}. Please train the model first.")
        self.model = joblib.load(self.model_path)

    def predict(self, transactions):
        """
        Predict category for a list of transactions.
        transactions: list of dicts or pd.DataFrame
        """
        if isinstance(transactions, list):
            df = pd.DataFrame(transactions)
        else:
            df = transactions.copy()
            
        # Get feature config
        text_feature = self.config["data"]["features"]["text"]
        numerical_features = self.config["data"]["features"]["numerical"]
        categorical_features = self.config["data"]["features"]["categorical"]
        
        # Ensure columns exist
        # If input is from API, it might have different keys. 
        # We assume input keys match config feature names for simplicity, 
        # or we map them if we know the mapping.
        # For now, let's assume the input dictionary keys match the config.
        
        if text_feature not in df.columns:
            # Fallback: try to construct it if we have 'merchant' and 'description'
            if "merchant" in df.columns and "description" in df.columns:
                 df[text_feature] = df["merchant"].astype(str) + " " + df["description"].astype(str)
            elif "description" in df.columns:
                 df[text_feature] = df["description"]
            else:
                 # If missing, fill with empty string
                 df[text_feature] = ""
        
        # Ensure numerical columns
        for col in numerical_features:
            if col not in df.columns:
                df[col] = 0.0
                
        # Ensure categorical columns
        for col in categorical_features:
            if col not in df.columns:
                df[col] = "Unknown"
        
        predictions = self.model.predict(df)
        probabilities = self.model.predict_proba(df)
        
        results = []
        for i, pred in enumerate(predictions):
            results.append({
                "category": pred,
                "confidence": float(max(probabilities[i]))
            })
            
        return results

if __name__ == "__main__":
    # Test
    try:
        classifier = TransactionClassifier()
        sample = [{
            "Transaction Description": "Starbucks Coffee",
            "Amount": 5.50
        }]
        print(classifier.predict(sample))
    except Exception as e:
        print(f"Error: {e}")
