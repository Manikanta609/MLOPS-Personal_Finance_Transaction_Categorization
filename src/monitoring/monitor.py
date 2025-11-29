import csv
import os
from datetime import datetime

LOG_FILE = "logs/predictions.csv"

def log_prediction(transaction, prediction, confidence):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    
    file_exists = os.path.isfile(LOG_FILE)
    
    with open(LOG_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "transaction_id", "amount", "category", "confidence"])
            
        writer.writerow([
            datetime.now().isoformat(),
            transaction.get("transaction_id", "N/A"),
            transaction.get("amount", 0),
            prediction,
            confidence
        ])
