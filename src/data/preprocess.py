import pandas as pd
import numpy as np
import yaml
import os

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def preprocess_data():
    config = load_config()
    input_path = config["paths"]["data_raw"]
    output_path = config["paths"]["data_processed"]
    
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # 1. Handle missing values
    # For this synthetic data, we might not have missing values, but let's be safe
    df = df.dropna(subset=["merchant", "description", "amount", "category"])
    df["city"] = df["city"].fillna("Unknown")
    
    # 2. Date features
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].apply(lambda x: 1 if x >= 5 else 0)
    
    # 3. Combine text features
    df["text_combined"] = df["merchant"].astype(str) + " " + df["description"].astype(str)
    
    # 4. Save processed data
    # We keep the target 'category' and other columns for the training pipeline
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")
    print(f"Shape: {df.shape}")

if __name__ == "__main__":
    preprocess_data()
