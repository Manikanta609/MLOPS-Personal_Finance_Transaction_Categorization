import pandas as pd
import numpy as np
import yaml
import joblib
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train_model():
    config = load_config()
    data_path = config["paths"]["data_processed"]
    model_path = config["paths"]["model_path"]
    mlflow_tracking_uri = config["paths"].get("mlflow_tracking_uri", "./mlruns")
    
    # Load data
    print(f"Loading data from {data_path}...")
    if not os.path.exists(data_path):
        print(f"Data not found at {data_path}. Please run preprocessing first.")
        return

    df = pd.read_csv(data_path)
    
    # Get feature config
    text_feature = config["data"]["features"]["text"]
    numerical_features = config["data"]["features"]["numerical"]
    categorical_features = config["data"]["features"]["categorical"]
    target_col = config["data"]["target"]
    
    # Ensure text feature is string
    if text_feature in df.columns:
        df[text_feature] = df[text_feature].astype(str)
    else:
        print(f"Warning: Text feature '{text_feature}' not found in data.")
        return

    # Select features
    feature_cols = [text_feature] + numerical_features + categorical_features
    X = df[feature_cols]
    y = df[target_col]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=config["data"]["test_size"], 
        random_state=config["data"]["random_state"]
    )
    
    # Preprocessing Pipeline
    transformers = []
    
    if text_feature:
        transformers.append(("text", TfidfVectorizer(max_features=5000), text_feature))
        
    if categorical_features:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features))
        
    if numerical_features:
        transformers.append(("num", StandardScaler(), numerical_features))
    
    preprocessor = ColumnTransformer(transformers=transformers)
    
    # Model
    model_type = config["model"]["type"]
    params = config["model"]["params"]
    
    if model_type == "logistic_regression":
        clf = LogisticRegression(**params)
    else:
        clf = LogisticRegression()
        
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf)
    ])
    
    # MLflow tracking
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("transaction_categorization")
    
    print("Starting training...")
    with mlflow.start_run():
        # Log params
        mlflow.log_params(params)
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("features", feature_cols)
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Evaluate
        y_pred = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Accuracy: {accuracy}")
        mlflow.log_metric("accuracy", accuracy)
        
        # Log model
        mlflow.sklearn.log_model(pipeline, "model")
        
        # Save locally
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(pipeline, model_path)
        print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_model()
