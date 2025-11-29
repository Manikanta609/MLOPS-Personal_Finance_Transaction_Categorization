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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train_improved_model():
    config = load_config()
    data_path = config["paths"]["data_processed"]
    model_path = config["paths"]["model_path"]
    mlflow_tracking_uri = config["paths"].get("mlflow_tracking_uri", "./mlruns")
    
    print(f"Loading data from {data_path}...")
    if not os.path.exists(data_path):
        print(f"Data not found at {data_path}")
        return

    df = pd.read_csv(data_path)
    
    # Feature Engineering
    df['Date'] = pd.to_datetime(df['Date'])
    df['month'] = df['Date'].dt.month
    df['day_of_month'] = df['Date'].dt.day
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Text feature
    df['Transaction Description'] = df['Transaction Description'].astype(str)
    
    # Features
    text_feature = 'Transaction Description'
    categorical_features = ['Type']
    numerical_features = ['Amount', 'month', 'day_of_month', 'day_of_week', 'is_weekend']
    
    X = df[[text_feature] + categorical_features + numerical_features]
    y = df['Category']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42,
        stratify=y  # Ensure balanced split
    )
    
    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=100, ngram_range=(1, 2)), text_feature),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numerical_features)
        ]
    )
    
    # Use Random Forest instead of Logistic Regression
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf)
    ])
    
    # MLflow tracking
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("transaction_categorization_improved")
    
    print("Starting training with improved features...")
    with mlflow.start_run():
        # Log params
        mlflow.log_param("model_type", "RandomForest")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("features", text_feature + " + " + str(categorical_features + numerical_features))
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Evaluate
        y_pred = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n{'='*50}")
        print(f"Accuracy: {accuracy:.2%}")
        print(f"{'='*50}\n")
        
        # Detailed metrics
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        
        mlflow.log_metric("accuracy", accuracy)
        mlflow.sklearn.log_model(pipeline, "model")
        
        # Save locally
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        model_path_improved = model_path.replace('.joblib', '_improved.joblib')
        joblib.dump(pipeline, model_path_improved)
        print(f"\nModel saved to {model_path_improved}")

if __name__ == "__main__":
    train_improved_model()
