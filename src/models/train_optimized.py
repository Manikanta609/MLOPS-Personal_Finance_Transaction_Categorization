import pandas as pd
import numpy as np
import yaml
import joblib
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train_high_accuracy_model():
    config = load_config()
    mlflow_tracking_uri = config["paths"].get("mlflow_tracking_uri", "./mlruns")
    
    # Use realistic dataset
    data_path = "data/processed/Personal_Finance_Dataset_Realistic.csv"
    
    print(f"Loading realistic data from {data_path}...")
    if not os.path.exists(data_path):
        print(f"Data not found. Please run generate_realistic_data.py first")
        return

    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} transactions")
    
    # Feature Engineering
    df['Date'] = pd.to_datetime(df['Date'])
    df['month'] = df['Date'].dt.month
    df['day_of_month'] = df['Date'].dt.day
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['quarter'] = df['Date'].dt.quarter
    
    # Amount-based features
    df['amount_log'] = np.log1p(df['Amount'])
    df['is_large_transaction'] = (df['Amount'] > df['Amount'].quantile(0.75)).astype(int)
    
    # Text feature
    df['Transaction Description'] = df['Transaction Description'].astype(str)
    
    # Features
    text_feature = 'Transaction Description'
    categorical_features = ['Type']
    numerical_features = ['Amount', 'amount_log', 'month', 'day_of_month', 
                          'day_of_week', 'is_weekend', 'quarter', 'is_large_transaction']
    
    X = df[[text_feature] + categorical_features + numerical_features]
    y = df['Category']
    
    print(f"\nTarget distribution:")
    print(y.value_counts())
    
    # Encode labels for XGBoost (handle special characters)
    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, 
        test_size=0.2, 
        random_state=42,
        stratify=y_encoded
    )
    
    print(f"\nTraining set: {len(X_train)}, Test set: {len(X_test)}")
    
    # Advanced preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(
                max_features=500,
                ngram_range=(1, 3),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True
            ), text_feature),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numerical_features)
        ]
    )
    
    # Try XGBoost for best performance
    print("\n" + "="*60)
    print("Training XGBoost Classifier...")
    print("="*60)
    
    clf = XGBClassifier(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss'
    )
    
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf)
    ])
    
    # MLflow tracking
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("transaction_categorization_optimized")
    
    with mlflow.start_run():
        # Log params
        mlflow.log_param("model_type", "XGBoost")
        mlflow.log_param("n_estimators", 200)
        mlflow.log_param("max_depth", 8)
        mlflow.log_param("dataset", "realistic")
        mlflow.log_param("text_features", "TF-IDF (1-3 grams, 500 features)")
        
        # Train
        print("\nTraining model...")
        pipeline.fit(X_train, y_train)
        
        # Evaluate on training set
        y_train_pred = pipeline.predict(X_train)
        y_train_decoded = label_encoder.inverse_transform(y_train_pred)
        y_train_actual = label_encoder.inverse_transform(y_train)
        train_accuracy = accuracy_score(y_train_actual, y_train_decoded)
        
        # Evaluate on test set
        y_pred = pipeline.predict(X_test)
        y_pred_decoded = label_encoder.inverse_transform(y_pred)
        y_test_actual = label_encoder.inverse_transform(y_test)
        test_accuracy = accuracy_score(y_test_actual, y_pred_decoded)
        
        print(f"\n{'='*60}")
        print(f"Training Accuracy: {train_accuracy:.2%}")
        print(f"Test Accuracy: {test_accuracy:.2%}")
        print(f"{'='*60}\n")
        
        # Detailed metrics
        print("Classification Report (Test Set):")
        print(classification_report(y_test_actual, y_pred_decoded, zero_division=0))
        
        # Log metrics
        mlflow.log_metric("train_accuracy", train_accuracy)
        mlflow.log_metric("test_accuracy", test_accuracy)
        mlflow.sklearn.log_model(pipeline, "model")
        
        # Save model with label encoder
        model_path = "models/model_optimized.joblib"
        encoder_path = "models/label_encoder.joblib"
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(pipeline, model_path)
        joblib.dump(label_encoder, encoder_path)
        print(f"\nModel saved to {model_path}")
        print(f"Label encoder saved to {encoder_path}")
        
        # Save some predictions for inspection
        sample_indices = list(range(min(10, len(X_test))))
        sample_df = X_test.iloc[sample_indices].copy()
        sample_df['True_Category'] = y_test_actual[sample_indices]
        sample_df['Predicted_Category'] = y_pred_decoded[sample_indices]
        print("\n" + "="*60)
        print("Sample Predictions:")
        print("="*60)
        print(sample_df[['Transaction Description', 'True_Category', 'Predicted_Category']].to_string())
        
        return test_accuracy

if __name__ == "__main__":
    accuracy = train_high_accuracy_model()
    print(f"\n{'='*60}")
    print(f"FINAL TEST ACCURACY: {accuracy:.2%}")
    print(f"{'='*60}")
