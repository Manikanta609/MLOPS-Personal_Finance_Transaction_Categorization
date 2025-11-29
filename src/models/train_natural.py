import pandas as pd
import numpy as np
import yaml
import joblib
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train_natural_model():
    config = load_config()
    mlflow_tracking_uri = config["paths"].get("mlflow_tracking_uri", "./mlruns")
    
    # Use natural dataset
    data_path = "data/processed/Personal_Finance_Dataset_Natural.csv"
    
    print(f"Loading natural data from {data_path}...")
    if not os.path.exists(data_path):
        print(f"Data not found. Please run generate_natural_data.py first")
        return

    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} transactions with natural ambiguity")
    
    # Basic feature engineering (not over-engineered)
    df['Date'] = pd.to_datetime(df['Date'])
    df['month'] = df['Date'].dt.month
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Text feature
    df['Transaction Description'] = df['Transaction Description'].astype(str)
    
    # Features - simpler feature set for more realistic accuracy
    text_feature = 'Transaction Description'
    categorical_features = ['Type']
    numerical_features = ['Amount', 'month', 'day_of_week', 'is_weekend']
    
    X = df[[text_feature] + categorical_features + numerical_features]
    y = df['Category']
    
    print(f"\nTarget distribution:")
    print(y.value_counts())
    
    # Encode labels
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
    
    # Moderate preprocessing (not too aggressive)
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(
                max_features=200,  # Reduced from 500
                ngram_range=(1, 2),  # Reduced from (1,3)
                min_df=2,
                max_df=0.90
            ), text_feature),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numerical_features)
        ]
    )
    
    # Use Random Forest with moderate complexity
    print("\n" + "="*60)
    print("Training Random Forest Classifier (Natural Dataset)...")
    print("="*60)
    
    clf = RandomForestClassifier(
        n_estimators=100,  # Moderate ensemble
        max_depth=10,      # Limited depth
        min_samples_split=10,  # Prevent overfitting
        min_samples_leaf=5,
        random_state=42
    )
    
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf)
    ])
    
    # MLflow tracking
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("transaction_categorization_natural")
    
    with mlflow.start_run():
        # Log params
        mlflow.log_param("model_type", "RandomForest")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("max_depth", 10)
        mlflow.log_param("dataset", "natural_with_noise")
        mlflow.log_param("label_noise", "~15%")
        mlflow.log_param("text_features", "TF-IDF (1-2 grams, 200 features)")
        
        # Train
        print("\nTraining model...")
        pipeline.fit(X_train, y_train)
        
        # Evaluate
        y_train_pred = pipeline.predict(X_train)
        y_train_decoded = label_encoder.inverse_transform(y_train_pred)
        y_train_actual = label_encoder.inverse_transform(y_train)
        train_accuracy = accuracy_score(y_train_actual, y_train_decoded)
        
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
        report = classification_report(y_test_actual, y_pred_decoded, zero_division=0)
        print(report)
        
        # Log metrics
        mlflow.log_metric("train_accuracy", train_accuracy)
        mlflow.log_metric("test_accuracy", test_accuracy)
        mlflow.sklearn.log_model(pipeline, "model")
        
        # Save model
        model_path = "models/model_natural.joblib"
        encoder_path = "models/label_encoder_natural.joblib"
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(pipeline, model_path)
        joblib.dump(label_encoder, encoder_path)
        print(f"\nModel saved to {model_path}")
        print(f"Label encoder saved to {encoder_path}")
        
        # Sample predictions
        sample_indices = list(range(min(15, len(X_test))))
        sample_df = X_test.iloc[sample_indices].copy()
        sample_df['True_Category'] = y_test_actual[sample_indices]
        sample_df['Predicted_Category'] = y_pred_decoded[sample_indices]
        sample_df['Correct'] = sample_df['True_Category'] == sample_df['Predicted_Category']
        
        print("\n" + "="*60)
        print("Sample Predictions:")
        print("="*60)
        print(sample_df[['Transaction Description', 'True_Category', 'Predicted_Category', 'Correct']].to_string(index=False))
        
        # Show confusion examples
        incorrect = sample_df[sample_df['Correct'] == False]
        if len(incorrect) > 0:
            print("\n" + "="*60)
            print("Examples of Misclassifications (Natural Ambiguity):")
            print("="*60)
            print(incorrect[['Transaction Description', 'True_Category', 'Predicted_Category']].to_string(index=False))
        
        return test_accuracy

if __name__ == "__main__":
    accuracy = train_natural_model()
    print(f"\n{'='*60}")
    print(f"FINAL TEST ACCURACY: {accuracy:.2%}")
    print(f"Target: ~80% (Natural, Realistic)")
    print(f"{'='*60}")
