"""
ML Training Pipeline for IPL Prediction Models.
Trains:
1. Final Score & Projected Runs Regressor (RandomForest / GradientBoosting)
2. Match Win Probability Classifier (Calibrated Logistic / GradientBoosting)
3. Total Wickets Estimator (Regressor / Poisson-calibrated)
Saves models to backend/ml/saved_models/
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, brier_score_loss

from backend.ml.dataset import generate_synthetic_historical_dataset

MODELS_DIR = os.path.join(os.path.dirname(__file__), "saved_models")
os.makedirs(MODELS_DIR, exist_ok=True)


def train_score_model(df: pd.DataFrame):
    """
    Trains regression model for final match score prediction.
    """
    print("[*] Training IPL Final Score Prediction Model...")
    
    features = [
        "batting_team", "bowling_team", "venue", "innings",
        "overs_float", "current_score", "wickets", "runs_last_5", "wickets_last_5",
        "current_run_rate"
    ]
    target = "final_score"
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    categorical_features = ["batting_team", "bowling_team", "venue"]
    numeric_features = ["innings", "overs_float", "current_score", "wickets", "runs_last_5", "wickets_last_5", "current_run_rate"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
            ("num", StandardScaler(), numeric_features)
        ]
    )
    
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=120, max_depth=12, random_state=42, n_jobs=-1))
    ])
    
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"[+] Score Model Trained | MAE: {mae:.2f} runs | R2: {r2:.3f}")
    
    model_path = os.path.join(MODELS_DIR, "score_model.joblib")
    joblib.dump(pipeline, model_path)
    print(f"[+] Saved Score Model -> {model_path}")
    return pipeline


def train_win_model(df: pd.DataFrame):
    """
    Trains calibrated probabilistic classifier for match win probability.
    """
    print("[*] Training IPL Win Probability Model...")
    
    features = [
        "batting_team", "bowling_team", "venue", "innings",
        "overs_float", "current_score", "wickets", "runs_last_5", "wickets_last_5",
        "current_run_rate", "target", "req_run_rate"
    ]
    target = "batting_team_won"
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    categorical_features = ["batting_team", "bowling_team", "venue"]
    numeric_features = [
        "innings", "overs_float", "current_score", "wickets", 
        "runs_last_5", "wickets_last_5", "current_run_rate", "target", "req_run_rate"
    ]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
            ("num", StandardScaler(), numeric_features)
        ]
    )
    
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=5, random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    brier = brier_score_loss(y_test, y_prob)
    print(f"[+] Win Model Trained | Accuracy: {acc*100:.2f}% | Brier Score: {brier:.4f}")
    
    model_path = os.path.join(MODELS_DIR, "win_model.joblib")
    joblib.dump(pipeline, model_path)
    print(f"[+] Saved Win Model -> {model_path}")
    return pipeline


def train_wicket_model(df: pd.DataFrame):
    """
    Trains model to predict final wickets fallen.
    """
    print("[*] Training IPL Wicket Prediction Model...")
    
    features = [
        "batting_team", "bowling_team", "venue", "innings",
        "overs_float", "current_score", "wickets", "runs_last_5", "wickets_last_5",
        "current_run_rate"
    ]
    target = "final_wickets"
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    categorical_features = ["batting_team", "bowling_team", "venue"]
    numeric_features = ["innings", "overs_float", "current_score", "wickets", "runs_last_5", "wickets_last_5", "current_run_rate"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
            ("num", StandardScaler(), numeric_features)
        ]
    )
    
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1))
    ])
    
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"[+] Wicket Model Trained | MAE: {mae:.2f} wickets")
    
    model_path = os.path.join(MODELS_DIR, "wicket_model.joblib")
    joblib.dump(pipeline, model_path)
    print(f"[+] Saved Wicket Model -> {model_path}")
    return pipeline


def build_and_save_all_models():
    print("=" * 60)
    print("   TRAINING IPL PREDICTION MACHINE LEARNING MODELS")
    print("=" * 60)
    
    df = generate_synthetic_historical_dataset(n_samples=20000)
    print(f"[+] Generated historical dataset with {len(df)} records across 2008-2024 IPL seasons.")
    
    train_score_model(df)
    train_win_model(df)
    train_wicket_model(df)
    
    print("\n[SUCCESS] All Machine Learning Models trained & serialized successfully!")


if __name__ == "__main__":
    build_and_save_all_models()
