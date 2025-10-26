"""
Train ML models for ETH price prediction (regression + classification).
Uses LightGBM for strong tabular performance.
"""

import argparse
import os
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import joblib
from tqdm import tqdm


def load_datasets(split_dir: str):
    """Load pre-split datasets."""
    train = pd.read_csv(os.path.join(split_dir, "train.csv"), index_col="Datetime", parse_dates=True)
    val = pd.read_csv(os.path.join(split_dir, "val.csv"), index_col="Datetime", parse_dates=True)
    test = pd.read_csv(os.path.join(split_dir, "test.csv"), index_col="Datetime", parse_dates=True)
    return train, val, test


def prepare_features(df: pd.DataFrame, target_col="log_return"):
    """Separate X and y; drop unneeded columns."""
    X = df.drop(columns=[target_col, "Close", "Open", "High", "Low"], errors="ignore")
    y = df[target_col]
    return X, y


def train_regression(X_train, y_train, X_val, y_val):
    """Train LightGBM regressor"""
    print("\n[TRAIN] Regression model:")
    for _ in tqdm(range(1), desc="Training Regression"):
        model = lgb.LGBMRegressor(
            n_estimators=800,
            learning_rate=0.02,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="rmse",
            early_stopping_rounds=100,
            verbose=False
        )
    return model


def train_classification(X_train, y_train, X_val, y_val):
    """Train LightGBM classifier"""
    print("\n[TRAIN] Classification model:")
    for _ in tqdm(range(1), desc="Training Classification"):
        model = lgb.LGBMClassifier(
            n_estimators=800,
            learning_rate=0.02,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="binary_logloss",
            early_stopping_rounds=100,
            verbose=False
        )
    return model


def evaluate_models(reg_model, clf_model, X_test, y_test_reg, y_test_clf):
    """Compute metrics on test set."""
    print("\n[TEST] Evaluating models...")
    for _ in tqdm(range(1), desc="Evaluating Models"):
        # Regression metrics
        y_pred_reg = reg_model.predict(X_test)
        rmse = mean_squared_error(y_test_reg, y_pred_reg, squared=False)

        # Classification metrics
        y_pred_clf_prob = clf_model.predict_proba(X_test)[:, 1]
        y_pred_clf = (y_pred_clf_prob > 0.5).astype(int)
        acc = accuracy_score(y_test_clf, y_pred_clf)
        auc = roc_auc_score(y_test_clf, y_pred_clf_prob)

    print(f"[REG] RMSE: {rmse:.6f}")
    print(f"[CLS] Accuracy: {acc:.4f}, AUC: {auc:.4f}")

    return rmse, acc, auc


def main(split_dir: str, model_dir: str):
    os.makedirs(model_dir, exist_ok=True)

    # Load data
    train, val, test = load_datasets(split_dir)

    # === Regression Task ===
    X_train, y_train_reg = prepare_features(train)
    X_val, y_val_reg = prepare_features(val)
    X_test, y_test_reg = prepare_features(test)

    # Scale features 
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    reg_model = train_regression(X_train, y_train_reg, X_val, y_val_reg)

    # === Classification Task ===
    y_train_clf = (y_train_reg > 0).astype(int)
    y_val_clf = (y_val_reg > 0).astype(int)
    y_test_clf = (y_test_reg > 0).astype(int)

    clf_model = train_classification(X_train, y_train_clf, X_val, y_val_clf)

    # Evaluate both
    evaluate_models(reg_model, clf_model, X_test, y_test_reg, y_test_clf)

    # Save models and scaler
    joblib.dump(reg_model, os.path.join(model_dir, "reg_model.pkl"))
    joblib.dump(clf_model, os.path.join(model_dir, "clf_model.pkl"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
    print(f"\n[+] Models saved to {model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ETH price models")
    parser.add_argument("--split_dir", type=str, default="data/processed/splits")
    parser.add_argument("--model_dir", type=str, default="models")
    args = parser.parse_args()
    main(args.split_dir, args.model_dir)
