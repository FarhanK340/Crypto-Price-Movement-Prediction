"""
Model evaluation and visualization for ETH price prediction.
Generates feature importance plots, regression diagnostics,
and classification metrics visualizations.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    root_mean_squared_error,
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import StandardScaler


def load_artifacts(model_dir, split_dir):
    """Load trained models, scaler, and datasets."""
    reg_model = joblib.load(os.path.join(model_dir, "reg_model.pkl"))
    clf_model = joblib.load(os.path.join(model_dir, "clf_model.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))

    test = pd.read_csv(os.path.join(split_dir, "test.csv"), index_col="Datetime", parse_dates=True)

    X_test = test.drop(columns=["log_return", "Close", "Open", "High", "Low"], errors="ignore")
    y_test_reg = test["log_return"]
    y_test_clf = (y_test_reg > 0).astype(int)

    X_test = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )

    return reg_model, clf_model, X_test, y_test_reg, y_test_clf


def plot_feature_importance(model, feature_names, title, save_path):
    """Plot LightGBM feature importance."""
    importance = model.feature_importances_
    imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importance})
    imp_df.sort_values(by="Importance", ascending=False, inplace=True)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=imp_df.head(15), x="Importance", y="Feature", palette="viridis")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[+] Saved feature importance → {save_path}")


def plot_regression_diagnostics(y_true, y_pred, save_path):
    """Plot true vs predicted regression values."""
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.xlabel("True Log Returns")
    plt.ylabel("Predicted Log Returns")
    plt.title("Regression: True vs Predicted")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[+] Saved regression diagnostics → {save_path}")


def plot_confusion(y_true, y_pred, save_path):
    """Plot confusion matrix for classification."""
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.title("Classification Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[+] Saved confusion matrix → {save_path}")


def main(model_dir="models", split_dir="data/processed/splits", results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)

    reg_model, clf_model, X_test, y_test_reg, y_test_clf = load_artifacts(model_dir, split_dir)

    # === Regression Evaluation ===
    y_pred_reg = reg_model.predict(X_test)
    rmse = root_mean_squared_error(y_test_reg, y_pred_reg)
    plot_regression_diagnostics(y_test_reg, y_pred_reg, os.path.join(results_dir, "regression_diagnostics.png"))

    # === Classification Evaluation ===
    y_pred_prob = clf_model.predict_proba(X_test)[:, 1]
    y_pred_clf = (y_pred_prob > 0.5).astype(int)
    acc = accuracy_score(y_test_clf, y_pred_clf)
    auc = roc_auc_score(y_test_clf, y_pred_prob)
    plot_confusion(y_test_clf, y_pred_clf, os.path.join(results_dir, "confusion_matrix.png"))

    # === Feature Importance ===
    plot_feature_importance(reg_model, X_test.columns, "Regression Feature Importance", os.path.join(results_dir, "reg_feature_importance.png"))
    plot_feature_importance(clf_model, X_test.columns, "Classification Feature Importance", os.path.join(results_dir, "clf_feature_importance.png"))

    print("\n📊 Model Evaluation Summary")
    print(f"[REG] RMSE: {rmse:.6f}")
    print(f"[CLS] Accuracy: {acc:.4f}, AUC: {auc:.4f}")
    print(f"[+] Results saved in '{results_dir}' directory")


if __name__ == "__main__":
    main()
