"""
Feature engineering for ETH price prediction project.
Creates domain-informed features: moving averages, RSI, Bollinger Bands,
lag returns, volume z-scores, and time-based features.
"""

import argparse
import os
import pandas as pd
import numpy as np


def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute basic technical indicators."""

    df = df.copy()
    # --- Moving averages ---
    df["sma_10"] = df["Close"].rolling(10).mean()
    df["sma_50"] = df["Close"].rolling(50).mean()
    df["ema_10"] = df["Close"].ewm(span=10, adjust=False).mean()

    # --- RSI (Relative Strength Index) ---
    delta = df["Close"].diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    roll_up = pd.Series(gain).rolling(14).mean()
    roll_down = pd.Series(loss).rolling(14).mean()
    rs = roll_up / (roll_down + 1e-10)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # --- Bollinger Bands (20h) ---
    rolling_mean = df["Close"].rolling(window=20).mean()
    rolling_std = df["Close"].rolling(window=20).std()
    df["boll_upper"] = rolling_mean + (rolling_std * 2)
    df["boll_lower"] = rolling_mean - (rolling_std * 2)

    # --- Lagged log returns (1–6h) ---
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    for lag in range(1, 7):
        df[f"lag_{lag}"] = df["log_return"].shift(lag)

    # --- Volume Z-score (normalized activity) ---
    df["vol_zscore"] = (df["Volume"] - df["Volume"].rolling(24).mean()) / (
        df["Volume"].rolling(24).std() + 1e-10
    )

    # --- Time features ---
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df = pd.get_dummies(df, columns=["hour", "dayofweek"], drop_first=True)

    # Drop NaNs from rolling windows
    df.dropna(subset=["log_return"], inplace=True)

    # Then forward-fill remaining NaNs (esp. indicators)
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    return df


def main(input_path: str, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(input_path, index_col="Datetime", parse_dates=True)
    feat_df = compute_technical_features(df)
    feat_df.to_csv(output_path)
    print(f"[+] Feature dataset saved to {output_path}")
    print(f"Shape: {feat_df.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate features for ETH data")
    parser.add_argument("--input", type=str, default="data/raw/eth_hourly.csv")
    parser.add_argument("--output", type=str, default="data/processed/features.csv")
    args = parser.parse_args()
    main(args.input, args.output)
