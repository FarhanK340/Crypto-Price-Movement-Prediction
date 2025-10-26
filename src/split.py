"""
Time-aware (walk-forward) train/val/test split for ETH price dataset.
Prevents look-ahead bias by splitting sequentially.
"""

import argparse
import os
import pandas as pd


def time_based_split(df: pd.DataFrame, train_ratio=0.7, val_ratio=0.15):
    """Perform time-based split (no shuffling)."""
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    return train, val, test


def main(input_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(input_path, index_col="Datetime", parse_dates=True)

    train, val, test = time_based_split(df)

    train.to_csv(os.path.join(out_dir, "train.csv"))
    val.to_csv(os.path.join(out_dir, "val.csv"))
    test.to_csv(os.path.join(out_dir, "test.csv"))

    print(f"[+] Train/Val/Test saved under {out_dir}")
    print(f"Train: {train.shape}, Val: {val.shape}, Test: {test.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time-based data split")
    parser.add_argument("--input", type=str, default="data/processed/features.csv")
    parser.add_argument("--outdir", type=str, default="data/processed/splits")
    args = parser.parse_args()
    main(args.input, args.outdir)
