import argparse
import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pandas.plotting import autocorrelation_plot

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

def compute_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
    # simple lags (for quick inspection)
    for lag in [1,2,3,6,12,24]:
        df[f'lag_{lag}'] = df['log_return'].shift(lag)
        df['rolling_mean_24h'] = df['log_return'].rolling(24).mean()
        df['rolling_vol_24h'] = df['log_return'].rolling(24).std()
        df['hour'] = df.index.hour
        df['dayofweek'] = df.index.dayofweek
    return df

def save_plot(fig, outpath):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath, bbox_inches='tight', dpi=150)
    plt.close(fig)


def run_eda(input_csv: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    logging.info(f"Loading {input_csv}")
    df = pd.read_csv(input_csv, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index)


    df = df[['Close','Open','High','Low','Volume']]
    df = compute_basic_features(df)
    df_clean = df.dropna()

    # Summary stats
    summary = df_clean['log_return'].describe().to_frame().T
    summary['skew'] = df_clean['log_return'].skew()
    summary['kurtosis'] = df_clean['log_return'].kurtosis()
    summary.to_csv(os.path.join(outdir, 'eda_summary.csv'))
    logging.info("Saved EDA summary stats")

    # Top moves
    top_moves = df_clean['log_return'].abs().sort_values(ascending=False).head(10)
    top_moves.to_csv(os.path.join(outdir, 'top_10_moves.csv'))

    # Plots
    # 1) Price series
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(df['Close'])
    ax.set_title('ETH Close Price')
    ax.set_ylabel('USD')
    save_plot(fig, os.path.join(outdir, 'price.png'))

    # 2) Log returns time series
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(df_clean['log_return'])
    ax.set_title('ETH Hourly Log Returns')
    save_plot(fig, os.path.join(outdir, 'log_returns.png'))

    # 3) Histogram of returns
    fig, ax = plt.subplots(figsize=(6,4))
    sns.histplot(df_clean['log_return'], bins=200, kde=True, ax=ax)
    ax.set_title('Distribution of Log Returns')
    save_plot(fig, os.path.join(outdir, 'returns_hist.png'))

    # 4) Rolling volatility
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(df_clean['rolling_vol_24h'])
    ax.set_title('24h Rolling Volatility (std of log returns)')
    save_plot(fig, os.path.join(outdir, 'rolling_vol.png'))

    # 5) Autocorrelation of returns
    fig = plt.figure(figsize=(6,4))
    autocorrelation_plot(df_clean['log_return'])
    plt.title('Autocorrelation of Log Returns')
    save_plot(fig, os.path.join(outdir, 'autocorr.png'))

    logging.info(f"Saved figures to {outdir}")

    # Print a short console summary
    print('\n--- EDA SUMMARY ---')
    print(summary.T)
    print('\nTop 10 absolute-return hours:')
    print(top_moves)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Simple EDA for ETH hourly data')
    p.add_argument('--input', type=str, default='data/raw/eth_hourly.csv')
    p.add_argument('--outdir', type=str, default='reports/figures')
    args = p.parse_args()
    run_eda(args.input, args.outdir)