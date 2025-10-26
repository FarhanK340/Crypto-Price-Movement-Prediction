import argparse
import os
import logging
from datetime import datetime
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')


def download_symbol(symbol: str = "ETH-USD", period: str = "2y", interval: str = "1h",
                    outpath: str = "data/raw/eth_hourly.csv", force: bool = False):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)

    if os.path.exists(outpath) and not force:
        logging.info(f"File already exists at {outpath}. Use --force to re-download.")
        return outpath

    logging.info(f"Downloading {symbol} period={period} interval={interval}")
    df = yf.download(symbol, period=period, interval=interval, progress=False)

    if df.empty:
        raise RuntimeError("Downloaded dataframe is empty. Check symbol/period/interval.")

    # Ensure columns are standard and clean
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()

    # Ensure index is timezone-aware and named "Datetime"
    df.index = pd.to_datetime(df.index)
    df.index.name = 'Datetime'

    # Reset index to make Datetime a column
    df = df.reset_index()

    # Save clean CSV 
    df.to_csv(outpath, index=False, float_format='%.6f')

    df = pd.read_csv(outpath, skiprows=[1])
    df.to_csv(outpath, index=False)

    
    logging.info(f"Saved clean data to {outpath} with {len(df)} rows.")
    return outpath


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Download OHLCV data (yfinance)')
    p.add_argument('--symbol', type=str, default='ETH-USD')
    p.add_argument('--period', type=str, default='2y')
    p.add_argument('--interval', type=str, default='1h')
    p.add_argument('--out', type=str, default='data/raw/eth_hourly.csv')
    p.add_argument('--force', action='store_true')

    args = p.parse_args()
    download_symbol(symbol=args.symbol, period=args.period,
                    interval=args.interval, outpath=args.out, force=args.force)
