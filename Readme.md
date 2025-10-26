"""
Day 1: Setup & Exploratory Data Analysis (EDA)


How to run (from repo root):
1) Create & activate venv
python -m venv venv
source venv/bin/activate # windows: venv\Scripts\activate
2) Install deps
pip install -r requirements.txt
3) Download data
python src/download_data.py --symbol ETH-USD --period 2y --interval 1h
4) Run EDA
python src/eda.py --input data/raw/eth_hourly.csv --outdir reports/figures


Outputs:
- data/raw/eth_hourly.csv
- reports/figures/price.png
- reports/figures/log_returns.png
- reports/figures/returns_hist.png
- reports/figures/rolling_vol.png
- reports/figures/autocorr.png
- Printed summary statistics to console and saved CSV: reports/figures/eda_summary.csv
"""
