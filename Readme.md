# ETH-Predictor

## Project Overview

This project builds a machine learning–based predictive trading pipeline for Ethereum (ETH-USD).
It predicts short-term ETH price movement using engineered time-series features, with a focus on regression (log returns) and classification (up/down movement) tasks.

## Project Structure

```bash
ETH-Predictor/
│
├── data/
│   ├── raw/                # Raw ETH data from Yahoo Finance
│   ├── processed/          # Feature-engineered dataset
│   └── processed/splits/   # Train/test split CSVs
│
├── models/                 # Saved models (.pkl)
│
├── reports/
│   ├── figures/            # Equity curves, plots, trade logs
│   └── predictions/        # Latest prediction outputs
│
├── src/
│   ├── data_prep.py        # Fetch + preprocess data
│   ├── features.py         # Feature engineering
│   ├── model_train.py      # Train regression + classification models
│   ├── inference.py        # Predict latest prices or new data
│   └── backtest.py         # Backtest simulation and metrics
│
└── README.md               # This file
```

## Setup Instructions

### Easy Way

Run the full crypto price prediction pipeline (data → EDA → features → split → train → backtest)

```bash
bash run_pipeline.sh  # on bash/macOS/WSL 

./run_pipeline.ps1    # on Powershell
```

Incase powershell's exeuction policy blocks the script from running, run the following command:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Long Way

Manually run all the scripts

1. Create environment

```bash
git clone https://github.com/FarhanK340/Crypto-Price-Movement-Prediction.git
cd Crypto-Price-Movement-Prediction
python -m venv venv
source venv/bin/activate            # on macos
venv\Scripts\activate               # on windows 
pip install -r requirements.txt
```

## Step-by-Step Workflow

1. Fetch & Prepare Data

   Downloads ETH-USD price data and creates processed dataset.

```bash
python src/download_data.py --symbol ETH-USD --period 2y --interval 1h --out data/raw/eth_hourly.csv --force
python src/eda.py --input data/raw/eth_hourly.csv --outdir reports/figures
python src/features.py --input data/raw/eth_hourly.csv --output data/processed/features.csv
python src/split.py --input data/processed/features.csv --outdir data/processed/splits
```

   → Generates: data/raw/eth_usd.csv, data/processed/features.csv, and data/processed/splits/

1. Train Models

   Trains two models — a regressor for return magnitude and a classifier for direction.

```bash
python src/model_train.py --split_dir data/processed/splits --model_dir models
```

   → Saves reg_model.pkl, clf_model.pkl, and scaler.pkl in models/.

1. Inference

   Runs prediction on the last N time steps or any input CSV.

```bash
python src/inference.py --features data/processed/features.csv --model_dir models --n 5 --save reports/predictions/latest_preds.csv
```

   Output example:

 ```bash
                         pred_return  pred_prob_up  pred_up_flag
 datetime
 2025-10-25 00:00:00     0.00073         0.68             1
 2025-10-26 00:00:00    -0.00042         0.43             0
 ```

1. Backtesting

    Simulates a trading strategy using predictions and computes performance metrics.

```bash
python src/backtest.py --test_csv data/processed/splits/test.csv --model_dir models --outdir reports/figures --fee 0.001 --threshold 0.55
```

   Outputs:

- reports/figures/equity_curve.png – portfolio growth over time

- reports/figures/trades.csv – list of executed trades

- reports/figures/equity_series.csv – daily equity

### Author

Farhan Kashif