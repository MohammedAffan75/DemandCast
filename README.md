# DemandCast

DemandCast is a small retail-demand forecasting project built around the
[M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
competition data. It compares straightforward and machine-learning forecasts
using time-based backtesting, then estimates the impact of those forecasts on a
weekly replenishment policy.

## What it does

- Loads M5 sales, calendar, and price data for a selected store.
- Uses the top `n` items by total sales over the selected history.
- Builds direct 28-day-ahead features, including lagged demand, rolling demand
  statistics, relative prices, calendar/event indicators, and item categories.
- Compares:
  - **Seasonal Naive**: repeats the previous week's demand pattern.
  - **LightGBM**: a Tweedie-regression model using the engineered features.
  - **LSTM**: a PyTorch recurrent model, enabled by default and disabled with `--skip-lstm`.
- Evaluates forecasts with rolling-origin folds and reports WAPE, RMSE, and bias.
- Estimates a weekly order-up-to policy using forecast demand and residual
  uncertainty.
- Writes metrics, feature importances, and an optional forecast chart to `results/`.

The synthetic mode is only for a quick code smoke test. Its results are not
representative of the M5 dataset and must not be reported as model performance.

## Dataset overview

The [M5 Forecasting Accuracy dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
contains Walmart retail sales history for products sold in stores across
California, Texas, and Wisconsin. The data is organized hierarchically by item,
department, category, store, and state. It includes daily unit sales, a calendar
with dates and event/SNAP indicators, and weekly selling prices by item and
store.

The competition asks participants to forecast unit sales for a 28-day horizon.
DemandCast uses that horizon for its backtests. By default, it selects store
`CA_1`, the 300 highest-volume items, and the most recent 730 days available in
the selected sales file. These can be changed with `--store`, `--n-items`, and
`--n-days`.

The dataset is not included in this repository. Download it from Kaggle after
accepting the competition rules, or use KaggleHub's local cache; the downloaded
files and generated results are excluded from Git.

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer
- Internet access for KaggleHub downloads
- Kaggle account with access to the M5 competition

Python dependencies are listed in [`requirements.txt`](requirements.txt).

## Setup (Windows PowerShell)

Run these commands from the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, either allow activation for the
current terminal with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
or call the environment's Python directly as
`.venv\Scripts\python.exe`.

## Kaggle access and data

Before downloading, sign in to Kaggle and accept the competition rules on the
M5 competition page. Configure KaggleHub authentication using a Kaggle API token
or another [supported KaggleHub authentication method](https://github.com/Kaggle/kagglehub#authentication).
Do not commit API tokens or credential files.

Download the competition files and start a run:

```powershell
python demandcast.py --download-data
```

KaggleHub downloads the files to its local cache and prints the resulting path.
The script uses that path directly; the dataset is not copied into the project.

To use files downloaded or extracted yourself instead:

```powershell
python demandcast.py --data-dir .\data\m5
```

The data directory must contain `calendar.csv`, `sell_prices.csv`, and either
`sales_train_evaluation.csv` or `sales_train_validation.csv`.

## Run commands

Quick smoke test (uses generated data, skips PyTorch training):

```powershell
python demandcast.py --synthetic --skip-lstm
```

Download M5 and run LightGBM plus the LSTM:

```powershell
python demandcast.py --download-data
```

Download M5 and run only the seasonal-naive and LightGBM models:

```powershell
python demandcast.py --download-data --skip-lstm
```

Common options:

```text
--store CA_1       M5 store to evaluate (default: CA_1)
--n-items 300      Number of highest-volume items (default: 300)
--n-days 730       Trailing history days used (default: 730)
--folds 3          Number of 28-day backtest folds (default: 3)
--epochs 12        LSTM training epochs per fold (default: 12)
--seed 42          Random seed (default: 42)
--out results      Output directory (default: results)
```

For example:

```powershell
python demandcast.py --download-data --store CA_1 --n-items 100 --n-days 730 --folds 2 --skip-lstm
```

## Outputs

The output directory (default: `results/`) contains:

- `per_fold_metrics.csv` — metrics for each model and backtest fold
- `summary.csv` — mean metrics across folds and WAPE improvement over the naive baseline
- `inventory_policy.csv` — final-fold stockout rate and units ordered per unit of demand
- `lightgbm_feature_importance.csv` — LightGBM feature importances for the final fold
- `forecast_vs_actual.png` — chart of actual versus forecast demand for selected items

Data and generated results are intentionally excluded from Git. Regenerate them
locally by running the script.

## GitHub contents

Commit the source code, `README.md`, `requirements.txt`, and `.gitignore`.
Do not commit downloaded Kaggle data, generated results, virtual environments,
or Kaggle credentials. The ignore rules in this repository cover these files
and directories.
