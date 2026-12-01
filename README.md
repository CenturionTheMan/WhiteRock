# Introduction

The WhiteRock project is the research part of the Stone WhiteRock system.
It contains experiments with machine learning models that generate trading signals -
**BUY**, **SELL** or **HOLD** - for stocks, currency pairs and commodities.
The models developed here are meant to provide the signals displayed in the
[WhiteRockApp](https://github.com/CenturionTheMan/WhiteRockApp) web application.

The project was created as part of a university project exploring data analysis
and signal processing in financial contexts.
It is intended strictly for educational and research purposes
and **does not constitute financial advice** of any kind.

The experiments cover the following groups of instruments:

- Polish stocks from the Warsaw Stock Exchange (e.g. CD Projekt, ORLEN, KGHM)
- US stocks and the S&P 500 ETF (e.g. Apple, Microsoft, NVIDIA, SPY)
- currency pairs (e.g. EUR/USD, GBP/JPY, USD/CAD)
- commodities (e.g. gold, silver, crude oil, wheat)

Market data is downloaded from Yahoo Finance using the [yfinance](https://github.com/ranaroussi/yfinance) library.

For every instrument, the models are given a set of technical indicators
(such as RSI, MACD, ATR, Bollinger Bands, ADX or moving averages)
and learn to predict the direction of the price over the next few days.
The following models are compared:

- Random Forest
- Gradient Boosting
- Neural Network (MLP)
- XGBoost (if installed)
- LSTM network (early experiments on hourly data)

All strategies are evaluated with **walk-forward validation** - the model is trained on a window of past data,
tested on the following months and then moved forward in time.
The results are compared with a simple buy-and-hold strategy,
taking into account transaction costs, stop-loss and take-profit levels.

# Project structure

```
WhiteRock/
├── test.py                     # Stocks: ML trade filter with stop-loss / take-profit
├── forex_ml.py                 # Currency pairs: comparison of models on daily data
├── forex_ml_m15.py             # Currency pairs: comparison of models on 15-minute data
├── commodities_ml.py           # Commodities: comparison of models on daily data
├── forex_signal_pipeline.py    # Trains final forex models and generates current signals
├── saved_models/               # Trained forex models (model, scaler, metadata)
├── outputs_ml_filter/          # Results of stock experiments (CSV + plots)
├── outputs_ml_filter_sl_tp/    # Results of stock experiments with stop-loss / take-profit
├── data/                       # Hourly price data used in LSTM experiments
├── res/                        # Results of LSTM feature set tests
├── src/
│   ├── model.py                # LSTM model (TensorFlow)
│   ├── indicators_test.py      # Tests of different indicator sets for the LSTM model
│   ├── data_manager.ipynb      # Downloading data and calculating indicators
│   ├── indicators_data_analis.ipynb  # Analysis of LSTM test results
│   └── model_playground.ipynb  # Quick LSTM experiments
└── requirements.txt
```

# User guide

### Installation

To run the project, the user needs Python 3.10 or newer.
The dependencies can be installed with the following commands:

```bash
git clone https://github.com/CenturionTheMan/WhiteRock.git
cd WhiteRock
pip install -r requirements.txt
pip install xgboost   # optional, adds the XGBoost model to comparisons
```

### Running the experiments

Each experiment is a separate script. The instruments and parameters
(training window, prediction horizon, confidence threshold, stop-loss and take-profit)
are defined in the `if __name__ == "__main__":` section at the end of each file.

```bash
python test.py              # stocks       -> outputs_ml_filter_sl_tp/
python forex_ml.py          # forex        -> outputs_forex_ml/
python commodities_ml.py    # commodities  -> outputs_commodities_ml/
python forex_ml_m15.py      # forex M15    -> outputs_forex_m15/
```

Every script saves its results to an output folder:

- per-instrument CSV files with walk-forward results
- a summary table comparing the strategy with buy-and-hold (CAGR, Sharpe ratio, maximum drawdown, hit rate)
- plots of signals, equity curves, monthly returns and feature importance

The 15-minute forex experiment reads data from CSV files in the `data_m15/` folder
(e.g. exported from MetaTrader 5), as Yahoo Finance provides only a short history of intraday data.

### Generating signals

The `forex_signal_pipeline.py` script trains the final model for each currency pair
(the best model type chosen in the experiments) and generates current signals.
For each pair, the signal includes the direction, the confidence
and suggested stop-loss and take-profit levels.

```bash
python forex_signal_pipeline.py              # train models and generate signals
python forex_signal_pipeline.py --train      # only train and save models
python forex_signal_pipeline.py --signals    # only generate signals from saved models
```

Additional options:

- `--train-months` - number of months of data used for training (default: 24)
- `--models-dir` - folder with saved models (default: `saved_models`)
- `--signals-dir` - folder for generated signals (default: `live_signals`)

The signals are saved in the `live_signals/` folder as CSV, JSON and a readable text report.
The `signals_latest.csv` and `signals_latest.json` files always contain the most recent signals.

# License

The project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
