# Bias predictor — the honest detour

A calibrated classifier for the **daily bias**: will tomorrow's candle close
bullish (close > open) or bearish? It covers forex, stocks/ETFs, and crypto,
and reports a probability rather than a bare up/down call.

It is included here as the experiment that motivated [RangeCast](../README.md).
Its most useful output is its honesty: on liquid markets, next-day direction is
close to a coin flip, and this model says so instead of inventing confidence.

## Why it's worth keeping

Run honestly (walk-forward, calibrated), it lands at roughly:

- **EURUSD** — ~50% out-of-sample accuracy; the model correctly reports "no edge."
- **SPY** — barely above the market's own upward drift (~53% of days close up anyway).

A model that claims 65%+ daily-direction accuracy on these markets is overfit.
The calibration layer here verifies that a stated 55% actually wins ~55% of the
time historically. That negative result is what pointed toward forecasting
*volatility* (which is predictable) instead of direction (which isn't) — see
RangeCast.

## Usage

Run from the repository root:

```bash
# 1. Fetch data (writes <SYMBOL>.csv)
python bias_predictor/fetch_data.py EURUSD
python bias_predictor/fetch_data.py SPY
python bias_predictor/fetch_data.py BTCUSD

# 2. Train, backtest, and predict tomorrow's bias
python bias_predictor/predict_bias.py --csv EURUSD.csv
```

## Data sources

By default the fetcher uses [Alpha Vantage](https://www.alphavantage.co/) when an
API key is present, and falls back to Yahoo Finance otherwise — so it works with
**zero configuration**. To use your own Alpha Vantage key:

```bash
# PowerShell
$env:ALPHAVANTAGE_API_KEY = "YOUR_KEY"
# bash
export ALPHAVANTAGE_API_KEY=YOUR_KEY
```

Force a source with `--source yfinance` or `--source alphavantage`.

## How it works

- **Features** (~26): multi-horizon returns, candle anatomy (body, wicks, gaps,
  close position in range), volatility (rolling std, ATR), momentum (distance
  from 5/10/20/50-day MAs, RSI), streaks and up-day ratios, and day-of-week. All
  leakage-safe — day *t* features use only data through day *t*.
- **Model**: LightGBM gradient boosting wrapped in sigmoid calibration
  (`CalibratedClassifierCV` with time-series splits), so probabilities are
  honest rather than overconfident.
- **Evaluation**: expanding-window walk-forward against three baselines —
  logistic regression, always-predict-majority, and persistence (tomorrow =
  today) — plus a calibration table that checks whether a stated 55% really
  wins ~55%.
