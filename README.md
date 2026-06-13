# RangeCast

**Forecasting the one thing in markets that is actually predictable: tomorrow's range.**

[![CI](https://github.com/hasham-tdl/rangecast/actions/workflows/ci.yml/badge.svg)](https://github.com/hasham-tdl/rangecast/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/backtested-walk--forward-success)

Most "market prediction" projects try to call direction — up or down tomorrow.
On liquid daily markets that is close to a coin flip, and honest backtesting
proves it (see [the experiment below](#the-honest-detour-that-led-here)).
**Volatility is the opposite story.** It clusters and persists, so tomorrow's
trading range can be forecast with real, measurable skill — and expected range
is exactly what a trader needs to place stops, set targets, and size positions.

![EURUSD next-day range forecast, out-of-sample](assets/forecast_eurusd.png)

*Out-of-sample EURUSD: the shaded 80% interval and median forecast are produced
by a model trained only on data before this window. The bands widen and narrow
with volatility and contained 83% of the realized ranges shown.*

RangeCast predicts, for the next trading day, on forex, stocks/ETFs, futures,
and crypto:

- **The high-to-low range** — median plus a calibrated 80% interval
- **How far price stretches above the open** — a data-driven take-profit guide
- **How far price stretches below the open** — a data-driven stop-distance guide

```text
$ python -m rangecast EURUSD

============================================================
  EURUSD - forecast for next trading day after 2026-06-11
  (last close 1.1579)

  Tomorrow's range (high-low):
    median        0.44%   (51 pips)
    80% interval  0.28% - 0.77%   (32 - 89 pips)

  Stretch above tomorrow's open: median 18, 80th pct 43 pips
  Stretch below tomorrow's open: median 19, 80th pct 49 pips

  Context: today's range was 73 pips (percentile 77 of the past year)
============================================================
```

## Results

Every number below is **out-of-sample**, produced by expanding-window
walk-forward testing: the model only ever sees the past and is graded on days
it has never touched, repeated across 20+ years of history.

| Symbol | Test days | R² (log range) | vs HAR | vs naive | MAE vs naive | 80%-band coverage |
|--------|-----------|----------------|--------|----------|--------------|--------------------|
| EURUSD | 4,840 | **0.43** | 0.43 | 0.08 | 25% better | 78.6% |
| USDJPY | 6,370 | **0.35** | 0.34 | −0.08 | 25% better | 77.9% |
| SPY    | 6,980 | **0.58** | 0.55 | 0.33 | 22% better | 79.6% |
| BTCUSD | 3,550 | **0.44** | 0.39 | 0.10 | 22% better | 80.1% |

Reading the table:

- **R²** measures how much of tomorrow's range the model actually explains
  (0 = no better than guessing the average, 1 = perfect). For comparison, daily
  *direction* models score ≈ 0.00. RangeCast lands in genuinely predictive
  territory and beats or ties the strong HAR econometric baseline on every asset.
- **MAE vs naive** is how much smaller the model's error is than the common
  trader shortcut "tomorrow moves like today."
- **Coverage** is honesty of the confidence band: when it says "80% of days land
  in this range," the measured figure is 78–80%. The stated probability is real.

## Quick start

```bash
pip install -r requirements.txt
python -m rangecast EURUSD
```

Swap in any symbol — `USDJPY`, `XAUUSD` (gold), `SPY`, `AAPL`, `BTCUSD`, or a
futures ticker like `GC=F`. Data is pulled from Yahoo Finance at runtime, so
there are **no API keys and no rate limits**. Each run re-downloads history,
re-runs the walk-forward backtest so you can see the scores fresh, and prints
tomorrow's forecast.

Options: `--period 10y`, `--splits 5`, `--type forex|stock|crypto`.

## How it works

Four design decisions, each kept because it measurably improved out-of-sample
accuracy (full detail in [`rangecast/README.md`](rangecast/README.md)):

1. **Log-space targets** — range is fat-tailed and shifts level across
   volatility eras; modeling the log transfers across regimes.
2. **A linear HAR backbone** (Corsi, 2009) carries the volatility level, because
   gradient-boosted trees cannot extrapolate into regimes they never saw. The
   trees are trained only on the backbone's *residuals*.
3. **Cross-fitted shrinkage** scales the tree correction by a weight in [0, 1];
   on assets where the trees add nothing, the model degrades gracefully to pure
   HAR instead of adding noise.
4. **Conformal calibration** (CQR, Romano et al., 2019) sizes the prediction
   bands so the stated coverage matches reality.

Inputs are leakage-safe range-based volatility estimators (Parkinson,
Garman-Klass), ATR, HAR averages, candle geometry, gaps, and day-of-week
seasonality — every feature for day *t* uses only data through day *t*. Yahoo's
known data defects (phantom wicks, stale bars) are cleaned before training.

## The honest detour that led here

This repository started as a *daily bias* predictor — a calibrated classifier
for whether tomorrow closes bullish or bearish. It works, it's well-calibrated,
and its honest verdict is the whole point: on EURUSD it scores ~50% accuracy
(no edge), and on SPY it barely clears the market's natural upward drift. That
result — direction is near-random — is what motivated the pivot to forecasting
volatility, where skill is achievable. The classifier lives in
[`bias_predictor/`](bias_predictor/README.md) as the experiment that earned the
conclusion.

## Repository layout

```
rangecast/          The volatility forecaster (the headline tool)
  data.py           Yahoo Finance loader, symbol detection, bad-tick cleaning
  features.py       Leakage-safe feature and target construction
  model.py          HAR backbone + shrunk quantile-LightGBM + conformal bands
  evaluate.py       Walk-forward metrics and baselines
  cli.py            python -m rangecast entry point
bias_predictor/     The earlier direction classifier (the honest detour)
  fetch_data.py     Multi-market OHLC fetcher (Alpha Vantage + yfinance)
  predict_bias.py   Calibrated next-day direction model
tests/              Network-free smoke tests of the pipeline (run in CI)
scripts/            Regenerates the README chart and social image
```

## Development

```bash
pip install -r requirements.txt pytest
pytest                              # network-free smoke tests, also run in CI

pip install matplotlib              # to regenerate the figures
python scripts/plot_forecast.py     # writes assets/*.png from a real OOS run
```

Continuous integration ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))
runs the test suite on every push. The tests use synthetic data, so they never
hit the network and stay deterministic.

## Disclaimer

This is research and educational software, not financial advice. Markets carry
real risk; nothing here is a recommendation to buy or sell. Backtested
performance does not guarantee future results. Use at your own risk.

## License

MIT — see [`LICENSE`](LICENSE).
