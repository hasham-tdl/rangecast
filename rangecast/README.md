# RangeCast

Forecasts **tomorrow's trading range** — the one market quantity that is
genuinely predictable — for forex, metals, stocks/ETFs, futures, and crypto.

## Why range and not direction?

Daily direction in liquid markets is close to a coin flip (a calibrated
direction model rarely beats 50-53%). Volatility is different: it clusters
strongly, so tomorrow's range can be forecast with real skill (out-of-sample
R^2 of 0.2-0.5 versus ~0.00 for direction). And expected range is directly
actionable for a day trader:

- **Stops**: a stop closer than the typical stretch-below-open gets tagged by noise.
- **Targets**: if the median remaining range is 60 pips, a 120-pip target today is a lottery ticket.
- **Position sizing**: size inversely to the forecast range to hold risk constant.
- **Trade selection**: a forecast in the bottom decile of ranges says stay out.

## Usage

```
python -m rangecast EURUSD
python -m rangecast USDJPY
python -m rangecast XAUUSD
python -m rangecast SPY
python -m rangecast BTCUSD
python -m rangecast "GC=F" --type stock     # futures tickers pass through
```

Run from the parent directory of the `rangecast/` package. Data comes from
yfinance (no API key needed). Options: `--period 10y`, `--splits 5`,
`--type forex|stock|crypto`.

## What it predicts (for the next trading day)

1. **Range (high minus low)** — median, mean, and an 80% interval, as % of
   price and in pips/points.
2. **Stretch above tomorrow's open** (high − open) — median and 80th
   percentile: "80% of days, the high stays within X of the open."
3. **Stretch below tomorrow's open** (open − low) — same, for stop placement.

## How it works

- **Data cleaning**: Yahoo's FX history contains phantom wicks (EURUSD
  2008-03-17 shows a 96% range that never traded) and stale high==low bars.
  Wicks beyond 10x the local median range are clamped; stale bars dropped.
- **Features**: HAR-style volatility averages over 1/5/10/22 days, Parkinson
  and Garman-Klass range estimators, ATR, vol-of-vol, candle shape, gaps,
  day-of-week, volume ratio. All leakage-safe: day *t* features use only data
  through day *t*.
- **Model** (each piece was added because it measurably improved
  out-of-sample results):
  1. Everything is modeled in **log space** — range is fat-tailed and its
     level shifts across volatility eras.
  2. A linear **HAR backbone** (Corsi 2009) carries the level: trees cannot
     extrapolate into volatility regimes they never saw, a linear model can.
     LightGBM is trained only on the backbone's **residuals**, one model per
     quantile (pinball loss).
  3. The tree correction is **shrunk by a cross-fitted weight** λ ∈ [0, 1] —
     on assets where trees add nothing beyond HAR, the forecaster degrades
     gracefully to pure HAR instead of adding noise.
  4. **Conformal calibration** (CQR): band-miss sizes on a held-out slice
     widen or narrow the interval so 80% nominal is ~80% real.
- **Evaluation**: expanding-window walk-forward against three baselines a
  trader would actually use — naive (tomorrow = today), ATR(14), and HAR.
  R^2 is reported in log space (the volatility-literature standard).
  Interval quality is judged on coverage and on sharpness versus the
  unconditional historical band.

## Measured results (walk-forward, out-of-sample)

| Symbol | Days | R^2 model | R^2 HAR | R^2 naive | MAE vs naive | Coverage (80% target) |
|--------|------|-----------|---------|-----------|--------------|------------------------|
| EURUSD | 4840 | 0.433 | 0.428 | 0.077 | 24.6% better | 78.6% |
| USDJPY | 6370 | 0.346 | 0.343 | -0.078 | 25.1% better | 77.9% |
| SPY    | 6980 | 0.580 | 0.547 | 0.327 | 22.3% better | 79.6% |
| BTCUSD | 3550 | 0.435 | 0.385 | 0.099 | 22.3% better | 80.1% |

The model beats or ties every baseline on every asset tested, with intervals
~30% narrower than unconditional historical bands at equal coverage.

## Files

- `data.py` — yfinance loader, symbol-type detection, bad-tick cleaning
- `features.py` — leakage-safe feature and target construction
- `model.py` — HAR backbone + shrunk quantile-LightGBM residuals + conformal calibration
- `evaluate.py` — walk-forward metrics and baselines
- `cli.py` — entry point and report formatting
