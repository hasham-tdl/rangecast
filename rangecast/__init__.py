"""RangeCast: next-day volatility and range forecasting with quantile bands.

Daily direction is close to unpredictable in liquid markets, but volatility
clusters strongly, which makes tomorrow's range a quantity that can actually
be forecast with skill. RangeCast predicts, for the next trading day:

  - the expected high-low range (median, mean, and an 80% interval)
  - how far price typically stretches above and below tomorrow's open

all as calibrated quantiles, evaluated walk-forward against naive, ATR and
HAR baselines.
"""

__version__ = "0.1.0"
