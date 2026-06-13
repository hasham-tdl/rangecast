# Feature engineering. Every feature for day t uses only data up to and
# including day t. Everything is expressed relative to price (returns,
# ratios), never raw levels, so decades of data train one model.
#
# The feature set follows the HAR-RV idea (Corsi 2009): tomorrow's
# volatility is well explained by volatility over the last day, week, and
# month, plus range-based estimators (Parkinson, Garman-Klass) that extract
# more information from OHLC than close-to-close returns do.

import numpy as np
import pandas as pd

LN2 = np.log(2)


def build(df):
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    f = pd.DataFrame(index=df.index)

    range_pct = (h - l) / c
    f["range_pct"] = range_pct

    # Range-based volatility estimators (per-day)
    log_hl = np.log(h / l.replace(0, np.nan))
    log_co = np.log(c / o)
    f["parkinson"] = log_hl / (2 * np.sqrt(LN2))
    gk_var = 0.5 * log_hl**2 - (2 * LN2 - 1) * log_co**2
    f["garman_klass"] = np.sqrt(gk_var.clip(lower=0))

    # HAR horizons: day / week / month averages
    for n in (5, 10, 22):
        f[f"range_ma_{n}"] = range_pct.rolling(n).mean()
        f[f"gk_ma_{n}"] = f["garman_klass"].rolling(n).mean()
    f["range_std_10"] = range_pct.rolling(10).std()          # vol of vol
    f["rel_range"] = range_pct / f["range_ma_22"]            # today vs monthly norm

    # Returns
    ret1 = c.pct_change(fill_method=None)
    f["ret_1"] = ret1
    f["abs_ret_1"] = ret1.abs()
    f["ret_5"] = c.pct_change(5, fill_method=None)

    # True range / ATR (captures gaps, unlike high-low)
    prev_c = c.shift()
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    f["atr_5"] = tr.rolling(5).mean() / c
    f["atr_14"] = tr.rolling(14).mean() / c

    # Candle shape and location
    rng = (h - l).replace(0, np.nan)
    f["body_ratio"] = ((c - o).abs() / rng).fillna(0)
    f["close_pos"] = ((c - l) / rng).fillna(0.5)
    f["gap_abs"] = ((o - prev_c).abs() / prev_c)
    lo20, hi20 = l.rolling(20).min(), h.rolling(20).max()
    f["range_pos_20"] = ((c - lo20) / (hi20 - lo20).replace(0, np.nan)).fillna(0.5)

    # Calendar (volatility has strong day-of-week seasonality)
    f["dow"] = df["timestamp"].dt.dayofweek

    if (v > 0).any():
        f["vol_ratio_20"] = v / v.rolling(20).mean().replace(0, np.nan)

    return f


def build_targets(df):
    """Quantities realized on day t+1, normalized by today's close so a
    forecast converts to price units with information available today."""
    h, l, c = df["high"], df["low"], df["close"]
    next_o = df["open"].shift(-1)
    next_h, next_l = h.shift(-1), l.shift(-1)

    t = pd.DataFrame(index=df.index)
    t["range_next"] = (next_h - next_l) / c        # tomorrow's full range
    t["up_next"] = (next_h - next_o) / c           # stretch above tomorrow's open
    t["down_next"] = (next_o - next_l) / c         # stretch below tomorrow's open
    return t
