# Walk-forward evaluation: expanding-window splits that always train on the
# past and test on the future, against three baselines a trader would
# actually use:
#   naive — tomorrow's range = today's range
#   ATR   — tomorrow's range = ATR(14)
#   HAR   — regression on day/week/month average log-range (Corsi 2009)
# R^2 is reported in log space, the volatility-literature standard: raw-space
# R^2 is dominated by a handful of crisis days and by the level shift between
# high- and low-volatility eras. Interval quality is judged on coverage (an
# 80% band should contain ~80% of days) and on sharpness versus the
# unconditional historical band.

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from .model import RangeForecaster, HAR_COLS, _log


def pinball_loss(y, pred, q):
    diff = y - pred
    return np.mean(np.maximum(q * diff, (q - 1) * diff))


def walk_forward(X, T, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    pooled = {k: [] for k in ("y", "q10", "q50", "q90", "log_mean",
                              "naive", "atr", "har", "u10", "u90")}

    for fold, (tr, te) in enumerate(tscv.split(X), 1):
        forecaster = RangeForecaster().fit(X.iloc[tr], T.iloc[tr])
        pred = forecaster.predict(X.iloc[te])

        y = T["range_next"].iloc[te].to_numpy()
        naive = X["range_pct"].iloc[te].to_numpy()
        atr = X["atr_14"].iloc[te].to_numpy()
        har = LinearRegression().fit(
            _log(X[HAR_COLS].iloc[tr]), _log(T["range_next"].iloc[tr])
        ).predict(_log(X[HAR_COLS].iloc[te]))
        # Unconditional interval from the training window: what you'd get by
        # quoting historical percentiles with no model at all.
        u10, u90 = np.quantile(T["range_next"].iloc[tr], [0.10, 0.90])

        rows.append({
            "fold": fold,
            "test_days": len(te),
            "model_mae": mean_absolute_error(y, pred[("range_next", 0.50)]),
            "naive_mae": mean_absolute_error(y, naive),
            "atr_mae": mean_absolute_error(y, atr),
            "har_mae": mean_absolute_error(y, np.exp(har)),
        })
        pooled["y"].append(y)
        pooled["q10"].append(pred[("range_next", 0.10)])
        pooled["q50"].append(pred[("range_next", 0.50)])
        pooled["q90"].append(pred[("range_next", 0.90)])
        pooled["log_mean"].append(pred[("range_next", "log_mean")])
        pooled["naive"].append(naive)
        pooled["atr"].append(atr)
        pooled["har"].append(har)
        pooled["u10"].append(np.full(len(te), u10))
        pooled["u90"].append(np.full(len(te), u90))

    p = {k: np.concatenate(v) for k, v in pooled.items()}
    y, log_y = p["y"], _log(p["y"])
    summary = {
        "days": len(y),
        "r2_model": r2_score(log_y, p["log_mean"]),
        "r2_har": r2_score(log_y, p["har"]),
        "r2_naive": r2_score(log_y, _log(p["naive"])),
        "mae_model": mean_absolute_error(y, p["q50"]),
        "mae_naive": mean_absolute_error(y, p["naive"]),
        "mae_atr": mean_absolute_error(y, p["atr"]),
        "mae_har": mean_absolute_error(y, np.exp(p["har"])),
        "coverage": np.mean((y >= p["q10"]) & (y <= p["q90"])),
        "coverage_unc": np.mean((y >= p["u10"]) & (y <= p["u90"])),
        "width_ratio": np.mean(p["q90"] - p["q10"]) / np.mean(p["u90"] - p["u10"]),
        "pinball_q90": pinball_loss(y, p["q90"], 0.90),
        "pinball_q90_unc": pinball_loss(y, p["u90"], 0.90),
    }
    return pd.DataFrame(rows), summary
