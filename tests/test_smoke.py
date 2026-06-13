"""Network-free smoke tests for the RangeCast pipeline.

These use synthetic OHLC data so CI is deterministic and never touches the
network. They check that the pieces wire together and that the model's core
guarantees hold (non-negative, monotone quantiles; walk-forward returns
sane metrics), not that the model is accurate on noise.
"""

import numpy as np
import pandas as pd
import pytest

from rangecast import features
from rangecast.evaluate import walk_forward
from rangecast.model import RangeForecaster, RANGE_QUANTILES


def synth_ohlc(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-01", periods=n)
    # Volatility that clusters, so the targets carry a little real signal.
    vol = 0.004 * np.exp(0.5 * np.sin(np.arange(n) / 40) + rng.normal(0, 0.1, n))
    rets = rng.normal(0, 1, n) * vol
    close = 100 * np.exp(np.cumsum(rets))
    open_ = close * (1 + rng.normal(0, 0.0015, n))
    span = np.abs(rng.normal(0, 1, n)) * vol * close
    high = np.maximum(open_, close) + span * rng.random(n)
    low = np.minimum(open_, close) - span * rng.random(n)
    volume = rng.integers(100_000, 1_000_000, n)
    return pd.DataFrame({"timestamp": dates, "open": open_, "high": high,
                         "low": low, "close": close, "volume": volume})


@pytest.fixture(scope="module")
def labeled():
    df = synth_ohlc()
    X = features.build(df)
    T = features.build_targets(df)
    mask = X.notna().all(axis=1) & T.notna().all(axis=1)
    return X[mask], T[mask]


def test_features_are_leakage_safe_in_length(labeled):
    X, T = labeled
    assert len(X) == len(T)
    assert len(X) > 1000
    assert not X.isna().any().any()


def test_targets_present(labeled):
    _, T = labeled
    for col in ("range_next", "up_next", "down_next"):
        assert col in T.columns
        assert (T[col] >= 0).all()


def test_forecaster_quantiles_nonneg_and_monotone(labeled):
    X, T = labeled
    fc = RangeForecaster().fit(X.iloc[:-1], T.iloc[:-1])
    pred = fc.predict(X.iloc[[-1]])

    for q in RANGE_QUANTILES:
        assert (pred[("range_next", q)] >= 0).all()
    q10, q50, q90 = (pred[("range_next", q)][0] for q in RANGE_QUANTILES)
    assert q10 <= q50 <= q90

    for target in ("up_next", "down_next"):
        assert pred[(target, 0.50)][0] <= pred[(target, 0.80)][0]


def test_walk_forward_returns_sane_metrics(labeled):
    X, T = labeled
    folds, summary = walk_forward(X, T, n_splits=3)

    assert len(folds) == 3
    assert (folds["test_days"] > 0).all()

    assert np.isfinite(summary["r2_model"])
    assert 0.0 <= summary["coverage"] <= 1.0
    # The conditional model should not be wildly worse than the naive rule.
    assert summary["mae_model"] <= summary["mae_naive"] * 1.5
