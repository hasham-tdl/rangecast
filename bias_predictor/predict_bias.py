# predict_bias.py
# Predict tomorrow's daily bias (bullish/bearish candle) with a calibrated
# probability, using gradient boosting (LightGBM) on leakage-safe features.
#
# Usage:
#   python predict_bias.py --csv EURUSD.csv
#   python predict_bias.py --csv SPY.csv --splits 5
#
# The CSV must have columns: timestamp,open,high,low,close,volume,bias
# (the format written by fetch_data.py).

import argparse
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)

MIN_ROWS = 300  # rolling windows need history; below this, results are noise


# ---------------- Feature Engineering ----------------
# Every feature for day t uses only data up to and including day t.
# Prices enter as returns/ratios, never raw levels, so 20 years of data
# with very different price regimes can train one model.

def build_features(df):
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    feat = pd.DataFrame(index=df.index)

    # Returns over several horizons
    for n in (1, 2, 3, 5, 10):
        feat[f"ret_{n}"] = c.pct_change(n, fill_method=None)

    # Today's candle anatomy
    rng = (h - l).replace(0, np.nan)
    feat["body_pct"] = (c - o) / o
    feat["range_pct"] = (h - l) / o
    feat["upper_wick"] = (h - np.maximum(c, o)) / rng
    feat["lower_wick"] = (np.minimum(c, o) - l) / rng
    feat["close_pos"] = ((c - l) / rng).fillna(0.5)
    feat["gap_pct"] = (o - c.shift()) / c.shift()
    feat["bias_today"] = (c > o).astype(int)

    # Volatility and momentum
    r1 = feat["ret_1"]
    for n in (5, 10, 20):
        feat[f"vol_{n}"] = r1.rolling(n).std()
    for n in (5, 10, 20, 50):
        feat[f"ma_dist_{n}"] = c / c.rolling(n).mean() - 1

    # RSI(14)
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    feat["rsi_14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    feat["rsi_14"] = feat["rsi_14"].fillna(100)

    # ATR(14) relative to price
    prev_c = c.shift()
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    feat["atr_14"] = tr.rolling(14).mean() / c

    # Position of close within the 20-day range
    lo20, hi20 = l.rolling(20).min(), h.rolling(20).max()
    feat["range_pos_20"] = ((c - lo20) / (hi20 - lo20).replace(0, np.nan)).fillna(0.5)

    # Recent direction persistence
    sign = np.sign(c - o)
    groups = (sign != sign.shift()).cumsum()
    feat["streak"] = sign * (sign.groupby(groups).cumcount() + 1)
    for n in (5, 10):
        feat[f"up_ratio_{n}"] = feat["bias_today"].rolling(n).mean()

    # Calendar
    feat["dow"] = df["timestamp"].dt.dayofweek

    # Volume behaviour (skipped for forex, where Alpha Vantage reports 0)
    v = df["volume"]
    if (v > 0).any():
        feat["vol_chg"] = v.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        feat["vol_ratio_20"] = v / v.rolling(20).mean().replace(0, np.nan)

    return feat


def make_lgbm():
    return lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=SEED,
        verbose=-1,
    )


def make_calibrated():
    # Same pipeline as the live prediction: sigmoid-calibrated LGBM so a
    # printed 55% actually means ~55% historically.
    return CalibratedClassifierCV(make_lgbm(), method="sigmoid",
                                  cv=TimeSeriesSplit(n_splits=3))


# ---------------- Walk-forward evaluation ----------------
# Expanding-window splits: always train on the past, test on the future.

def walk_forward(X, y, bias_today, n_splits):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    all_prob, all_true, all_persist = [], [], []

    for fold, (tr, te) in enumerate(tscv.split(X), 1):
        model = make_calibrated()
        model.fit(X.iloc[tr], y.iloc[tr])
        prob = model.predict_proba(X.iloc[te])[:, 1]

        logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        logreg.fit(X.iloc[tr].fillna(0), y.iloc[tr])
        lr_acc = logreg.score(X.iloc[te].fillna(0), y.iloc[te])

        majority = int(y.iloc[tr].mean() >= 0.5)
        rows.append({
            "fold": fold,
            "test_days": len(te),
            "lgbm_acc": accuracy_score(y.iloc[te], prob >= 0.5),
            "logreg_acc": lr_acc,
            "majority_acc": accuracy_score(y.iloc[te], np.full(len(te), majority)),
            "persist_acc": accuracy_score(y.iloc[te], bias_today.iloc[te]),
        })
        all_prob.append(prob)
        all_true.append(y.iloc[te].values)
        all_persist.append(bias_today.iloc[te].values)

    prob = np.concatenate(all_prob)
    true = np.concatenate(all_true)
    summary = {
        "accuracy": accuracy_score(true, prob >= 0.5),
        "auc": roc_auc_score(true, prob),
        "brier": brier_score_loss(true, prob),
        "log_loss": log_loss(true, prob),
        "majority_rate": max(true.mean(), 1 - true.mean()),
        "persistence_acc": accuracy_score(true, np.concatenate(all_persist)),
    }
    return pd.DataFrame(rows), summary, prob, true


def calibration_table(prob, true, edges=(0, 0.45, 0.48, 0.50, 0.52, 0.55, 1.0)):
    df = pd.DataFrame({"prob": prob, "true": true})
    df["bucket"] = pd.cut(df["prob"], edges)
    out = df.groupby("bucket", observed=True).agg(
        days=("true", "size"),
        predicted=("prob", "mean"),
        actual_bullish=("true", "mean"),
    )
    return out


# ---------------- Main ----------------
def main():
    parser = argparse.ArgumentParser(description="Next-day bias prediction with calibrated probability")
    parser.add_argument("--csv", required=True, help="CSV from fetch_data.py")
    parser.add_argument("--splits", type=int, default=5, help="Walk-forward folds (default 5)")
    args = parser.parse_args()

    if not os.path.isfile(args.csv):
        sys.exit(f"CSV not found: {args.csv}")
    df = pd.read_csv(args.csv, parse_dates=["timestamp"])
    required = {"timestamp", "open", "high", "low", "close", "volume", "bias"}
    if not required.issubset(df.columns):
        sys.exit(f"CSV must contain columns: {sorted(required)}")
    df = df.sort_values("timestamp").reset_index(drop=True)

    feats = build_features(df)
    target = df["bias"].shift(-1)  # tomorrow's candle direction

    complete = feats.notna().all(axis=1)
    labeled = complete & target.notna()
    X, y = feats[labeled], target[labeled].astype(int)
    bias_today = feats.loc[labeled, "bias_today"]

    if len(X) < MIN_ROWS:
        sys.exit(f"Only {len(X)} usable rows after feature warmup; need at least {MIN_ROWS}. "
                 "Fetch with --outputsize full.")

    symbol = os.path.splitext(os.path.basename(args.csv))[0].split("_")[0]
    print(f"{symbol}: {len(X)} training days "
          f"({df.loc[labeled.idxmax(), 'timestamp'].date()} to {df['timestamp'].iloc[-1].date()}), "
          f"{X.shape[1]} features\n")

    # 1. Honest out-of-sample evaluation
    folds, summary, oos_prob, oos_true = walk_forward(X, y, bias_today, args.splits)
    print("Walk-forward folds (train on past, test on future):")
    print(folds.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nPooled out-of-sample ({len(oos_true)} days):")
    print(f"  LGBM accuracy:        {summary['accuracy']:.4f}")
    print(f"  ROC AUC:              {summary['auc']:.4f}")
    print(f"  Brier score:          {summary['brier']:.4f}  (0.25 = coin flip)")
    print(f"  Log loss:             {summary['log_loss']:.4f}  (0.693 = coin flip)")
    print(f"  Always-majority acc:  {summary['majority_rate']:.4f}")
    print(f"  Persistence acc:      {summary['persistence_acc']:.4f}  (tomorrow = today)")

    print("\nCalibration (does a 60% prediction win 60% of the time?):")
    print(calibration_table(oos_prob, oos_true).to_string(float_format=lambda v: f"{v:.3f}"))

    # 2. Feature importance, from a fit on all labeled data
    full_model = make_lgbm().fit(X, y)
    imp = pd.Series(full_model.feature_importances_, index=X.columns)
    print("\nTop features:")
    print(imp.sort_values(ascending=False).head(10).to_string())

    # 3. Calibrated model for the live prediction
    calibrated = make_calibrated()
    calibrated.fit(X, y)

    live = feats[complete].iloc[[-1]]
    last_day = df["timestamp"].iloc[-1].date()
    p_bull = calibrated.predict_proba(live)[0, 1]
    direction = "BULLISH" if p_bull >= 0.5 else "BEARISH"
    confidence = max(p_bull, 1 - p_bull)

    print("\n" + "=" * 52)
    print(f"  {symbol} - next trading day after {last_day}")
    print(f"  Daily bias: {direction}")
    print(f"  Probability: {p_bull:.1%} bullish / {1 - p_bull:.1%} bearish")
    if confidence < 0.53:
        print("  Note: close to 50% - model sees no real edge today.")
    print("=" * 52)


if __name__ == "__main__":
    main()
