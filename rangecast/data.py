# Data loading via yfinance: no API key, no rate limits, full history.

import numpy as np
import pandas as pd

CURRENCY_CODES = {
    "USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD",
    "SEK", "NOK", "DKK", "SGD", "HKD", "MXN", "ZAR", "TRY",
    "PLN", "CZK", "HUF", "CNY", "CNH", "INR", "KRW", "THB",
    "XAU", "XAG",
}

CRYPTO_BASES = {
    "BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "LTC", "BNB",
    "DOT", "AVAX", "LINK",
}


def detect_type(symbol):
    s = symbol.replace("/", "").upper()
    if len(s) >= 6:
        base, quote = s[:-3], s[-3:]
        if base in CRYPTO_BASES and (quote in CURRENCY_CODES or quote == "SDT"):
            return "crypto"
        if base in CURRENCY_CODES and quote in CURRENCY_CODES:
            return "forex"
    return "stock"


def to_ticker(symbol, asset_type):
    s = symbol.replace("/", "").upper()
    if asset_type == "forex":
        return f"{s}=X"
    if asset_type == "crypto":
        return f"{s[:-3]}-{s[-3:]}"
    return symbol.upper()  # stocks/ETFs as-is; futures like GC=F pass through


def clean(df):
    """Repair known Yahoo data defects.

    FX history contains phantom wicks (e.g. EURUSD 2008-03-17 shows a low of
    0.07 - a 96% range that never traded) and stale bars where high == low.
    A wick more than 10x the local median daily range is treated as a bad
    tick and clamped to the candle body; bars with a range under 5% of the
    local median are dropped as stale. The 101-bar centered median is used
    purely for repair, not as a predictive feature, so looking both ways is
    fine. The cost: a genuine one-in-a-decade flash-crash wick would also be
    clamped - conservative, and far less damaging than training on bars that
    never traded.
    """
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    range_pct = (h - l) / c
    scale = range_pct.rolling(101, center=True, min_periods=20).median()

    body_hi, body_lo = np.maximum(o, c), np.minimum(o, c)
    bad_hi = (h - body_hi) / c > 10 * scale
    bad_lo = (body_lo - l) / c > 10 * scale
    df = df.copy()
    df.loc[bad_hi, "high"] = body_hi[bad_hi]
    df.loc[bad_lo, "low"] = body_lo[bad_lo]

    stale = range_pct < 0.05 * scale
    df = df[~stale].reset_index(drop=True)

    notes = []
    if int(bad_hi.sum() + bad_lo.sum()):
        notes.append(f"clamped {int(bad_hi.sum() + bad_lo.sum())} phantom wick(s)")
    if int(stale.sum()):
        notes.append(f"dropped {int(stale.sum())} stale bar(s)")
    return df, notes


def load(symbol, asset_type="auto", period="max"):
    """Return (df, asset_type, notes) with ascending columns timestamp,open,high,low,close,volume."""
    import yfinance as yf

    if asset_type == "auto":
        asset_type = detect_type(symbol)
    ticker = to_ticker(symbol, asset_type)

    df = yf.download(ticker, period=period, interval="1d",
                     auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index().rename(columns=str.lower).rename(columns={"date": "timestamp"})

    cols = ["open", "high", "low", "close"]
    df = df[["timestamp"] + cols + (["volume"] if "volume" in df.columns else [])]
    if "volume" not in df.columns:
        df["volume"] = 0
    df = df.dropna(subset=cols)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_localize(None)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df, notes = clean(df)
    return df, asset_type, notes
