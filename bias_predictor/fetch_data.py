# fetch_data.py
# Fetch daily OHLC data from Alpha Vantage for forex, stocks/ETFs, or crypto,
# label each day bullish (1) / bearish (0), and save a normalized CSV.
#
# Usage:
#   python fetch_data.py EURUSD
#   python fetch_data.py SPY --outputsize full
#   python fetch_data.py BTCUSD --type crypto
#   python fetch_data.py XAUUSD            # gold via the forex endpoint
#
# Note on commodities: Alpha Vantage's commodity endpoints (WTI, BRENT, ...)
# return a single price per period, not OHLC candles, so they can't be used
# for candle-direction bias. Use metals as forex pairs (XAUUSD, XAGUSD) or a
# futures-tracking ETF (USO for oil, UNG for natural gas, DBA for agriculture).

import argparse
import os
import sys
import io

import pandas as pd
import requests

API_KEY = os.environ.get("ALPHAVANTAGE_API_KEY")
BASE_URL = "https://www.alphavantage.co/query"

# Physical currency codes Alpha Vantage's FX endpoint accepts (common subset).
# XAU/XAG are gold/silver ounces, so spot metals work through FX_DAILY too.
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
    """Guess the asset type from the symbol. Override with --type if wrong."""
    s = symbol.replace("/", "")
    if len(s) >= 6:
        base, quote = s[:-3], s[-3:]
        if base in CRYPTO_BASES and (quote in CURRENCY_CODES or quote == "SDT"):
            return "crypto"
        if base in CURRENCY_CODES and quote in CURRENCY_CODES:
            return "forex"
    return "stock"


def request_csv(params):
    params = dict(params, datatype="csv", apikey=API_KEY)
    response = requests.get(BASE_URL, params=params, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"API error {response.status_code}: {response.text}")
    text = response.text
    # Alpha Vantage returns HTTP 200 with a JSON body for bad symbols,
    # rate limits, and other errors, even when CSV was requested.
    if text.lstrip().startswith("{"):
        raise RuntimeError(f"Alpha Vantage returned an error: {text.strip()}")
    return pd.read_csv(io.StringIO(text))


def fetch_alphavantage(symbol, asset_type, outputsize):
    s = symbol.replace("/", "")
    if asset_type == "forex":
        df = request_csv({
            "function": "FX_DAILY",
            "from_symbol": s[:-3],
            "to_symbol": s[-3:],
            "outputsize": outputsize,
        })
    elif asset_type == "crypto":
        df = request_csv({
            "function": "DIGITAL_CURRENCY_DAILY",
            "symbol": s[:-3],
            "market": s[-3:],
        })
    else:
        df = request_csv({
            "function": "TIME_SERIES_DAILY",
            "symbol": s,
            "outputsize": outputsize,
        })
    return normalize(df)


def fetch_yfinance(symbol, asset_type):
    import yfinance as yf

    s = symbol.replace("/", "")
    if asset_type == "forex":
        ticker = f"{s}=X"
    elif asset_type == "crypto":
        ticker = f"{s[:-3]}-{s[-3:]}"
    else:
        ticker = symbol  # stocks/ETFs as-is; futures like GC=F also pass through
    df = yf.download(ticker, period="max", interval="1d",
                     auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index().rename(columns=str.lower).rename(columns={"date": "timestamp"})
    return normalize(df)


def fetch(symbol, asset_type, outputsize, source):
    if source == "yfinance":
        return fetch_yfinance(symbol, asset_type)
    if not API_KEY:
        # No key configured: yfinance needs none, so use it rather than fail.
        print("No ALPHAVANTAGE_API_KEY set; using yfinance instead.")
        return fetch_yfinance(symbol, asset_type)
    try:
        return fetch_alphavantage(symbol, asset_type, outputsize)
    except RuntimeError as e:
        # Free-tier Alpha Vantage paywalls full stock history; fall back so a
        # plain `python fetch_data.py SPY` still gets enough data to train on.
        if "premium" in str(e).lower():
            print("Alpha Vantage requires a premium plan for this request; "
                  "falling back to yfinance.")
            return fetch_yfinance(symbol, asset_type)
        raise


def normalize(df):
    """Map any Alpha Vantage daily CSV to: timestamp,open,high,low,close,volume,bias."""
    df.columns = [c.strip().lower().replace(" (usd)", "") for c in df.columns]
    required = ["timestamp", "open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Unexpected API response, missing columns: {missing}")
    if "volume" not in df.columns:
        df["volume"] = 0
    df = df[required + ["volume"]].dropna(subset=required).copy()
    # utc=True then dropping the tz handles both naive (Alpha Vantage) and
    # tz-aware (some yfinance tickers) timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_localize(None)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["bias"] = (df["close"] > df["open"]).astype(int)
    return df


def main():
    parser = argparse.ArgumentParser(description="Fetch daily OHLC data with bias labels")
    parser.add_argument("symbol", help="e.g. EURUSD, XAUUSD, SPY, AAPL, BTCUSD")
    parser.add_argument("--type", choices=["auto", "forex", "stock", "crypto"],
                        default="auto", help="Asset type (default: auto-detect)")
    parser.add_argument("--outputsize", choices=["compact", "full"], default="full",
                        help="compact = last 100 days, full = full history (default)")
    parser.add_argument("--source", choices=["alphavantage", "yfinance"],
                        default="alphavantage",
                        help="Data source (default: alphavantage, with yfinance "
                             "fallback when a request needs a premium plan)")
    parser.add_argument("--out", help="Output CSV path (default: <SYMBOL>.csv)")
    args = parser.parse_args()

    symbol = args.symbol.strip().upper()
    asset_type = args.type if args.type != "auto" else detect_type(symbol)
    out_path = args.out or f"{symbol.replace('/', '')}.csv"

    print(f"Fetching {symbol} as {asset_type} ({args.outputsize})...")
    try:
        df = fetch(symbol, asset_type, args.outputsize, args.source)
    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)

    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path} "
          f"({df['timestamp'].iloc[0].date()} to {df['timestamp'].iloc[-1].date()})")


if __name__ == "__main__":
    main()
