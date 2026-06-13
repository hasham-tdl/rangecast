import argparse
import sys

from . import data, features
from .evaluate import walk_forward
from .model import RangeForecaster

MIN_ROWS = 300


def price_units(asset_type, symbol):
    """Return (unit_size, unit_name) for displaying forecasts in trader units."""
    if asset_type == "forex":
        quote = symbol.replace("/", "").upper()[-3:]
        return (0.01 if quote == "JPY" else 0.0001), "pips"
    return 1.0, "pts"


def main():
    parser = argparse.ArgumentParser(
        prog="rangecast",
        description="Forecast tomorrow's trading range with calibrated quantile bands")
    parser.add_argument("symbol", help="e.g. EURUSD, USDJPY, XAUUSD, SPY, BTCUSD, GC=F")
    parser.add_argument("--type", choices=["auto", "forex", "stock", "crypto"],
                        default="auto", help="Asset type (default: auto-detect)")
    parser.add_argument("--period", default="max",
                        help="History to download, e.g. 5y, 10y, max (default)")
    parser.add_argument("--splits", type=int, default=5,
                        help="Walk-forward folds (default 5)")
    args = parser.parse_args()

    symbol = args.symbol.strip().upper()
    try:
        df, asset_type, notes = data.load(symbol, args.type, args.period)
    except RuntimeError as e:
        sys.exit(f"Error: {e}")
    if notes:
        print(f"Data cleaning: {', '.join(notes)}")

    X = features.build(df)
    T = features.build_targets(df)
    complete = X.notna().all(axis=1)
    labeled = complete & T.notna().all(axis=1)
    Xl, Tl = X[labeled], T[labeled]
    if len(Xl) < MIN_ROWS:
        sys.exit(f"Only {len(Xl)} usable rows; need at least {MIN_ROWS}. "
                 "Try --period max or a symbol with more history.")

    print(f"{symbol} ({asset_type}): {len(Xl)} training days "
          f"({df.loc[Xl.index[0], 'timestamp'].date()} to "
          f"{df.loc[Xl.index[-1], 'timestamp'].date()}), {Xl.shape[1]} features\n")

    # Honest out-of-sample evaluation (all values are % of price)
    folds, s = walk_forward(Xl, Tl, args.splits)
    print("Walk-forward folds, MAE of next-day range as % of price:")
    print(folds.to_string(index=False, float_format=lambda v: f"{v:.4%}"))

    print(f"\nPooled out-of-sample ({s['days']} days):")
    print(f"  R^2, log range:          model {s['r2_model']:.3f} | HAR {s['r2_har']:.3f} "
          f"| naive {s['r2_naive']:.3f}   (direction models get ~0.00)")
    print(f"  MAE vs naive baseline:   {s['mae_model']:.4%} vs {s['mae_naive']:.4%}  "
          f"({1 - s['mae_model'] / s['mae_naive']:.1%} better)")
    print(f"  MAE vs ATR(14):          {s['mae_model']:.4%} vs {s['mae_atr']:.4%}  "
          f"({1 - s['mae_model'] / s['mae_atr']:.1%} better)")
    print(f"  MAE vs HAR regression:   {s['mae_model']:.4%} vs {s['mae_har']:.4%}  "
          f"({1 - s['mae_model'] / s['mae_har']:.1%} better)")
    print(f"  80% interval coverage:   {s['coverage']:.1%}  (target 80%)")
    print(f"  Interval width:          {s['width_ratio']:.2f}x the unconditional band "
          f"(coverage {s['coverage_unc']:.1%}); narrower at equal coverage = sharper")
    print(f"  Pinball loss q90:        {s['pinball_q90']:.5f} vs unconditional "
          f"{s['pinball_q90_unc']:.5f}")

    # Live forecast from a model fit on all labeled data
    forecaster = RangeForecaster().fit(Xl, Tl)
    idx = X[complete].index[-1]
    live = X.loc[[idx]]
    pred = {k: v[0] for k, v in forecaster.predict(live).items()}

    price = df.loc[idx, "close"]
    last_day = df.loc[idx, "timestamp"].date()
    unit, unit_name = price_units(asset_type, symbol)

    def in_units(pct):
        return pct * price / unit

    today_range = X.loc[idx, "range_pct"]
    window = X.loc[:idx, "range_pct"].tail(253).iloc[:-1]
    pct_rank = (window < today_range).mean() * 100

    r10, r50, r90 = (pred[("range_next", q)] for q in (0.10, 0.50, 0.90))

    print("\n" + "=" * 60)
    print(f"  {symbol} - forecast for next trading day after {last_day}")
    print(f"  (last close {price:,.5g})")
    print()
    print(f"  Tomorrow's range (high-low):")
    print(f"    median        {r50:.2%}   ({in_units(r50):,.0f} {unit_name})")
    print(f"    80% interval  {r10:.2%} - {r90:.2%}   "
          f"({in_units(r10):,.0f} - {in_units(r90):,.0f} {unit_name})")
    print()
    print(f"  Stretch above tomorrow's open: "
          f"median {in_units(pred[('up_next', 0.50)]):,.0f}, "
          f"80th pct {in_units(pred[('up_next', 0.80)]):,.0f} {unit_name}")
    print(f"  Stretch below tomorrow's open: "
          f"median {in_units(pred[('down_next', 0.50)]):,.0f}, "
          f"80th pct {in_units(pred[('down_next', 0.80)]):,.0f} {unit_name}")
    print()
    print(f"  Context: today's range was {in_units(today_range):,.0f} {unit_name} "
          f"(percentile {pct_rank:.0f} of the past year)")
    print("=" * 60)


if __name__ == "__main__":
    main()
