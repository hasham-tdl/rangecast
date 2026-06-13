"""Regenerate the README chart and the social-preview image.

Produces, from a real out-of-sample run:
  assets/forecast_eurusd.png  - the README hero chart
  assets/social_preview.png   - 1280x640 image for GitHub's social preview

The forecaster is trained only on data before the plotted window, so the
bands shown are genuinely out-of-sample. Requires matplotlib:

    pip install matplotlib
    python scripts/plot_forecast.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from rangecast import data, features
from rangecast.model import RangeForecaster

SYMBOL = "EURUSD"
TAIL = 120  # trading days shown / held out of training
ASSETS = os.path.join(os.path.dirname(__file__), "..", "assets")

TEAL_FILL = "#1D9E75"
TEAL_LINE = "#0F6E56"
INK = "#2C2C2A"
MUTED = "#6b6a66"


def out_of_sample():
    df, asset_type, notes = data.load(SYMBOL)
    X = features.build(df)
    T = features.build_targets(df)
    mask = X.notna().all(axis=1) & T.notna().all(axis=1)
    Xl, Tl = X[mask], T[mask]
    dates = df.loc[Xl.index, "timestamp"].to_numpy()

    fc = RangeForecaster().fit(Xl.iloc[:-TAIL], Tl.iloc[:-TAIL])
    pred = fc.predict(Xl.iloc[-TAIL:])
    q10 = pred[("range_next", 0.10)] * 100
    q50 = pred[("range_next", 0.50)] * 100
    q90 = pred[("range_next", 0.90)] * 100
    realized = Tl["range_next"].iloc[-TAIL:].to_numpy() * 100
    x = dates[-TAIL:]
    coverage = float(np.mean((realized >= q10) & (realized <= q90)) * 100)
    return x, realized, q10, q50, q90, coverage


def hero_chart(x, realized, q10, q50, q90, coverage):
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=120)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.fill_between(x, q10, q90, color=TEAL_FILL, alpha=0.16,
                    label="80% interval")
    ax.plot(x, q50, color=TEAL_LINE, lw=1.9, label="forecast median")
    ax.plot(x, realized, color=INK, lw=0.9, marker="o", ms=2.6,
            markerfacecolor=INK, label="realized range")

    ax.set_title(
        f"RangeCast - EURUSD next-day range, out-of-sample\n"
        f"80% bands contained {coverage:.0f}% of these {len(x)} days",
        fontsize=13, color=INK, loc="left", pad=12)
    ax.set_ylabel("daily range (% of price)", fontsize=10, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#d8d6cf")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
    ax.margins(x=0.01)
    fig.tight_layout()
    path = os.path.join(ASSETS, "forecast_eurusd.png")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def social_preview(x, realized, q10, q50, q90):
    bg = "#0d1117"
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor(bg)

    fig.text(0.06, 0.80, "RangeCast", fontsize=58, color="white", weight="bold")
    fig.text(0.06, 0.685,
             "Forecasting the one thing in markets that's actually predictable:",
             fontsize=20, color="#c9d1d9")
    fig.text(0.06, 0.615, "tomorrow's trading range.",
             fontsize=20, color="#c9d1d9")

    chips = ["R² up to 0.58 out-of-sample",
             "80% bands, 78-80% real coverage",
             "forex · equities · crypto"]
    left, right, gap = 0.06, 0.94, 0.03
    width = (right - left - gap * (len(chips) - 1)) / len(chips)
    for i, text in enumerate(chips):
        cx = left + i * (width + gap)
        box = FancyBboxPatch((cx, 0.47), width, 0.072,
                             boxstyle="round,pad=0.006,rounding_size=0.02",
                             transform=fig.transFigure, facecolor="#163d33",
                             edgecolor=TEAL_FILL, linewidth=1.2)
        fig.add_artist(box)
        fig.text(cx + width / 2, 0.506, text, fontsize=13.5, color="#7fe3c4",
                 ha="center", va="center")

    ax = fig.add_axes([0.06, 0.08, 0.88, 0.30])
    ax.set_facecolor(bg)
    ax.fill_between(x, q10, q90, color=TEAL_FILL, alpha=0.22)
    ax.plot(x, q50, color="#7fe3c4", lw=1.6)
    ax.plot(x, realized, color="#8b949e", lw=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.margins(x=0.01)

    path = os.path.join(ASSETS, "social_preview.png")
    fig.savefig(path, facecolor=bg)
    plt.close(fig)
    return path


def main():
    os.makedirs(ASSETS, exist_ok=True)
    x, realized, q10, q50, q90, coverage = out_of_sample()
    p1 = hero_chart(x, realized, q10, q50, q90, coverage)
    p2 = social_preview(x, realized, q10, q50, q90)
    print(f"Wrote {p1}")
    print(f"Wrote {p2}")
    print(f"Out-of-sample 80% coverage on shown window: {coverage:.1f}%")


if __name__ == "__main__":
    main()
