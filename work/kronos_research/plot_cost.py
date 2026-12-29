# -*- coding: utf-8 -*-
"""Plot mean net per trade against the round-trip cost for the archived short schemes.

Reads 26_cost/trades.csv and redraws the payoff with the same formula as
series_26_cost.py. Fee and slippage are split evenly per side, so a round-trip
cost of c bp means c/4 bp fee and c/4 bp slippage on each side.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/kronos-series-20261227/26_cost"

FEE_BP = 10.0
SLIP_BP = 5.0
YEAR_HOURS = 8760.0

SCHEMES = [
    ("S23_ETH_1024_batch64", "study 23 ETH 1024h, 64 paths (20 trades)"),
    ("S23_ETH_1024_pooled192", "study 23 ETH 1024h, 192 paths (20 trades)"),
    ("S23_ETH_400_batch64", "study 23 ETH 400h, 64 paths (23 trades)"),
    ("BAR_ETH_1024_stop2", "study 21 ETH 1024h with 2% stop (20 trades)"),
    ("S23_ETH_1024_always_short", "study 23 always short (53 trades)"),
    ("M46_ETH_1024_pooled192", "study 25 ETH 1024h, 46 clean dates (21 trades)"),
    ("M46_BTC_1024_pooled192", "study 25 BTC 1024h, 46 clean dates (25 trades)"),
]

REFERENCES = [
    (20.0, "perpetual taker 5 bp/side + 5 bp slip = 20 bp", 0.04),
    (30.0, "archived assumption: spot taker 10 bp/side + 5 bp slip = 30 bp", 0.30),
]


def net_pct(entry, exit_, roundtrip_bp, hours):
    side = roundtrip_bp / 4 / 1e4
    ratio = exit_ / entry
    return 100.0 * ((1 - side) * (1 - side) - ratio * (1 + side) * (1 + side))


def draw(trades, costs, path, title):
    fig, ax = plt.subplots(figsize=(10, 6))
    for scheme, label in SCHEMES:
        sub = trades[trades.scheme == scheme]
        if sub.empty:
            continue
        curve = [net_pct(sub.entry.to_numpy(), sub.exit.to_numpy(), c,
                         sub.hours.to_numpy()).mean() for c in costs]
        ax.plot(costs, curve, label=label, linewidth=1.8)

    ax.axhline(0, color="black", linewidth=0.9)
    for x, note, yfrac in REFERENCES:
        if x > costs[-1]:
            continue
        ax.axvline(x, color="grey", linestyle="--", linewidth=0.9)
        ax.text(x + 0.01 * costs[-1], yfrac, note, transform=ax.get_xaxis_transform(),
                rotation=90, va="bottom", ha="left", fontsize=8, color="dimgrey")

    ax.set_xlabel("round-trip cost (bp), fee and slippage split evenly per side")
    ax.set_ylabel("mean net per trade (% of notional)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("saved", path)


def main():
    trades = pd.read_csv(OUT / "trades.csv")
    draw(trades, np.linspace(0, 450, 181), OUT / "cost_curve.png",
         "Archived short simulations: mean net per trade vs trading cost\n"
         "spot price proxies, no borrow, funding, basis or liquidation")
    draw(trades, np.linspace(0, 60, 121), OUT / "cost_curve_zoom.png",
         "Realistic cost band only (0-60 bp round trip)\n"
         "the archived 30 bp assumption sits inside the achievable range")


if __name__ == "__main__":
    main()
