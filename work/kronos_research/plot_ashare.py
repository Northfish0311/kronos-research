"""Plot cumulative net per-window P&L for the archived A-share windows (series 27)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path.home() / "Documents/Codex/2026-10-14/z/kronos-research/outputs/kronos-series-20261227/27_ashare"
FEE, SLIP = 2.5, 5.0


def net_long(r):
    return 100 * ((1 + r) * (1 - SLIP / 1e4) * (1 - FEE / 1e4) - (1 + SLIP / 1e4) * (1 + FEE / 1e4))


def net_short(r):
    return 100 * ((1 - SLIP / 1e4) * (1 - FEE / 1e4) - (1 + r) * (1 + SLIP / 1e4) * (1 + FEE / 1e4))


def main():
    t = pd.read_csv(OUT / "windows.csv", parse_dates=["anchor"]).sort_values("anchor").reset_index(drop=True)
    r = t.act.to_numpy()
    up = t.mean_fc.to_numpy() > 0
    zero = np.zeros(len(t))

    series = {
        "always long (183 windows)": net_long(r),
        "long only when forecast up (89, flat otherwise)": np.where(up, net_long(r), zero),
        "follow forecast sign (long/short)": np.where(up, net_long(r), net_short(r)),
        "always short (183 windows)": net_short(r),
    }
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for label, v in series.items():
        ax.plot(t.anchor, np.cumsum(v), linewidth=1.8, label=label)
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xlabel("window anchor date")
    ax.set_ylabel("cumulative net P&L, sum over 20-trading-day windows (% of notional)")
    ax.set_title("SSE Composite, archived Kronos-mini 20-day forecasts, 183 non-overlapping windows\n"
                 "ETF-style cost 15 bp round trip, fixed notional, no compounding")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "cumulative.png", dpi=150)
    print("saved", OUT / "cumulative.png")


if __name__ == "__main__":
    main()
