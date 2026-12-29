"""Series 27: A-share (SSE Composite) cost sensitivity and break-even.

Reads the archived 184 non-overlapping 20-trading-day windows
(ashare_seg_paths.pkl / ashare_dist.csv) and the SSE daily closes. No new
inference, training or parameter search.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path.home() / "Documents/deepseek-harness/default-workspace/kronos_data"
SERIES = Path.home() / "Documents/Codex/2026-10-14/z/kronos-research/outputs/kronos-series-20261227"
OUT = SERIES / "27_ashare"

FEE_BP = 2.5      # commission per side, ETF-style
SLIP_BP = 5.0     # slippage per side
STAMP_BP = 5.0    # stamp duty, sell side only, stocks
HOLD_TD = 20      # trading days held
TD_YEAR = 244


def load():
    segs = pickle.load(open(SRC / "ashare_seg_paths.pkl", "rb"))
    dist = pd.read_csv(SRC / "ashare_dist.csv", parse_dates=["anchor"])
    px = pd.read_csv(SRC / "ashare_000001_1d.csv", parse_dates=["timestamp"])
    cal = px.timestamp.dt.normalize().reset_index(drop=True)
    close = px.close.to_numpy(dtype=float)
    pos = {d: i for i, d in enumerate(cal)}

    rows = []
    for seg, (_, d) in zip(segs, dist.iterrows()):
        i = pos[seg["anchor"].normalize()]
        if i + 1 + HOLD_TD >= len(close):
            continue  # not enough forward candles for the t+1 convention
        rows.append(dict(
            anchor=seg["anchor"], year=int(seg["anchor"].year),
            entry=close[i + 1], exit=close[i + 1 + HOLD_TD],
            px_cc=seg["px"], exit_cc=close[i + HOLD_TD],
            mean_fc=float(seg["pred"][-1]), q05=float(d.q05), q50=float(d.q50), q95=float(d.q95),
        ))
    t = pd.DataFrame(rows)
    t["act_cc"] = t.exit_cc / t.px_cc - 1          # archived close-to-close return
    t["act"] = t.exit / t.entry - 1                 # t+1 close entry, 20 trading days
    return t


def net_long(entry, exit_, fee=FEE_BP, slip=SLIP_BP, stamp=0.0, carry=0.0):
    f, s, st = np.asarray(fee) / 1e4, np.asarray(slip) / 1e4, np.asarray(stamp) / 1e4
    ratio = np.asarray(exit_) / np.asarray(entry)
    return 100.0 * (ratio * (1 - s) * (1 - f) * (1 - st) - (1 + s) * (1 + f) - carry)


def net_short(entry, exit_, fee=FEE_BP, slip=SLIP_BP, stamp=0.0, carry=0.0):
    f, s, st = np.asarray(fee) / 1e4, np.asarray(slip) / 1e4, np.asarray(stamp) / 1e4
    ratio = np.asarray(exit_) / np.asarray(entry)
    return 100.0 * ((1 - s) * (1 - f) * (1 - st) - ratio * (1 + s) * (1 + f) - carry)


def summarise(v):
    v = np.asarray(v, dtype=float)
    sd = v.std(ddof=1) if len(v) > 1 else float("nan")
    return dict(trades=len(v), mean=float(v.mean()), median=float(np.median(v)),
                win=float((v > 0).mean()), std=float(sd),
                t=float(v.mean() / (sd / np.sqrt(len(v)))) if len(v) > 1 and sd > 0 else float("nan"))


def drop_best(v, k):
    v = np.asarray(v, dtype=float)
    return np.sort(v)[:-k] if len(v) > k else v[:0]


def breakeven(entry, exit_, side, carry=0.0, stamp=0.0, lo=0.0, hi=4000.0):
    """Round-trip cost in bp (fee + slip split evenly per side) that zeros the mean."""
    def mean_at(rt):
        per_bp = rt / 2
        fn = net_long if side == "long" else net_short
        return float(fn(entry, exit_, fee=per_bp, slip=0.0, stamp=stamp, carry=carry).mean())

    if mean_at(lo) <= 0:
        return 0.0
    if mean_at(hi) > 0:
        return float("inf")
    for _ in range(200):
        mid = (lo + hi) / 2
        if mean_at(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def breakeven_carry(entry, exit_, side, stamp=0.0, lo=-2.0, hi=2.0):
    """Annualised carry (fraction) that zeros the mean at the base cost."""
    def mean_at(r):
        carry = r * HOLD_TD / TD_YEAR
        fn = net_long if side == "long" else net_short
        return float(fn(entry, exit_, carry=carry).mean())

    if mean_at(lo) <= 0:
        return float("-inf")
    if mean_at(hi) > 0:
        return float("inf")
    for _ in range(200):
        mid = (lo + hi) / 2
        if mean_at(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = load()
    t.to_csv(OUT / "windows.csv", index=False, date_format="%Y-%m-%d")

    fc = t.mean_fc
    masks = {
        "long_when_up": ("long", lambda g: g[g.mean_fc > 0]),
        "short_when_down": ("short", lambda g: g[g.mean_fc < 0]),
        "long_when_up_median": ("long", lambda g: g[g.q50 > 0]),
        "short_when_down_median": ("short", lambda g: g[g.q50 < 0]),
        "always_long": ("long", lambda g: g),
        "always_short": ("short", lambda g: g),
        "sign_follow": ("sign", lambda g: g),
    }
    schemes = {k: (side, fn(t)) for k, (side, fn) in masks.items()}

    be_rows, grid_rows = [], []
    for name, (side, sub) in schemes.items():
        if side == "sign":
            up = (fc[sub.index] > 0).to_numpy()
            v = np.where(up, net_long(sub.entry, sub.exit), net_short(sub.entry, sub.exit))
            entry, exit_ = sub.entry.to_numpy(), sub.exit.to_numpy()
            gross = np.where(up, 100 * (exit_ / entry - 1), 100 * (1 - exit_ / entry))
            be = float("nan")
        else:
            fn = net_long if side == "long" else net_short
            v = fn(sub.entry, sub.exit)
            entry, exit_ = sub.entry.to_numpy(), sub.exit.to_numpy()
            gross = 100 * (exit_ / entry - 1) if side == "long" else 100 * (1 - exit_ / entry)
            be = breakeven(entry, exit_, side)
        order = np.argsort(v)
        row = dict(scheme=name, side=side, start=t.anchor.min().date().isoformat(),
                   end=t.anchor.max().date().isoformat())
        row.update({f"gross_{k}": val for k, val in summarise(gross).items()})
        row.update({f"net_{k}": val for k, val in summarise(v).items()})
        row["be_roundtrip_bp"] = be
        row["be_roundtrip_stock_bp"] = breakeven(entry, exit_, side, stamp=STAMP_BP) if side != "sign" else float("nan")
        row["be_carry_annual"] = breakeven_carry(entry, exit_, side) if side != "sign" else float("nan")
        row["drop1_mean"] = float(drop_best(v, 1).mean()) if len(v) > 1 else float("nan")
        row["drop5_mean"] = float(drop_best(v, 5).mean()) if len(v) > 5 else float("nan")
        row["drop5_bp"] = breakeven(entry[order[:-5]], exit_[order[:-5]], side) if side != "sign" and len(v) > 5 else float("nan")
        be_rows.append(row)

        for fee, slip, stamp, label in [(FEE_BP, SLIP_BP, 0.0, "etf"), (FEE_BP, SLIP_BP, STAMP_BP, "stock"),
                                        (0.0, 0.0, 0.0, "zero")]:
            if side == "sign":
                vv = np.where(fc[sub.index] > 0, net_long(sub.entry, sub.exit, fee, slip, stamp),
                              net_short(sub.entry, sub.exit, fee, slip, stamp))
            else:
                fn = net_long if side == "long" else net_short
                vv = fn(sub.entry, sub.exit, fee, slip, stamp)
            grid_rows.append(dict(scheme=name, cost=label, roundtrip_bp=2 * (fee + slip) + stamp, **summarise(vv)))

    be = pd.DataFrame(be_rows)
    be.to_csv(OUT / "breakeven.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(OUT / "grid.csv", index=False)

    # --- magnitude terciles -------------------------------------------------
    mag_rows = []
    for side, sub, fn in [("long", t[fc > 0], net_long), ("short", t[fc < 0], net_short)]:
        sub = sub.copy()
        sub["mag"] = (sub.mean_fc.abs() * 100).round(4)
        sub["tier"] = pd.qcut(sub.mag.rank(method="first"), 3, labels=["weak", "mid", "strong"])
        for tier, g in sub.groupby("tier", observed=True):
            mag_rows.append(dict(side=side, tier=tier, n=len(g), mean_mag=float(g.mag.mean()),
                                 actual_mean=100 * float((g.exit / g.entry - 1).mean()),
                                 net_mean=float(fn(g.entry, g.exit).mean()), win=float((fn(g.entry, g.exit) > 0).mean())))
        corr = float(np.corrcoef(sub.mag, 100 * (sub.exit / sub.entry - 1))[0, 1]) if len(sub) > 2 else float("nan")
        mag_rows.append(dict(side=side, tier="corr", n=len(sub), mean_mag=float("nan"),
                             actual_mean=float("nan"), net_mean=corr, win=float("nan")))
    pd.DataFrame(mag_rows).to_csv(OUT / "magnitude.csv", index=False)

    # --- time split -----------------------------------------------------------
    split_rows = []
    mid_year = 2019
    groups = {"all": t, f"le{mid_year - 1}": t[t.year < mid_year], f"ge{mid_year}": t[t.year >= mid_year],
              "finetune_holdout_2024_05+": t[t.anchor >= "2024-05-01"]}
    for gname, g in groups.items():
        for name, (side, pick) in masks.items():
            if side == "sign":
                continue
            sub = pick(g)
            fn = net_long if side == "long" else net_short
            v = fn(sub.entry, sub.exit) if len(sub) else np.array([])
            base = fn(g.entry, g.exit) if len(g) else np.array([])
            split_rows.append(dict(group=gname, scheme=name, n=len(sub),
                                   net_mean=float(v.mean()) if len(v) else float("nan"),
                                   win=float((v > 0).mean()) if len(v) else float("nan"),
                                   base_n=len(g), base_mean=float(base.mean()) if len(base) else float("nan")))
    pd.DataFrame(split_rows).to_csv(OUT / "split.csv", index=False)

    # --- forecast quality -----------------------------------------------------
    act = 100 * t.act.values
    fcm = 100 * fc.values
    q = dict(
        windows=int(len(t)), first=t.anchor.min().date().isoformat(), last=t.anchor.max().date().isoformat(),
        gap_trading_days=HOLD_TD,
        dir_hit_mean=int((np.sign(fcm) == np.sign(act)).sum()), dir_hit_median=int((np.sign(100 * t.q50) == np.sign(act)).sum()),
        corr_mean_fc=float(np.corrcoef(fcm, act)[0, 1]),
        mape_mean=float(np.abs(fcm - act).mean()),
        mape_flat=float(np.abs(act).mean()),
        up_share_actual=float((act > 0).mean()), up_share_forecast=float((fcm > 0).mean()),
        mean_actual=float(act.mean()), median_actual=float(np.median(act)),
        interval_q05_q95_coverage=float(((act >= 100 * t.q05) & (act <= 100 * t.q95)).mean()),
        mean_width=float((100 * (t.q95 - t.q05)).mean()),
    )
    protocol = dict(
        source_files=[str(SRC / "ashare_seg_paths.pkl"), str(SRC / "ashare_dist.csv"), str(SRC / "ashare_000001_1d.csv")],
        model="Kronos-mini, 8 samples per window, daily SSE Composite, 20 trading-day horizon (archived early study)",
        entry="close of the trading day after the anchor", hold_trading_days=HOLD_TD,
        base_cost_bp=dict(fee_per_side=FEE_BP, slippage_per_side=SLIP_BP, stamp_duty_sell_stock=STAMP_BP),
        notes="Archived forecasts only. Historical labels were already examined in earlier studies; all figures are descriptive.",
        limitations=["Index level only; no stock-level costs, impact or borrow model.",
                     "Short side is a price proxy; index futures basis and margin are a carry parameter.",
                     "Overlapping pre-training coverage unknown.", "Single market, single index."],
        forecast_quality=q,
    )
    json.dump(protocol, open(OUT / "protocol.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    cols = ["scheme", "side", "gross_trades", "gross_mean", "gross_win", "net_mean", "net_win", "net_t",
            "be_roundtrip_bp", "be_roundtrip_stock_bp", "be_carry_annual", "drop1_mean", "drop5_mean", "drop5_bp"]
    print(be[cols].round(3).to_string(index=False))
    print()
    print(pd.DataFrame(mag_rows).round(3).to_string(index=False))
    print()
    print(pd.DataFrame(split_rows).round(3).to_string(index=False))
    print()
    print(json.dumps(q, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
