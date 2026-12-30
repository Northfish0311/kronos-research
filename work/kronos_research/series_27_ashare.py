"""Series 27: A-share (SSE Composite) cost sensitivity and break-even.

Re-score the published forecast and execution windows without the original
pickle, local price history, new inference, training or parameter search.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SERIES = Path(__file__).resolve().parents[2] / "outputs/kronos-series-20261227"
OUT = SERIES / "27_ashare"

FEE_BP = 2.5      # commission per side, ETF-style
SLIP_BP = 5.0     # slippage per side
STAMP_BP = 5.0    # stamp duty, sell side only, stocks
HOLD_TD = 20      # trading days held
TD_YEAR = 244


def load():
    def read(name, dates):
        data = pd.read_csv(OUT / name, parse_dates=dates, float_precision="round_trip")
        if data.isna().any().any() or not np.isfinite(data.drop(columns=dates)).all().all():
            raise ValueError(f"{name} contains missing or invalid data")
        return data.set_index("anchor", verify_integrity=True).sort_index()

    f = read("forecast.csv", ["anchor", "due"])
    t = read("windows.csv", ["anchor"])
    # The final forecast matures at the last close. Its delayed exit is unavailable.
    if (len(f) != 184 or not t.index.equals(f.index[:-1])
            or not pd.DatetimeIndex(f.due.iloc[:-1]).equals(f.index[1:])
            or not (f.due > f.index).all()):
        raise ValueError("Expected 184 contiguous forecast periods and 183 delayed executions")
    if not ((f.q05 <= f.q50) & (f.q50 <= f.q95) & (f.vol_lo <= f.vol_hi) & (f.act_cc > -1)).all():
        raise ValueError("Invalid return or interval")
    if not (t.year == t.index.year).all() or (t[["entry", "exit", "px_cc", "exit_cc"]] <= 0).any().any():
        raise ValueError("Invalid execution year or price")
    for key in ("mean_fc", "q05", "q50", "q95", "act_cc"):
        np.testing.assert_allclose(t[key], f.loc[t.index, key], rtol=0, atol=1e-12)
    np.testing.assert_allclose(t.act_cc, t.exit_cc / t.px_cc - 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(t.act, t.exit / t.entry - 1, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(t.exit.iloc[:-1], t.entry.iloc[1:])
    np.testing.assert_array_equal(t.exit_cc.iloc[:-1], t.px_cc.iloc[1:])
    return f.reset_index(), t.reset_index()


def score_forecasts(f):
    """Return inputs are fractions. Price MAPE uses the realised endpoint price."""
    y = f.act_cc
    err = (f.mean_fc - y).abs()
    return dict(
        windows=len(f), first=f.anchor.min().date().isoformat(), last=f.anchor.max().date().isoformat(),
        last_due=f.due.max().date().isoformat(), gap_trading_days=HOLD_TD,
        dir_hit_mean=int((np.sign(f.mean_fc) == np.sign(y)).sum()),
        dir_hit_median=int((np.sign(f.q50) == np.sign(y)).sum()),
        dir_hit_always_up=int((y > 0).sum()), corr_mean_fc=float(f.mean_fc.corr(y)),
        mape_mean=float(100 * (err / (1 + y)).mean()), mape_flat=float(100 * (y.abs() / (1 + y)).mean()),
        mae_mean_pp=float(100 * err.mean()), mae_flat_pp=float(100 * y.abs().mean()),
        up_share_actual=float((y > 0).mean()), up_share_forecast=float((f.mean_fc > 0).mean()),
        mean_actual=float(100 * y.mean()), median_actual=float(100 * y.median()),
        interval_q05_q95_coverage=float(y.between(f.q05, f.q95).mean()),
        mean_width=float(100 * (f.q95 - f.q05).mean()),
        vol_coverage=float(y.between(f.vol_lo, f.vol_hi).mean()),
        vol_width=float(100 * (f.vol_hi - f.vol_lo).mean()),
    )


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


def breakeven_carry(entry, exit_, side, stamp=0.0):
    """Annualised carry (fraction) that zeros the mean at the base cost."""
    fn = net_long if side == "long" else net_short
    return float(fn(entry, exit_, stamp=stamp).mean()) / 100 * TD_YEAR / HOLD_TD


def main():
    forecasts, t = load()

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
        # Fixed notional and zero return on idle cash for every skipped period.
        row.update(periods=len(t), gross_period_mean=float(gross.sum() / len(t)),
                   net_period_mean=float(v.sum() / len(t)))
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
            grid_rows.append(dict(scheme=name, cost=label, roundtrip_bp=2 * (fee + slip) + stamp,
                                  **summarise(vv), period_mean=float(vv.sum() / len(t))))

    be = pd.DataFrame(be_rows)
    be.to_csv(OUT / "breakeven.csv", index=False, lineterminator="\n")
    pd.DataFrame(grid_rows).to_csv(OUT / "grid.csv", index=False, lineterminator="\n")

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
                             actual_mean=float("nan"), net_mean=float("nan"), win=float("nan"),
                             corr_mag_actual=corr))
    pd.DataFrame(mag_rows).to_csv(OUT / "magnitude.csv", index=False, lineterminator="\n")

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
                                   base_n=len(g), base_mean=float(base.mean()) if len(base) else float("nan"),
                                   period_mean=float(v.sum() / len(g)) if len(g) else float("nan")))
    pd.DataFrame(split_rows).to_csv(OUT / "split.csv", index=False, lineterminator="\n")

    # --- forecast quality -----------------------------------------------------
    q = score_forecasts(forecasts)
    protocol = dict(
        source_files=["forecast.csv", "windows.csv"],
        model="Kronos-mini, daily SSE Composite, 400 trading days of history, 20 trading days ahead",
        mean_samples=8, quantile_samples=16,
        forecast_target="anchor close to the close 20 trading days later",
        vol_interval="plus/minus 1.645 * sqrt(20) * population std of the last 20 daily log returns",
        units="Returns in fractions in inputs, MAPE in percent, MAE and interval widths in percentage points",
        period_mean="Fixed notional over all execution periods with zero return when idle",
        entry="close of the trading day after the anchor", hold_trading_days=HOLD_TD,
        base_cost_bp=dict(fee_per_side=FEE_BP, slippage_per_side=SLIP_BP, stamp_duty_sell_stock=STAMP_BP),
        notes="Archived forecasts only. Historical labels were already examined in earlier studies; all figures are descriptive.",
        limitations=["Index level only. No stock-level costs, impact or borrow model.",
                     "Short side is a price proxy. Index futures basis and margin are not modelled.",
                     "Overlapping pre-training coverage unknown.", "Single market, single index."],
        forecast_quality=q,
        execution_quality=dict(windows=len(t), dir_hit_mean=int((np.sign(fc) == np.sign(t.act)).sum())),
    )
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False)
                                       + "\n", encoding="utf-8", newline="\n")

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    cols = ["scheme", "side", "gross_trades", "gross_mean", "net_mean", "gross_period_mean", "net_period_mean",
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
