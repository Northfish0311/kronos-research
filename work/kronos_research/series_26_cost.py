# -*- coding: utf-8 -*-
"""Study 26. Cost sensitivity and break-even for the archived short simulations.

No new inference, no training, no orders. Every trade is rebuilt from the entry and
exit prices already stored by studies 21, 23 and 25, so any fee, slippage and
carry assumption can be re-scored without touching the frozen forecasts.

Short payoff in percent of fixed notional, entry P and exit Q:
    net = 100 * ((1-s)(1-f) - (Q/P)(1+s)(1+f) - r * hours / 8760)
with per-side slippage s, per-side fee f and an annualised carry rate r. Positive r
is a cost paid by the short (spot borrow); negative r is carry received by the short
(perpetual funding when the rate is positive for longs). The archived studies use
f = 10 bp and s = 5 bp per side with r = 0, which reproduces their net columns to
floating-point precision. Carry is charged on notional for the holding period and is a linear
approximation, not an exchange fee schedule.
"""
from pathlib import Path
from hashlib import sha256
import json
import math

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SERIES = ROOT / "outputs/kronos-series-20261227"
OUT = SERIES / "26_cost"

FEE_BP = 10.0      # archived per-side fee
SLIP_BP = 5.0      # archived per-side slippage
HOURS = 119.0      # t+1 close entry to t+120 close exit
YEAR_HOURS = 8760.0


def net_pct(entry, exit_, fee_bp=FEE_BP, slip_bp=SLIP_BP, rate_annual=0.0, hours=HOURS):
    f = np.asarray(fee_bp, dtype=float) / 1e4
    s = np.asarray(slip_bp, dtype=float) / 1e4
    ratio = np.asarray(exit_, dtype=float) / np.asarray(entry, dtype=float)
    gross = (1 - s) * (1 - f) - ratio * (1 + s) * (1 + f)
    carry = rate_annual * np.asarray(hours, dtype=float) / YEAR_HOURS
    return 100.0 * (gross - carry)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def barrier_hours(hour, at_open):
    """Entry at t+1 close. Intrabar hits use the latest possible fill within their bar."""
    if not (2 <= hour <= HOURS + 1) or not isinstance(at_open, (bool, np.bool_)):
        raise ValueError(f"Invalid exit candle: {hour}, at_open={at_open}")
    return float(hour - (2 if at_open else 1))


def load_trades():
    """Return one row per simulated short: scheme, source, issue time, entry, exit, hours."""
    rows = []

    seeds = pd.read_csv(SERIES / "23_seeds/windows.csv")
    for label, col in [("S23_ETH_1024_batch64", "s0"), ("S23_ETH_1024_pooled192", "pooled3"),
                       ("S23_ETH_400_batch64", "raw400")]:
        sub = seeds[seeds[col] < seeds.anchor]
        for r in sub.itertuples():
            rows.append((label, "23_seeds", r.issued_at, r.entry, r.actual, HOURS))
    for r in seeds.itertuples():
        rows.append(("S23_ETH_1024_always_short", "23_seeds", r.issued_at, r.entry, r.actual, HOURS))

    monthly = pd.read_csv(SERIES / "25_monthly_seeds/windows.csv")
    clean = monthly[monthly.overlap_16_18 == 0]
    for asset in ("ETHUSDT", "BTCUSDT"):
        for lookback in (400, 1024):
            sub = clean[(clean.asset == asset) & (clean.lookback == lookback)]
            for label, col in [(f"M46_{asset[:3]}_{lookback}_batch64", "s0"),
                               (f"M46_{asset[:3]}_{lookback}_pooled192", "pooled3")]:
                pick = sub[sub[col] < sub.anchor]
                for r in pick.itertuples():
                    rows.append((label, "25_monthly_seeds", r.issued_at, r.entry, r.actual, HOURS))
            for r in sub.itertuples():
                rows.append((f"M46_{asset[:3]}_{lookback}_always_short", "25_monthly_seeds",
                             r.issued_at, r.entry, r.actual, HOURS))

    barriers = pd.read_csv(SERIES / "21_barriers/windows.csv")
    barriers = barriers[barriers.bound == "conservative"]
    for rule in ("hold", "stop2", "stop2_take2", "stop2_take3"):
        sub = barriers[(barriers.rule == rule) & (barriers.raw1024 < barriers.anchor)]
        for r in sub.itertuples():
            rows.append((f"BAR_ETH_1024_{rule}", "21_barriers", r.issued_at, r.entry, r.exit,
                         barrier_hours(r.hour, r.at_open)))

    frame = pd.DataFrame(rows, columns=["scheme", "source", "issued_at", "entry", "exit", "hours"])
    frame["gross_pct"] = 100.0 * (1 - frame.exit / frame.entry)
    frame["archived_net_pct"] = net_pct(frame.entry, frame.exit, hours=frame.hours)
    return frame


def summarise(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0:
        return dict(trades=0)
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    return dict(
        trades=n,
        mean_pct=float(v.mean()),
        median_pct=float(np.median(v)),
        sd_pct=sd,
        t_naive=float(v.mean() * math.sqrt(n) / sd) if sd > 0 else float("nan"),
        wins=int((v > 0).sum()),
        win_rate=float((v > 0).mean()),
        avg_win_pct=float(v[v > 0].mean()) if (v > 0).any() else float("nan"),
        avg_loss_pct=float(v[v <= 0].mean()) if (v <= 0).any() else float("nan"),
        best_pct=float(v.max()),
        worst_pct=float(v.min()),
        total_pct=float(v.sum()),
    )


def drop_best(values, k):
    v = np.sort(np.asarray(values, dtype=float))
    return v[: len(v) - k] if len(v) > k else v[:0]


def drop_worst(values, k):
    v = np.sort(np.asarray(values, dtype=float))
    return v[k:] if len(v) > k else v[:0]


def breakeven_roundtrip(entry, exit_, rate_annual=0.0, hours=HOURS, max_bp=2000.0):
    """Round-trip cost in bp that sets the mean net to zero, split evenly per side."""
    def mean_at(c_bp):
        return float(net_pct(entry, exit_, fee_bp=c_bp / 4, slip_bp=c_bp / 4,
                             rate_annual=rate_annual, hours=hours).mean())

    if mean_at(0.0) <= 1e-12:  # percent, tolerates roundoff on exactly offsetting trades
        return 0.0
    lo, hi = 0.0, max_bp
    if mean_at(hi) > 0:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        if mean_at(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def breakeven_rate(entry, exit_, fee_bp=FEE_BP, slip_bp=SLIP_BP, hours=HOURS):
    """Solve the linear carry equation for the annual rate, with no +/-100% cap."""
    mean_hours = float(np.mean(hours))
    if mean_hours == 0:
        return float("nan")  # No exposure to carry, hence no unique rate.
    base = net_pct(entry, exit_, fee_bp=fee_bp, slip_bp=slip_bp, hours=hours)
    return float(base.mean()) / 100 * YEAR_HOURS / mean_hours


def eth_diagnostics(frame):
    """Relate first-batch bearish forecasts to signed and absolute post-entry moves."""
    votes = frame[["s0", "s1", "s2"]].lt(frame.anchor, axis=0)
    sub = frame.loc[votes.s0]
    fc = 100 * (sub.s0 / sub.anchor - 1)
    move = 100 * (sub.actual / sub.entry - 1)
    ranks = fc.sort_values(kind="stable").index.to_numpy()
    groups = []
    for band, ids in zip(("strong", "medium", "weak"), np.array_split(ranks, 3)):
        groups.append(dict(band=band, trades=len(ids), forecast_pct=float(fc.loc[ids].mean()),
                           move_pct=float(move.loc[ids].mean()),
                           absolute_move_pct=float(move.loc[ids].abs().mean())))
    return dict(dates=len(frame), batch_disagreements=int((votes.any(axis=1) != votes.all(axis=1)).sum()),
                pooled_direction_changes=int((votes.s0 != (frame.pooled3 < frame.anchor)).sum()),
                signed_correlation=float(fc.corr(move)),
                absolute_correlation=float(fc.abs().corr(move.abs())), groups=groups)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trades = load_trades()
    csv_options = dict(index=False, lineterminator="\r\n")
    trades.to_csv(OUT / "trades.csv", **csv_options)

    schemes = sorted(trades.scheme.unique())
    grid_rows, be_rows = [], []

    cost_points = [(0, 0), (2.5, 2.5), (5, 5), (5, 2.5), (7.5, 7.5), (10, 5),
                   (10, 10), (15, 10), (20, 10), (25, 15)]
    rate_points = [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20, 0.50]

    # The archived cost at zero carry is shared by both sweeps.
    points = dict.fromkeys([(f, s, 0.0) for f, s in cost_points]
                           + [(FEE_BP, SLIP_BP, r) for r in rate_points])
    for scheme in schemes:
        sub = trades[trades.scheme == scheme]
        entry, exit_ = sub.entry.to_numpy(), sub.exit.to_numpy()
        hours = sub.hours.to_numpy()

        for fee_bp, slip_bp, rate in points:
            v = net_pct(entry, exit_, fee_bp=fee_bp, slip_bp=slip_bp, rate_annual=rate, hours=hours)
            row = dict(scheme=scheme, fee_bp=fee_bp, slip_bp=slip_bp,
                       roundtrip_bp=2 * (fee_bp + slip_bp), rate_annual=rate)
            row.update(summarise(v))
            row["drop1_pct"] = float(drop_best(v, 1).mean()) if len(v) > 1 else float("nan")
            row["drop5_pct"] = float(drop_best(v, 5).mean()) if len(v) > 5 else float("nan")
            row["worst1_removed_pct"] = float(drop_worst(v, 1).mean()) if len(v) > 1 else float("nan")
            grid_rows.append(row)

        v0 = net_pct(entry, exit_, fee_bp=0, slip_bp=0, hours=hours)
        base = net_pct(entry, exit_, hours=hours)
        order = np.argsort(base)
        keep1 = order[:-1] if len(order) > 1 else order
        keep5 = order[:-5] if len(order) > 5 else order[:0]

        def win_stats(v):
            win, loss = v[v > 0], v[v <= 0]
            if len(win) == 0 or len(loss) == 0:
                return float("nan"), float("nan"), float("nan")
            aw, al = float(win.mean()), float(loss.mean())
            return float(len(win) / len(v)), aw, float(-al / (aw - al))

        gross_wr, gross_aw, gross_be_wr = win_stats(v0)
        net_wr, net_aw, net_be_wr = win_stats(base)

        be_rows.append(dict(
            scheme=scheme,
            trades=len(sub),
            mean_hours=float(hours.mean()),
            gross_mean_pct=float(v0.mean()),
            archived_mean_pct=float(base.mean()),
            cost_drag_pp=float(v0.mean() - base.mean()),
            gross_win_rate=gross_wr,
            gross_avg_win_pct=gross_aw,
            gross_breakeven_win_rate=gross_be_wr,
            net_win_rate=net_wr,
            net_avg_win_pct=net_aw,
            net_breakeven_win_rate=net_be_wr,
            be_roundtrip_bp=breakeven_roundtrip(entry, exit_, hours=hours),
            be_roundtrip_bp_r5=breakeven_roundtrip(entry, exit_, rate_annual=0.05, hours=hours),
            be_roundtrip_bp_r10=breakeven_roundtrip(entry, exit_, rate_annual=0.10, hours=hours),
            be_roundtrip_drop1_bp=breakeven_roundtrip(entry[keep1], exit_[keep1], hours=hours[keep1]),
            be_roundtrip_drop5_bp=breakeven_roundtrip(entry[keep5], exit_[keep5], hours=hours[keep5])
            if len(keep5) else float("nan"),
            be_rate_annual=breakeven_rate(entry, exit_, hours=hours),
            drop1_pct=float(drop_best(base, 1).mean()) if len(sub) > 1 else float("nan"),
            drop5_pct=float(drop_best(base, 5).mean()) if len(sub) > 5 else float("nan"),
            worst1_removed_pct=float(drop_worst(base, 1).mean()) if len(sub) > 1 else float("nan"),
        ))

    grid = pd.DataFrame(grid_rows)
    grid.to_csv(OUT / "grid.csv", **csv_options)
    be = pd.DataFrame(be_rows)
    be.to_csv(OUT / "breakeven.csv", **csv_options)

    # Entry delay: the archived trades enter at the t+1 close, the signal is issued at t.
    seeds = pd.read_csv(SERIES / "23_seeds/windows.csv")
    monthly = pd.read_csv(SERIES / "25_monthly_seeds/windows.csv")
    clean = monthly[monthly.overlap_16_18 == 0]
    delay = []
    for name, frame, mask in [
        ("ETH_1024_batch64_53dates", seeds, seeds.s0 < seeds.anchor),
        ("ETH_1024_all_53dates", seeds, pd.Series(True, index=seeds.index)),
        ("ETH_monthly_46dates", clean[(clean.asset == "ETHUSDT") & (clean.lookback == 1024)],
         pd.Series(True, index=clean[(clean.asset == "ETHUSDT") & (clean.lookback == 1024)].index)),
        ("BTC_monthly_46dates", clean[(clean.asset == "BTCUSDT") & (clean.lookback == 1024)],
         pd.Series(True, index=clean[(clean.asset == "BTCUSDT") & (clean.lookback == 1024)].index)),
    ]:
        sub = frame[mask]
        drift = 100.0 * (sub.anchor - sub.entry) / sub.anchor  # positive = short entered worse
        delay.append(dict(group=name, dates=len(sub),
                          mean_drift_pct=float(drift.mean()),
                          median_drift_pct=float(drift.median()),
                          sd_pct=float(drift.std(ddof=1)),
                          p10_pct=float(np.percentile(drift, 10)),
                          p90_pct=float(np.percentile(drift, 90)),
                          worse_for_short_pct=float((drift > 0).mean() * 100),
                          mean_abs_pct=float(drift.abs().mean())))
    pd.DataFrame(delay).to_csv(OUT / "delay.csv", **csv_options)

    protocol = dict(
        name="26. Cost sensitivity and break-even for archived short simulations",
        date="2026-12-29",
        revision="2026-12-30",
        scope=("Retrospective re-scoring of already published short simulations. No new "
                "inference, training, parameter search, orders or change to any archived "
                "forecast, ledger or paper result."),
        sources={name: digest(SERIES / name) for name in [
            "23_seeds/windows.csv", "25_monthly_seeds/windows.csv", "21_barriers/windows.csv"]},
        formula="net% = 100 * ((1-s)(1-f) - (Q/P)(1+s)(1+f) - r * hours / 8760)",
        archived_assumptions=dict(fee_bp_per_side=FEE_BP, slippage_bp_per_side=SLIP_BP,
                                  carry_rate_annual=0.0, holding_hours=HOURS),
        barrier_hours=("Entry at t+1 close. Exit candle h: h-2 hours for open fills, "
                       "h-1 for expiry or an intrabar hit (upper bound on elapsed time)."),
        carry_note=("Carry is a linear annualised rate on notional for the holding period. "
                    "Positive r is paid by the short (spot borrow); negative r is received "
                    "by the short (perpetual funding). No exchange schedule, funding history "
                    "or borrow quote was fetched; replace r with the account's real rate."),
        cost_grid=dict(cost_points_bp=cost_points, rate_points_annual=rate_points),
        break_even=("Round-trip cost in bp that sets the mean net to zero, split evenly "
                     "between fee and slippage per side, solved by bisection. Zero if no "
                     "positive cost is feasible. Annual carry rate = mean net percent at zero "
                     "carry * 8760 / (100 * mean hours), with no clipping."),
        eth_1024={
            "23_seeds": eth_diagnostics(seeds),
            "25_monthly_seeds": eth_diagnostics(clean[(clean.asset == "ETHUSDT") & (clean.lookback == 1024)]),
        },
        sample_notes=("23_seeds uses the 53 study-23 dates; 25_monthly_seeds uses only the "
                      "46 dates with overlap_16_18 == 0; 21_barriers uses the conservative "
                      "bound with the raw1024 bearish signal. All historical labels were "
                      "already examined in earlier studies, so every figure is descriptive."),
        limitations=["No borrow, funding, basis, liquidation or market impact model.",
                     "Fixed notional, no compounding, spot price proxies only.",
                     "Overlapping five-day windows and reused labels; no independence claim.",
                     "Small samples; break-even values move with a single trade."],
    )
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2),
                                       encoding="utf-8", newline="\r\n")

    print(be.round(4).to_string(index=False))
    print()
    print(pd.DataFrame(delay).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
