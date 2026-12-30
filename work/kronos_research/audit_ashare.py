"""Independent standard-library replay of study 27 from its two archived inputs."""
import csv
import hashlib
import json
import math
from datetime import date
from pathlib import Path
from statistics import correlation, fmean, median, stdev

# SHA-256 of the comma-separated ISO dates of 184 anchors and the last maturity.
# This protects the schedule even if both CSV files and their manifests change.
SCHEDULE = "59a6218c3f43e8855fdf844ba5e03d1c328dfaee5b43aa078a13f110f53495b3"


def rows(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(row, **expected):
    for key, value in expected.items():
        got = row[key]
        if isinstance(value, str):
            ok = got == value
        else:
            ok = math.isclose(float(got), value, rel_tol=1e-11, abs_tol=1e-10)
        assert ok, (row.get("anchor", row.get("scheme", "27")), key, got, value)


def sign(x):
    return (x > 0) - (x < 0)


def check_forecasts(folder, protocol):
    forecasts = rows(folder, "forecast.csv")
    trades = rows(folder, "windows.csv")
    assert (len(forecasts), len(trades)) == (184, 183)
    anchors = [r["anchor"] for r in forecasts]
    timeline = anchors + [forecasts[-1]["due"]]
    assert hashlib.sha256(",".join(timeline).encode("ascii")).hexdigest() == SCHEDULE
    assert [r["due"] for r in forecasts] == timeline[1:]
    assert [r["anchor"] for r in trades] == anchors[:-1]

    for r in forecasts:
        for k in ("q05", "q50", "q95", "mean_fc", "act_cc", "vol_lo", "vol_hi"):
            r[k] = float(r[k])
            assert math.isfinite(r[k])
        assert -1 < r["q05"] <= r["q50"] <= r["q95"]
        assert r["act_cc"] > -1 and r["mean_fc"] > -1
        assert r["vol_lo"] == -r["vol_hi"] <= 0

    for i, r in enumerate(trades):
        for k in ("entry", "exit", "px_cc", "exit_cc"):
            r[k] = float(r[k])
            assert math.isfinite(r[k]) and r[k] > 0
        check(r, year=date.fromisoformat(r["anchor"]).year, act=r["exit"] / r["entry"] - 1,
              act_cc=r["exit_cc"] / r["px_cc"] - 1)
        check(r, **{k: forecasts[i][k] for k in ("q05", "q50", "q95", "mean_fc", "act_cc")})
        if i:
            assert trades[i-1]["exit_cc"] == r["px_cc"] and trades[i-1]["exit"] == r["entry"]

    # Normalise each initial price to one. The denominator for price MAPE is
    # the realised price, while return MAE is measured in percentage points.
    y = [r["act_cc"] for r in forecasts]
    pred = [r["mean_fc"] for r in forecasts]
    error = [abs(a - p) for a, p in zip(y, pred)]
    check(protocol["forecast_quality"], windows=len(y), first=anchors[0], last=anchors[-1],
          last_due=timeline[-1], gap_trading_days=20,
          dir_hit_mean=sum(sign(a) == sign(p) for a, p in zip(y, pred)),
          dir_hit_median=sum(sign(r["q50"]) == sign(r["act_cc"]) for r in forecasts),
          dir_hit_always_up=sum(a > 0 for a in y), corr_mean_fc=correlation(pred, y),
          mape_mean=100 * fmean(e / (1 + a) for e, a in zip(error, y)),
          mape_flat=100 * fmean(abs(a) / (1 + a) for a in y),
          mae_mean_pp=100 * fmean(error), mae_flat_pp=100 * fmean(map(abs, y)),
          up_share_actual=fmean(a > 0 for a in y), up_share_forecast=fmean(p > 0 for p in pred),
          mean_actual=100 * fmean(y), median_actual=100 * median(y),
          interval_q05_q95_coverage=fmean(r["q05"] <= r["act_cc"] <= r["q95"] for r in forecasts),
          mean_width=100 * fmean(r["q95"] - r["q05"] for r in forecasts),
          vol_coverage=fmean(r["vol_lo"] <= r["act_cc"] <= r["vol_hi"] for r in forecasts),
          vol_width=100 * fmean(r["vol_hi"] - r["vol_lo"] for r in forecasts))
    check(protocol["execution_quality"], windows=len(trades),
          dir_hit_mean=sum(sign(float(r["act"])) == sign(p) for r, p in zip(trades, pred)))
    return trades


def summary(returns):
    n, avg, sd = len(returns), fmean(returns), stdev(returns)
    return dict(trades=n, mean=avg, median=median(returns), win=fmean(v > 0 for v in returns),
                std=sd, t=avg * math.sqrt(n) / sd)


def position(r, name):
    if name == "sign_follow":
        return 1 if float(r["mean_fc"]) > 0 else -1
    if name.startswith("always_"):
        return 1 if name == "always_long" else -1
    direction = 1 if name.startswith("long_") else -1
    signal = float(r["q50" if name.endswith("_median") else "mean_fc"])
    return direction if signal * direction > 0 else 0


def flows(r, direction):
    """Sale and purchase amounts, each as a fraction of entry notional."""
    ratio = r["exit"] / r["entry"]
    return (ratio, 1) if direction == 1 else (1, ratio)


def payoff(trade, cost="etf"):
    sale, buy = trade
    if cost == "zero":
        return 100 * (sale - buy)
    sale *= 0.9995 * 0.99975
    buy *= 1.0005 * 1.00025
    return 100 * (sale * (0.9995 if cost == "stock" else 1) - buy)


def threshold(trades, stamp=0):
    # Solve (1 - c/2) * sales = (1 + c/2) * purchases in closed form.
    sales = math.fsum(s for s, _ in trades) * (1 - stamp)
    purchases = math.fsum(b for _, b in trades)
    return max(0, 20000 * (sales - purchases) / (sales + purchases))


def check_costs(folder, trades):
    schemes = {"long_when_up", "short_when_down", "long_when_up_median",
               "short_when_down_median", "always_long", "always_short", "sign_follow"}
    groups = {
        "all": trades,
        "le2018": [r for r in trades if r["anchor"] < "2019-01-01"],
        "ge2019": [r for r in trades if r["anchor"] >= "2019-01-01"],
        "finetune_holdout_2024_05+": [r for r in trades if r["anchor"] >= "2024-05-01"],
    }
    costs = {"etf": 15, "stock": 20, "zero": 0}
    be, grid, split = (rows(folder, n + ".csv") for n in ("breakeven", "grid", "split"))
    assert (len(be), len(grid), len(split)) == (7, 21, 24)
    assert {r["scheme"] for r in be} == schemes
    g = {(r["scheme"], r["cost"]): r for r in grid}
    s = {(r["scheme"], r["group"]): r for r in split}
    for r in be:
        name = r["scheme"]
        side = "sign" if name == "sign_follow" else "long" if "long" in name else "short"
        check(r, side=side, start=trades[0]["anchor"], end=trades[-1]["anchor"], periods=len(trades))
        active = [flows(t, d) for t in trades if (d := position(t, name))]
        for cost, bp in costs.items():
            returns = [payoff(t, cost) for t in active]
            stats = summary(returns)
            per_period = math.fsum(returns) / len(trades)
            check(g[name, cost], roundtrip_bp=bp, period_mean=per_period, **stats)
            if cost != "stock":
                prefix = "gross_" if cost == "zero" else "net_"
                check(r, **{prefix + k: v for k, v in dict(stats, period_mean=per_period).items()})
        ranked = sorted(active, key=payoff)
        net = list(map(payoff, ranked))
        check(r, drop1_mean=fmean(net[:-1]), drop5_mean=fmean(net[:-5]))
        if side == "sign":
            check(r, be_roundtrip_bp="", be_roundtrip_stock_bp="", be_carry_annual="", drop5_bp="")
            continue
        check(r, be_roundtrip_bp=threshold(active), be_roundtrip_stock_bp=threshold(active, 0.0005),
              be_carry_annual=fmean(net) * 244 / 2000, drop5_bp=threshold(ranked[:-5]))
        for group, windows in groups.items():
            base = [payoff(flows(t, 1 if side == "long" else -1)) for t in windows]
            taken = [v for v, t in zip(base, windows) if position(t, name)]
            check(s[name, group], n=len(taken), base_n=len(base), base_mean=fmean(base),
                  net_mean=fmean(taken), win=fmean(v > 0 for v in taken),
                  period_mean=math.fsum(taken) / len(base))


def check_ashare(series):
    if not __debug__:
        raise RuntimeError("Run without -O")
    folder = series / "27_ashare"
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["source_files"] == ["forecast.csv", "windows.csv"]
    check(protocol, mean_samples=8, quantile_samples=16, hold_trading_days=20)
    check(protocol["base_cost_bp"], fee_per_side=2.5, slippage_per_side=5, stamp_duty_sell_stock=5)
    trades = check_forecasts(folder, protocol)
    check_costs(folder, trades)
    print("27 verified 184 forecast endpoints, 183 delayed returns, 7 strategies, 21 costs and 24 splits")


if __name__ == "__main__":
    check_ashare(Path(__file__).resolve().parents[2] / "outputs/kronos-series-20261227")
