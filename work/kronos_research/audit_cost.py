"""Reconstruct study 26 from studies 21, 23 and 25 without the cost generator."""
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum, isclose, sqrt
from statistics import correlation, fmean, median, quantiles, stdev

from .audit_excursions import check, rows


def _return(ratio, hours, fee=10, slip=5, rate=0):
    # Fixed entry notional. Charge each side on its own price, with opposite
    # fee/slippage cross terms on sale and repurchase.
    gross = (1 - ratio) * (1 + fee * slip / 1e8)
    return 100 * (gross - (1 + ratio) * (fee + slip) / 1e4 - rate * hours / 8760)


def _trades(seeds, monthly, barriers):
    trades = {}

    def add(scheme, source, r, hours=119, exit_field="actual"):
        key = scheme, r["issued_at"]
        assert key not in trades, key
        entry, exit_price = float(r["entry"]), float(r[exit_field])
        ratio = exit_price / entry
        net = _return(ratio, hours)
        original = r["short_pct"] if source == "25_monthly_seeds" else r["net_pct"]
        assert isclose(net, float(original), abs_tol=1e-9), key
        trades[key] = dict(source=source, entry=entry, exit=exit_price, hours=hours,
                           gross_pct=100 * (1 - ratio), archived_net_pct=net)

    for r in seeds:
        add("S23_ETH_1024_always_short", "23_seeds", r)
        for name, field in (("1024_batch64", "s0"), ("1024_pooled192", "pooled3"),
                            ("400_batch64", "raw400")):
            if float(r[field]) < float(r["anchor"]):
                add("S23_ETH_" + name, "23_seeds", r)
    for r in monthly:
        prefix = f"M46_{r['asset'][:3]}_{r['lookback']}_"
        add(prefix + "always_short", "25_monthly_seeds", r)
        for name, field in (("batch64", "s0"), ("pooled192", "pooled3")):
            if float(r[field]) < float(r["anchor"]):
                add(prefix + name, "25_monthly_seeds", r)
    for r in barriers:
        if r["bound"] != "conservative" or float(r["raw1024"]) >= float(r["anchor"]):
            continue
        hour = int(r["hour"])
        assert 2 <= hour <= 120 and r["at_open"] in ("True", "False")
        if r["event"] == "expiry":
            assert hour == 120 and r["at_open"] == "False"
        # Entry at the first close. Use the exit close as the upper bound
        # unless the open itself already triggered the stop or target.
        hours = hour - 1 - (r["at_open"] == "True")
        add("BAR_ETH_1024_" + r["rule"], "21_barriers", r, hours, "exit")
    return trades


def _stress(v):
    ordered = sorted(v)
    return dict(drop1_pct=fmean(ordered[:-1]), drop5_pct=fmean(ordered[:-5]),
                worst1_removed_pct=fmean(ordered[1:]))


def _grid(points, sample):
    for fee, slip, rate in points:
        v = [_return(q, h, fee, slip, rate) for q, h in sample]
        win, loss = [x for x in v if x > 0], [x for x in v if x <= 0]
        sd = stdev(v)
        yield (str(float(fee)), str(float(slip)), str(float(rate))), dict(
            roundtrip_bp=2 * (fee + slip), trades=len(v), mean_pct=fmean(v),
            median_pct=median(v), sd_pct=sd, t_naive=fmean(v) * sqrt(len(v)) / sd,
            wins=len(win), win_rate=len(win) / len(v), avg_win_pct=fmean(win),
            avg_loss_pct=fmean(loss), best_pct=max(v), worst_pct=min(v),
            total_pct=fsum(v), **_stress(v))


def _roundtrip(sample, rate=0):
    # With x = round-trip bp / 40000, solve the quadratic independently
    # of the generator's search. Rationalize the smaller root near zero.
    q = fmean(q for q, _ in sample)
    margin = 1 - q - rate * fmean(h for _, h in sample) / 8760
    if margin <= 1e-14:
        return 0.0
    return 40000 * margin / (1 + q + sqrt((1 + q)**2 - (1 - q) * margin))


def _breakeven(sample):
    # Lower exit/entry ratios are the best shorts at fixed per-side cost.
    worst_first = sorted(sample, reverse=True)
    gross = [100 * (1 - q) for q, _ in sample]
    net = [_return(q, h) for q, h in sample]
    hours = fmean(h for _, h in sample)
    result = dict(trades=len(net), mean_hours=hours, gross_mean_pct=fmean(gross),
                  archived_mean_pct=fmean(net), cost_drag_pp=fmean(gross) - fmean(net),
                  be_rate_annual=fmean(net) * 87.6 / hours,
                  be_roundtrip_bp=_roundtrip(sample),
                  be_roundtrip_bp_r5=_roundtrip(sample, .05),
                  be_roundtrip_bp_r10=_roundtrip(sample, .10),
                  be_roundtrip_drop1_bp=_roundtrip(worst_first[:-1]),
                  be_roundtrip_drop5_bp=_roundtrip(worst_first[:-5]), **_stress(net))
    for name, v in (("gross", gross), ("net", net)):
        win = [x for x in v if x > 0]
        loss = -fmean(x for x in v if x <= 0)
        result[name + "_win_rate"] = len(win) / len(v)
        result[name + "_avg_win_pct"] = fmean(win)
        result[name + "_breakeven_win_rate"] = loss / (loss + fmean(win))
    return result


def _diagnostics(records, saved):
    disagreements = changes = 0
    signals = []
    for r in records:
        anchor = float(r["anchor"])
        votes = [float(r[k]) < anchor for k in ("s0", "s1", "s2")]
        disagreements += len(set(votes)) > 1
        changes += votes[0] != (float(r["pooled3"]) < anchor)
        if votes[0]:
            signals.append((100 * (float(r["s0"]) / anchor - 1),
                            100 * (float(r["actual"]) / float(r["entry"]) - 1)))
    assert saved["dates"] == len(records)
    assert saved["batch_disagreements"] == disagreements
    assert saved["pooled_direction_changes"] == changes
    # More negative forecasts imply stronger bearish signals.
    fc, move = zip(*sorted(signals, key=lambda pair: pair[0]))
    absolute = list(map(abs, move))
    assert isclose(saved["signed_correlation"], correlation(fc, move), abs_tol=1e-9)
    assert isclose(saved["absolute_correlation"], correlation(list(map(abs, fc)), absolute), abs_tol=1e-9)
    group_size, extra = divmod(len(signals), 3)
    start = 0
    for i, (label, group) in enumerate(zip(("strong", "medium", "weak"), saved["groups"], strict=True)):
        end = start + group_size + (i < extra)
        assert group["band"] == label and group["trades"] == end - start
        for key, values in (("forecast_pct", fc), ("move_pct", move), ("absolute_move_pct", absolute)):
            assert isclose(group[key], fmean(values[start:end]), abs_tol=1e-9), (label, key)
        start = end


def _delay(records):
    v = [100 * (1 - float(r["entry"]) / float(r["anchor"])) for r in records]
    deciles = quantiles(v, n=10, method="inclusive")
    return dict(dates=len(v), mean_drift_pct=fmean(v), median_drift_pct=median(v),
                sd_pct=stdev(v), p10_pct=deciles[0], p90_pct=deciles[-1],
                worse_for_short_pct=100 * sum(x > 0 for x in v) / len(v),
                mean_abs_pct=fmean(map(abs, v)))


def check_cost(series):
    folder = series / "26_cost"
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    sources = ("21_barriers/windows.csv", "23_seeds/windows.csv", "25_monthly_seeds/windows.csv")
    assert protocol["sources"] == {p: sha256((series / p).read_bytes()).hexdigest() for p in sources}
    assert protocol["archived_assumptions"] == dict(fee_bp_per_side=10, slippage_bp_per_side=5,
                                                   carry_rate_annual=0, holding_hours=119)
    barriers, seeds, all_months = (list(rows(series / p)) for p in sources)
    monthly = [r for r in all_months if r["overlap_16_18"] == "0"]
    assert (len(seeds), len(monthly)) == (53, 4 * 46)
    trades = _trades(seeds, monthly, barriers)
    samples = defaultdict(list)
    for (scheme, _), t in trades.items():
        samples[scheme].append((t["exit"] / t["entry"], t["hours"]))
    assert (len(trades), len(samples)) == (564, 20)
    assert sorted(samples["BAR_ETH_1024_hold"]) == sorted(samples["S23_ETH_1024_batch64"])
    # check consumes the keyed mapping, detecting duplicate and missing rows.
    check(folder / "trades.csv", "scheme issued_at", trades)
    grid = protocol["cost_grid"]
    points = {(f, s, 0) for f, s in grid["cost_points_bp"]}
    points.update((10, 5, r) for r in grid["rate_points_annual"])
    assert len(points) == 17 and (10, 5, 0) in points and (0, 0, 0) in points
    check(folder / "grid.csv", "scheme fee_bp slip_bp rate_annual",
          {(name, *key): result for name, sample in samples.items() for key, result in _grid(points, sample)})
    check(folder / "breakeven.csv", "scheme", {(k,): _breakeven(v) for k, v in samples.items()})

    eth = [r for r in monthly if r["asset"] == "ETHUSDT" and r["lookback"] == "1024"]
    btc = [r for r in monthly if r["asset"] == "BTCUSDT" and r["lookback"] == "1024"]
    _diagnostics(seeds, protocol["eth_1024"]["23_seeds"])
    _diagnostics(eth, protocol["eth_1024"]["25_monthly_seeds"])
    check(folder / "delay.csv", "group", {
        ("ETH_1024_batch64_53dates",): _delay([r for r in seeds if float(r["s0"]) < float(r["anchor"])]),
        ("ETH_1024_all_53dates",): _delay(seeds),
        ("ETH_monthly_46dates",): _delay(eth),
        ("BTC_monthly_46dates",): _delay(btc),
    })
    print("26 verified 564 trades, 340 cost scenarios, 20 break-even summaries and ETH signal groups")
