"""Rebuild studies 19 and 21 from dated forecasts and exact decimal spot OHLC."""
from collections import defaultdict
import csv
from datetime import datetime, timedelta
from decimal import Decimal
from itertools import product
from math import isclose
from statistics import mean, median, quantiles


HOUR = timedelta(hours=1)
LEVELS = (1, 2, 3, 5)
RULES = {"hold": None, "stop2": 0, "stop2_take2": 2, "stop2_take3": 3}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def check(path, fields, expected):
    for record in rows(path):
        key = tuple(record.pop(field) for field in fields.split())
        values = expected.pop(key)
        assert record.keys() == values.keys(), (path, key, record.keys() ^ values.keys())
        for name, x in values.items():
            got = record[name]
            ok = got == str(x) if isinstance(x, (str, bool)) else isclose(float(got), x, rel_tol=1e-12, abs_tol=1e-9)
            assert ok, (path, key, name, got, x)
    assert not expected, (path, "missing records")


def path_stats(entry, bars, down):
    # Hour 1 here is the candle opened at issuance + 1 h, after the entry close.
    rises = [100*(h-entry) for _, h, _, _ in bars]
    falls = [100*(entry-l) for _, _, l, _ in bars]
    moves = (rises, falls) if down else (falls, rises)
    stats = {}
    for name, path in zip(("mae", "mfe"), moves):
        peak = max(0, max(path))
        stats[name+"_pct"] = float(peak/entry)
        stats[name+"_h"] = path.index(peak)+1 if peak else 0
    for k in LEVELS:
        a, f = (next((i for i, v in enumerate(path, 1) if v >= k*entry), 0) for path in moves)
        order = ("same_bar" if a else "neither") if a == f else (
            "adverse_first" if (a or 120) < (f or 120) else "favorable_first")
        stats.update({f"adverse_{k}pct_h": a, f"favorable_{k}pct_h": f, f"order_{k}pct": order})
    return stats


def short(entry, bars, target_pct, bound):
    stop, target = entry*102/100, entry*(100-target_pct)/100 if target_pct else 0
    hour, event, price, at_open, tie = 120, "expiry", bars[-1][-1], False, False
    if target_pct is not None:
        # Treat the open as a separate observation preceding that candle's high/low.
        for h, (op, hi, lo, _) in enumerate(bars, 2):
            if hi < stop and lo > target:
                continue
            hour, at_open = h, not target < op < stop
            tie = not at_open and hi >= stop and lo <= target
            stopped = op >= stop if at_open else hi >= stop and (not tie or bound == "conservative")
            event = "stop" if stopped else "target"
            price = op if at_open else stop if stopped else target
            break
    result = dict(hour=hour, event=event, at_open=at_open, ambiguous=tie, exit=price)
    for n, col in enumerate(("gross_pct", "net_pct", "double_pct")):
        proceeds = entry*(2000-n)*(1000-n)
        cover = price*(2000+n)*(1000+n)
        result[col] = float((proceeds-cover)/(20000*entry))
    return result


def summarize_paths(groups):
    scores, touches = {}, {}
    for key, items in groups.items():
        meta = dict(n=len(items), dates=len({t for t, _ in items}),
                    anchor_hits=sum(r["anchor_hit"] for _, r in items),
                    reference_hits=sum(r["reference_hit"] for _, r in items))
        scores[key] = meta.copy()
        for field in ("mae_pct", "mfe_pct"):
            x = [r[field] for _, r in items]
            for label, stat in (("mean", mean(x)), ("median", median(x)), ("max", max(x)),
                                ("p90", quantiles(x, n=10, method="inclusive")[-1] if len(x)>1 else x[0])):
                scores[key][label+"_"+field] = stat
        for k in LEVELS:
            a = {i for i, (_, r) in enumerate(items) if r[f"adverse_{k}pct_h"]}
            f = {i for i, (_, r) in enumerate(items) if r[f"favorable_{k}pct_h"]}
            seq = [r[f"order_{k}pct"] for _, r in items]
            touches[key+(str(k),)] = dict(**meta, adverse=len(a), favorable=len(f), both=len(a & f),
                adverse_only=len(a-f), favorable_only=len(f-a), adverse_first=seq.count("adverse_first"),
                favorable_first=seq.count("favorable_first"), same_bar=seq.count("same_bar"),
                neither=seq.count("neither"), adverse_on_anchor_hit=sum(items[i][1]["anchor_hit"] for i in a))
    return scores, touches


def summarize_shorts(groups):
    scores = {}
    for (phase, rule, bound), dates in groups.items():
        for signal in ("all", "raw400", "raw1024"):
            trades = [r for r in dates if signal == "all" or r[signal] < r["anchor"]]
            events = [r["event"] for r in trades]
            net = sorted(r["net_pct"] for r in trades)
            double = sorted(r["double_pct"] for r in trades)
            scores[phase, signal, rule, bound] = dict(dates=len(dates), trades=len(net),
                coverage_pct=100*len(net)/len(dates), down_hits=sum(r["actual"] < r["anchor"] for r in trades),
                stops=events.count("stop"), targets=events.count("target"), expiries=events.count("expiry"),
                opening_exits=sum(r["at_open"] for r in trades), ambiguous=sum(r["ambiguous"] for r in trades),
                wins=sum(x>0 for x in net), losses=sum(x<0 for x in net), double_wins=sum(x>0 for x in double),
                mean_gross_pct=mean(r["gross_pct"] for r in trades), mean_net_pct=mean(net),
                mean_double_pct=mean(double), per_date_pct=sum(net)/len(dates),
                drop_best_pct=mean(net[:-1]), drop_best_double_pct=mean(double[:-1]))
    return scores


def check_excursions(root):
    out = root / "outputs"
    base = out / "kronos-series-20261227"
    p, q = base / "19_excursions", base / "21_barriers"
    prices, paths, exits = {}, {}, {}
    groups, trades = defaultdict(list), defaultdict(list)
    for asset in ("BTCUSDT", "ETHUSDT"):
        for folder in ("kronos-two-year-2026-11-02/data", "github-kronos-study-20261225/extension"):
            for row in rows(out / folder / (asset+".csv")):
                key = asset, datetime.fromisoformat(row["timestamp"])
                assert key not in prices
                prices[key] = tuple(Decimal(row[name]) for name in ("open", "high", "low", "close"))
    for phase, source in (("early", "18_replication"), ("recent", "16_context")):
        for r in rows(base / source / "windows.csv"):
            stamp, a = r["issued_at"], r["asset"]
            t = datetime.fromisoformat(stamp)
            assert datetime.fromisoformat(r["due"]) == t + 120*HOUR and (stamp, a) not in paths
            anchor, entry = prices[a, t-HOUR][-1], prices[a, t][-1]
            bars = [prices[a, t+i*HOUR] for i in range(1, 120)]
            end, forecast = bars[-1][-1], Decimal(r["raw1024"])
            assert anchor == Decimal(r.get("anchor", r.get("flat"))) and end == Decimal(r["actual"])
            assert forecast != anchor and all(0 < lo <= min(o,c) <= max(o,c) <= hi for o,hi,lo,c in bars)
            down = forecast < anchor
            common = dict(phase=phase, due=r["due"], anchor=anchor, actual=end, raw1024=forecast)
            rec = dict(**common, source=source, direction="down" if down else "up", reference=entry,
                high=max(x[1] for x in bars), low=min(x[2] for x in bars),
                anchor_pct=100*(end/anchor-1), reference_pct=100*(end/entry-1),
                anchor_hit=int(end < anchor if down else end > anchor),
                reference_hit=int(end < entry if down else end > entry), **path_stats(entry, bars, down))
            paths[stamp, a] = rec
            for key in product((phase, "combined"), (a, "ALL"), (rec["direction"], "ALL")):
                groups[key].append((stamp, rec))
            if a == "ETHUSDT":
                for rule, bound in product(RULES, ("conservative", "favorable")):
                    trade = dict(**common, raw400=Decimal(r["raw400"]), entry=entry,
                                 **short(entry, bars, RULES[rule], bound))
                    exits[stamp, rule, bound] = trade
                    for period in (phase, "combined"):
                        trades[period, rule, bound].append(trade)
    dates = sorted({datetime.fromisoformat(t) for t, _ in paths})
    assert len(paths) == 106 and len(dates) == 53 and len(exits) == 424
    assert all(b-a >= 120*HOUR for a, b in zip(dates, dates[1:]))
    scores, touches = summarize_paths(groups)
    shorts = summarize_shorts(trades)
    assert (len(scores), len(touches), len(shorts)) == (27, 108, 72)
    check(p/"windows.csv", "issued_at asset", paths)
    check(p/"scores.csv", "phase asset direction", scores)
    check(p/"first_touch.csv", "phase asset direction threshold_pct", touches)
    check(q/"windows.csv", "issued_at rule bound", exits)
    check(q/"scores.csv", "phase signal rule bound", shorts)
    print("19/21 verified 106 paths and 424 ETH exit scenarios from spot OHLC")
