"""Independent standard-library check of study 15 from closed hourly bars."""
from collections import defaultdict
from datetime import datetime, timedelta
from math import isclose, log, prod, sqrt
from statistics import mean
import csv


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def compare(row, **values):
    for field, value in values.items():
        assert isclose(float(row[field]), value, abs_tol=1e-9, rel_tol=1e-11), (field, value, row)


def check_risk(root, prices):
    base = root / "outputs/kronos-series-20261227"
    folder = base / "15_risk"
    hour = timedelta(hours=1)
    early = defaultdict(dict)
    for r in rows(base / "03_history/windows_h1.csv"):
        close = datetime.fromisoformat(r["timestamp"]) + hour
        early[r["issued_at"]][r["asset"], close] = float(r["close"])

    def indexed(name, fields, n):
        data = list(rows(folder / (name + ".csv")))
        index = {tuple(r[k] for k in fields.split()): r for r in data}
        assert len(index) == len(data) == n
        return index

    windows = indexed("windows", "issued_at asset", 108)
    ledger = indexed("ledger", "phase split asset rule issued_at", 1185)
    scores = indexed("scores", "phase split asset rule", 60)
    pairs = indexed("paired", "phase split asset rule reference", 36)
    groups = defaultdict(lambda: defaultdict(list))
    for ref in rows(base / "09_probability/windows.csv"):
        stamp, asset, phase = ref["issued_at"], ref["asset"], ref["phase"]
        row = windows.pop((stamp, asset))
        for field in ("phase", "split", "due", "fraction", "signal", "high", "up"):
            assert row[field] == ref[field]
        t = datetime.fromisoformat(stamp)
        assert datetime.fromisoformat(row["due"]) == t + 120*hour
        source = early[stamp] if phase == "early" else prices
        x = [source[asset, t + i*hour] for i in range(-120, 121)]
        rv = sqrt(sum(log(x[i+1]/x[i])**2 for i in range(120)))
        high = float(ref["fraction"]) >= .6
        assert ref["high"] == str(high)
        weights = dict(cash=0., fixed50=.5*high, fixed25=.25*high, vol_cap=.015*high/max(.03, rv))
        # Value of one invested dollar. Residual cash is accounted for separately.
        units = 1 / (x[121] * 1.0005 * 1.001)
        marks = [units * p for p in x[121:]]
        marks[-1] *= .9995 * .999
        compare(row, anchor=x[120], entry=x[121], exit=x[-1], net_pct=100*(marks[-1]-1),
                rv120=rv, **weights)
        for split in (["combined", ref["split"]] if phase == "recent" else ["combined"]):
            for sleeve in ("ALL", asset):
                groups[phase, split, sleeve][stamp].append((weights, marks))

    for key, dates in groups.items():
        active = [w["vol_cap"] for positions in dates.values() for w, _ in positions if w["fixed50"]]
        matched = mean(active) if active else 0.
        pnl = defaultdict(dict)
        for rule in ("cash", "fixed50", "fixed25", "vol_cap", "matched_ex_post"):
            equity = peak = end_peak = 1.
            dd = end_dd = 0.
            allocations = []
            accepted = wins = 0
            for stamp, positions in sorted(dates.items()):
                held = [(w.get(rule, matched if w["fixed50"] else 0.), m) for w, m in positions]
                weight = sum(w for w, _ in held)
                assert 0 <= weight <= 1
                allocations.append(weight)
                count = sum(w > 0 for w, _ in held)
                accepted += count
                wins += sum(w > 0 and m[-1] > 1 for w, m in held)
                start, worst = equity, 0.
                for h in range(120):
                    equity = start * (1 - weight + sum(w*m[h] for w, m in held))
                    peak = max(peak, equity)
                    worst = min(worst, 100*(equity/peak-1))
                end_peak = max(end_peak, equity)
                end_dd = min(end_dd, 100*(equity/end_peak-1))
                dd = min(dd, worst)
                pnl[rule][stamp] = 100*(equity/start-1)
                compare(ledger.pop((*key, rule, stamp)), active=count, weight=weight,
                        start_equity=start, end_equity=equity, return_pct=pnl[rule][stamp],
                        peak_to_date=peak, worst_drawdown_pct=worst)
            compare(scores.pop((*key, rule)), dates=len(dates), n=sum(map(len, dates.values())),
                    accepted=accepted, wins=wins, mean_weight=mean(allocations), max_weight=max(allocations),
                    cumulative_pct=100*(equity-1), drawdown_pct=dd, endpoint_drawdown_pct=end_dd)
        for rule in ("cash", "fixed50", "fixed25"):
            diffs = [pnl["vol_cap"][s] - pnl[rule][s] for s in dates]
            compare(pairs.pop((*key, "vol_cap", rule)), dates=len(dates), difference_pp=mean(diffs),
                    better=sum(d > 1e-12 for d in diffs), worse=sum(d < -1e-12 for d in diffs))
        if key[1:] == ("combined", "ALL"):
            best = max(dates, key=pnl["vol_cap"].get)
            remaining = prod(1 + v/100 for s, v in pnl["vol_cap"].items() if s != best)
            print(f"15 {key[0]} excluding {best[:10]} equity {remaining:.8f} ({remaining-1:+.5%})")
    assert not (windows or ledger or scores or pairs)
