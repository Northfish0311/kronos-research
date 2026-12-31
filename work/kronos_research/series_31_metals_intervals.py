"""Study 31. Rolling intervals for 120 paired metal bars. Standard library only."""
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, pstdev

if __package__:
    from .series_29_metals_history import PLAN as PLAN29, SYMBOLS, intervals, walk
    from .series_28_metals import quantile
else:
    from series_29_metals_history import PLAN as PLAN29, SYMBOLS, intervals, walk
    from series_28_metals import quantile

PLAN = "627274d9f4afd05a86a76243e196eb6361fcd2803e301238284e91e006fa5d0b"
BASE = Path(__file__).resolve().parents[2] / "outputs/kronos-series-20261227/31_metals_intervals"
METHODS = ("raw", "volatility", "flat_cal", "kronos_cal")


def evaluate(rows):
    """Compute each interval using only information available at the issue close."""
    history = []
    errors = {"flat_cal": [], "kronos_cal": []}
    for i, r in enumerate(rows):
        assert i == r["index"] and (not i or rows[i-1]["due"] == r["issue"])
        assert r["due"] > r["issue"]
        y = r["realized"]
        assert isfinite(y) and y > -1
        if i >= 20:
            sd = max(1.e-8, pstdev(history[-20:]))
            samples = sorted(r["samples"])
            low, high = quantile(samples, .05), quantile(samples, .95)
            base = {"flat_cal": (0., 0.), "kronos_cal": (low, high)}
            if i >= 120:
                bands = {"raw": (low, high), "volatility": (-1.645 * sd, 1.645 * sd)}
                for name, (a, b) in base.items():
                    width = sd * sorted(errors[name][-100:])[90]
                    bands[name] = (a - width, b + width)
                for name, (a, b) in bands.items():
                    miss = max(0., a-y, y-b)
                    yield dict(index=i, symbol=r["symbol"], method=name,
                               group="earlier" if i < 527 else "reused",
                               issue=r["issue"], due=r["due"], realized=y, sd=sd, lower=a, upper=b,
                               below=int(y < a), above=int(y > b), covered=int(a <= y <= b),
                               width=100 * (b-a), winkler=100 * (b-a + 20*miss))
            # Update only after issuing all bands for this origin.
            for name, (a, b) in base.items():
                errors[name].append(max(0., a-y, y-b) / sd)
        history.append(y)


def summarize(windows):
    scores, contrasts = [], []
    for group, n in [("earlier",407), ("reused",109), ("all",516)]:
        items = [r for r in windows if group == "all" or r["group"] == group]
        deltas = {}
        for sym in (*SYMBOLS, "pooled"):
            subset = [r for r in items if sym == "pooled" or r["symbol"] == sym]
            for method in METHODS:
                sub = [r for r in subset if r["method"] == method]
                assert len(sub) == n*(2 if sym=="pooled" else 1)
                scores.append(dict(group=group,symbol=sym,method=method,n=n,forecasts=len(sub),
                                   coverage=fmean(r["covered"] for r in sub),
                                   below=sum(r["below"] for r in sub), above=sum(r["above"] for r in sub),
                                   width=fmean(r["width"] for r in sub),
                                   winkler=fmean(r["winkler"] for r in sub)))
            if sym != "pooled":
                diffs = {m: [r["winkler"] for r in subset if r["method"]==m]
                         for m in ("kronos_cal","flat_cal")}
                deltas[sym] = [a-b for a,b in zip(diffs["kronos_cal"],diffs["flat_cal"])]
        deltas["pooled"] = [(a+b)/2 for a,b in zip(*(deltas[sym] for sym in SYMBOLS))]
        for sym, (lo, hi) in intervals(deltas):
            contrasts.append(dict(group=group, symbol=sym, n=n, delta=fmean(deltas[sym]),
                                  ci_lo=lo, ci_hi=hi, wins=sum(x < 0 for x in deltas[sym])))
    return scores, contrasts


def calculate(folder):
    if not __debug__:
        raise RuntimeError("Run without -O")
    assert sha256((folder/"protocol.json").read_bytes()).hexdigest() == PLAN
    source = folder.parent / "29_metals_history"
    archive = json.loads((source/"endpoints.json").read_bytes())
    assert sha256((source/"protocol.json").read_bytes()).hexdigest() == archive["protocol"] == PLAN29
    assert archive["parity"]["passed"]
    rows = archive["results"]
    assert len(list(walk(rows))) == 1256
    windows = [w for j in range(2) for w in evaluate(rows[j::2])]
    windows.sort(key=lambda w: (w["index"], SYMBOLS.index(w["symbol"]), METHODS.index(w["method"])))
    scores, contrasts = summarize(windows)
    return {"windows.csv": windows, "scores.csv":scores, "comparisons.csv":contrasts}


if __name__ == "__main__":
    for name, table in calculate(BASE).items():
        with (BASE/name).open("w", encoding="utf-8",newline="") as file:
            writer = csv.DictWriter(file,fieldnames=list(table[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        print(name, len(table))
