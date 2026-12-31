"""Score the frozen paired metal timeline offline, using only the standard library."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import fmean, median

if __package__:
    from .series_28_metals import METHODS, SYMBOLS, loss, quantile
else:
    from series_28_metals import METHODS, SYMBOLS, loss, quantile


BASE = Path(__file__).resolve().parents[2] / "outputs/kronos-series-20261227/29_metals_history"
PLAN = "3f2321c46223987caa78124a2ffe2a385005ee110190a90f17ceb3afdb785729"
SCALES = tuple(i / 20 for i in range(21))
ERAS = ((2014, 2017), (2018, 2020), (2021, 2023), (2024, 2026))
MAIN_GROUPS = ("earlier", "reused", "all")


def walk(results):
    """Yield both predictions at each scored date. Calibrate before adding today's label."""
    assert len(results) == 1272
    past = {symbol: [0.] * len(SCALES) for symbol in SYMBOLS}
    last_due = "2014-01-28T15:00:00+00:00"
    for i in range(636):
        pair = results[2*i:2*i+2]
        assert len({(r["issue"], r["due"], r["schedule_error_hours"]) for r in pair}) == 1
        assert pair[0]["issue"] == last_due
        last_due = pair[0]["due"]
        issue, due = (datetime.fromisoformat(pair[0][k]) for k in ("issue", "due"))
        assert issue.tzinfo == due.tzinfo == timezone.utc
        assert not (issue.minute or issue.second or issue.microsecond or
                    due.minute or due.second or due.microsecond)
        hours = (due - issue).total_seconds() / 3600
        offset = pair[0]["schedule_error_hours"]
        assert hours >= 120 and float(offset).is_integer() and 120 <= hours + offset <= 288
        extra = [r[key] for r in pair for key in ("context_extra", "target_extra")]
        assert all(type(x) is int and x >= 0 for x in extra)
        clean = not any(extra)
        if i >= 527:
            assert clean
        for j, (r, sym) in enumerate(zip(pair, SYMBOLS)):
            seed = 20270000 + 2*i + j if i < 527 else 20261230 + 2*(i-527) + j
            assert (r["symbol"], r["index"], r["seed"]) == (sym, i, seed)
            actual = r["realized"]
            values = sorted(r["samples"])
            assert len(values) == 64 and all(isfinite(x) and x > -1 for x in values + [actual])
            raw = fmean(values)
            history = past[sym]
            # Adjacent windows share a boundary. Every previous label has now matured.
            scale = SCALES[min(range(len(history)), key=history.__getitem__)]
            adjusted = raw * scale
            if i >= 8:
                yield dict(index=i, symbol=sym, group="earlier" if i < 527 else "reused",
                           issue=r["issue"], due=r["due"], realized=actual, raw=raw,
                           calibrated=adjusted, scale=scale, q05=quantile(values, .05),
                           q95=quantile(values, .95), flat_error=loss(0, actual),
                           raw_error=loss(raw, actual), calibrated_error=loss(adjusted, actual),
                           schedule_error_hours=offset, context_extra=r["context_extra"],
                           target_extra=r["target_extra"], joint_clean=int(clean))
            for k, s in enumerate(SCALES):
                history[k] += loss(raw * s, actual)
    assert last_due == "2026-12-22T15:00:00+00:00"


def intervals(deltas, draws=10000, alpha=.05):
    """Resample the same date indices for both assets and methods, wrapping at group end."""
    n = len(next(iter(deltas.values())))
    assert n > 0 and 0 < alpha < 1 and all(len(v) == n for v in deltas.values())
    blocks, remainder = divmod(n, 4)
    block_sums = {}
    for key, values in deltas.items():
        x = values + values[:3]
        block_sums[key] = ([sum(x[i:i+4]) for i in range(n)],
                           [sum(x[i:i+remainder]) for i in range(n)])
    rng = Random(20261230)
    estimates = {key: [] for key in deltas}
    for _ in range(draws):
        starts = [rng.randrange(n) for _ in range(blocks)]
        tail = rng.randrange(n) if remainder else 0
        for key, (full, partial) in block_sums.items():
            total = sum(map(full.__getitem__, starts)) + partial[tail]
            estimates[key].append(total / n)
    for key, values in estimates.items():
        values.sort()
        yield key, (quantile(values, alpha / 2), quantile(values, 1 - alpha / 2))


def groups(windows):
    earlier = [r for r in windows if r["group"] == "earlier"]
    yield "earlier", earlier
    yield "reused", [r for r in windows if r["group"] == "reused"]
    yield "all", windows
    # Sensitivity of the same fixed forecasts, without refitting on a selected subset.
    yield "joint_clean", [r for r in earlier if r["joint_clean"]]
    for start, end in ERAS:
        yield f"{start}-{end}", [r for r in windows if start <= int(r["issue"][:4]) <= end]
    for year in range(2014, 2027):
        yield str(year), [r for r in windows if int(r["issue"][:4]) == year]


def diagnostics(group, method):
    if group is None:
        # There is no single tradable forecast or interval for the paired loss.
        return dict(hits="", calls="", always_up="", coverage="", width="", zero_scale="",
                    median_scale="", asymmetric_context="", asymmetric_target="", schedule_misses="")
    calls = [r for r in group if r.get(method, 0.) != 0]
    raw, calibrated = method == "raw", method == "calibrated"
    return dict(
        hits=sum(r[method] * r["realized"] > 0 for r in calls), calls=len(calls),
        always_up=sum(r["realized"] > 0 for r in calls),
        coverage=fmean(r["q05"] <= r["realized"] <= r["q95"] for r in group) if raw else "",
        width=100 * fmean(r["q95"] - r["q05"] for r in group) if raw else "",
        zero_scale=sum(r["scale"] == 0 for r in group) if calibrated else "",
        median_scale=median(r["scale"] for r in group) if calibrated else "",
        asymmetric_context=sum(r["context_extra"] > 0 for r in group),
        asymmetric_target=sum(r["target_extra"] > 0 for r in group),
        schedule_misses=sum(r["schedule_error_hours"] != 0 for r in group),
    )


def summary(windows):
    """Pooled n and wins count paired dates. Directional calls stay asset-specific."""
    for group, rows in groups(windows):
        by_symbol = {s: [r for r in rows if r["symbol"] == s] for s in SYMBOLS}
        gold, silver = by_symbol.values()
        assert gold and [r["index"] for r in gold] == [r["index"] for r in silver]
        errors = {(s, m): [r[m+"_error"] for r in data]
                  for s, data in by_symbol.items() for m in METHODS}
        for m in METHODS:
            errors["pooled", m] = [(a+b)/2 for a,b in zip(*(errors[s,m] for s in SYMBOLS))]
        delta = {(s,m): [x - y for x,y in zip(values, errors[s,"flat"])]
                 for (s,m), values in errors.items()}
        ci = {}
        if group in MAIN_GROUPS:
            ci = dict(intervals({k:v for k,v in delta.items() if k[1] != "flat"}))
        for key, values in errors.items():
            symbol, method = key
            lo, hi = ci.get(key, (0., 0.) if group in MAIN_GROUPS else ("", ""))
            extra = diagnostics(by_symbol.get(symbol), method)
            yield dict(group=group, symbol=symbol, method=method, n=len(values),
                       mape=fmean(values), delta=fmean(delta[key]), ci_lo=lo, ci_hi=hi,
                       wins=sum(d < 0 for d in delta[key]), **extra)


def calculate(folder):
    if not __debug__:
        raise RuntimeError("Run without -O")
    archive = json.loads((folder / "endpoints.json").read_bytes())
    assert sha256((folder / "protocol.json").read_bytes()).hexdigest() == archive["protocol"] == PLAN
    assert archive["parity"]["passed"]
    windows = list(walk(archive["results"]))
    scores = list(summary(windows))
    return {"windows.csv": windows, "scores.csv": scores}


def main():
    for name, table in calculate(BASE).items():
        with (BASE / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        print(name, len(table), "rows")


if __name__ == "__main__":
    main()
