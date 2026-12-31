"""Study 30: expanding gold/silver ratio regressions on study 29 endpoints."""
import csv
from hashlib import sha256
import json
from math import fsum, isfinite, log1p, sqrt
from pathlib import Path
from random import Random
from statistics import fmean

if __package__:
    from .series_28_metals import SYMBOLS, loss
    from .series_29_metals_history import PLAN as HISTORY_PLAN, intervals, walk as validate_history
else:
    from series_28_metals import SYMBOLS, loss
    from series_29_metals_history import PLAN as HISTORY_PLAN, intervals, walk as validate_history


BASE = Path(__file__).resolve().parents[2] / "outputs/kronos-series-20261227/30_metals_ratio"
PLAN = "0ee3002130ca0f7348d88870bd331a04850db6e6898477cf345133a18eabc446"
METHODS = ("flat", "momentum", "raw", "own", "ratio")
FEATURES = ("raw", "log1", "log3", "vol20", "spread1", "spread3", "ratio_z")
GROUPS = {"earlier": (120, 527), "reused": (527, 636), "all": (120, 636)}


def moments(values):
    """Mean and population SD. Identical floats should map to exactly zero SD."""
    if min(values) == max(values):
        return values[0], 0.
    mu = fmean(values)
    return mu, sqrt(fmean((x - mu)**2 for x in values))


def features(raw, own, spreads):
    """Own log returns and gold minus silver log returns have already matured."""
    assert len(own) == len(spreads) >= 20
    # Anchor today's log ratio at zero. Nineteen increments reconstruct the
    # preceding 19 issue levels, with no dependence on the absolute price scale.
    levels = [0.]
    for step in reversed(spreads[-19:]):
        levels.append(levels[-1] - step)
    center, sd = moments(levels)
    return (raw, own[-1], fsum(own[-3:]), moments(own[-20:])[1],
            spreads[-1], fsum(spreads[-3:]), -center / sd if sd else 0.)


def dot(a, b):
    return fsum(x*y for x, y in zip(a, b, strict=True))


def solve(matrix, rhs):
    """Cholesky solve. The slope penalty makes even a collinear fit positive definite."""
    n = len(rhs)
    lower = [[0.] * i for i in range(1, n+1)]
    y = []
    for i, row in enumerate(lower):
        for j in range(i+1):
            v = matrix[i][j] - dot(row[:j], lower[j][:j])
            row[j] = sqrt(v) if i == j else v / lower[j][j]
        y.append((rhs[i] - dot(row[:i], y)) / row[i])
    x = [0.] * n
    for i in reversed(range(n)):
        x[i] = (y[i] - fsum(lower[j][i]*x[j] for j in range(i+1, n))) / lower[i][i]
    return x


def forecasts(train, current):
    """Fit nested 4- and 7-feature regressions using the same training prefix."""
    n = len(train)
    xs, ys = zip(*train)
    intercept = fmean(ys)
    centered = [y - intercept for y in ys]
    columns, query = [], []
    for col, value in zip(zip(*xs, strict=True), current, strict=True):
        mu, sd = moments(col)
        columns.append([(x-mu)/sd for x in col] if sd else [0.] * n)
        query.append((value-mu)/sd if sd else 0.)
    # Only slopes are penalized. Centering each training column accounts for
    # the intercept, and the top-left submatrix gives the own-only fit.
    gram = [[dot(x, y) + (.1*n if i == j else 0.) for j, y in enumerate(columns[:i+1])]
            for i, x in enumerate(columns)]
    rhs = [dot(x, centered) for x in columns]
    return tuple(intercept + dot(query[:k], solve(gram[:k], rhs[:k])) for k in (4, 7))


def walk(results):
    """Validate the entire timeline before scoring. Both metals share one issuance clock."""
    if not __debug__:
        raise RuntimeError("Run without -O")
    for r in results:
        assert all(type(v) in (int, float) for v in [r["realized"], *r["samples"]])
    # Also checks the first eight warmups, matching symbols, seeds, schedules,
    # non-overlap, sample integrity and prior due == current issue.
    for _ in validate_history(results):
        pass
    logs, training = [[], []], [[], []]
    spreads = []
    for i in range(636):
        pair = results[2*i:2*i+2]
        if i >= 20:
            x = [features(fmean(r["samples"]), logs[j], spreads) for j, r in enumerate(pair)]
            if i >= 120:
                predictions = [forecasts(training[j], x[j]) for j in range(2)]
                for j, r in enumerate(pair):
                    actual = r["realized"]
                    assert len(training[j]) == i-20
                    record = dict(index=i, symbol=r["symbol"], group="earlier" if i < 527 else "reused",
                                  issue=r["issue"], due=r["due"], train_n=i-20, realized=actual,
                                  momentum=results[2*(i-1)+j]["realized"], raw=x[j][0],
                                  own=predictions[j][0], ratio=predictions[j][1])
                    record.update(zip(FEATURES[1:], x[j][1:], strict=True))
                    for method in METHODS:
                        err = loss(record.get(method, 0.), actual)
                        assert isfinite(err)
                        record[method+"_error"] = err
                    yield record
            for j, r in enumerate(pair):
                training[j].append((x[j], r["realized"]))
        for j, r in enumerate(pair):
            logs[j].append(log1p(r["realized"]))
        spreads.append(logs[0][-1] - logs[1][-1])


def date_average(gold, silver):
    return [(g+s)/2 for g, s in zip(gold, silver, strict=True)]


def timing(group, paired, draws=1000):
    """Jointly shuffle fixed predictions across dates. No refitting or model selection."""
    rng = Random(20261230)
    forecasts_by_metal = [[r["ratio"] for r in paired[s]] for s in SYMBOLS]
    outcomes = [[r["realized"] for r in paired[s]] for s in SYMBOLS]
    n = len(outcomes[0])
    measures = {symbol: [] for symbol in (*SYMBOLS, "pooled")}
    for draw in range(draws+1):
        indices = list(range(n))
        if draw:
            rng.shuffle(indices)
        errors = [[loss(pred[i], actual) for i, actual in zip(indices, y, strict=True)]
                  for pred, y in zip(forecasts_by_metal, outcomes, strict=True)]
        for symbol, values in zip(measures, [*errors, date_average(*errors)], strict=True):
            measures[symbol].append(fmean(values))
    for symbol, (observed, *shuffled) in measures.items():
        yield dict(group=group, symbol=symbol, n=n, mape=observed, shuffle_mean=fmean(shuffled),
                   shuffle_le=sum(x <= observed for x in shuffled), draws=draws)


def summarize(windows):
    scores, comparisons, controls = [], [], []
    for group, (start, end) in GROUPS.items():
        paired = {s: [r for r in windows if r["symbol"] == s and start <= r["index"] < end]
                  for s in SYMBOLS}
        for rows in paired.values():
            assert [r["index"] for r in rows] == list(range(start, end))
        errors = {(s, m): [r[m+"_error"] for r in rows]
                  for s, rows in paired.items() for m in METHODS}
        for m in METHODS:
            errors["pooled", m] = date_average(*(errors[s, m] for s in SYMBOLS))
        for (s, m), values in errors.items():
            hits = calls = always_up = ""
            if s in SYMBOLS:
                called = [r for r in paired[s] if r.get(m, 0.) != 0]
                hits = sum(r[m]*r["realized"] > 0 for r in called)
                calls = len(called)
                always_up = sum(r["realized"] > 0 for r in called)
            scores.append(dict(group=group, symbol=s, method=m, n=end-start, mape=fmean(values),
                               hits=hits, calls=calls, always_up=always_up))
        diffs = {(s, base): [a-b for a, b in zip(errors[s, "ratio"], errors[s, base], strict=True)]
                 for s in (*SYMBOLS, "pooled") for base in ("own", "flat")}
        for (s, base), (lo, hi) in intervals(diffs, alpha=.025):
            delta = diffs[s, base]
            comparisons.append(dict(group=group, symbol=s, method="ratio", baseline=base,
                                    n=end-start, delta=fmean(delta), ci_lo=lo, ci_hi=hi,
                                    wins=sum(v < 0 for v in delta)))
        controls.extend(timing(group, paired))
    return {"windows.csv": windows, "scores.csv": scores, "comparisons.csv": comparisons,
            "timing.csv": controls}


def passes_primary(comparisons):
    rows = [r for r in comparisons if r["group"] == "earlier" and r["symbol"] == "pooled"]
    assert len(rows) == 2 and {r["baseline"] for r in rows} == {"own", "flat"}
    return all(r["delta"] < 0 and r["ci_hi"] < 0 for r in rows)


def calculate(folder):
    if not __debug__:
        raise RuntimeError("Run without -O")
    history = folder.parent / "29_metals_history"
    assert sha256((folder / "protocol.json").read_bytes()).hexdigest() == PLAN
    payload = json.loads((history / "endpoints.json").read_bytes())
    assert sha256((history / "protocol.json").read_bytes()).hexdigest() == payload["protocol"] == HISTORY_PLAN
    assert payload["parity"]["passed"] is True
    return summarize(list(walk(payload["results"])))


def main():
    tables = calculate(BASE)
    for name, rows in tables.items():
        with (BASE / name).open("w", encoding="utf-8", newline="") as f:
            output = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            output.writeheader()
            output.writerows(rows)
        print(name, len(rows), "rows")
    print("Earlier pooled ratio criterion met:", passes_primary(tables["comparisons.csv"]))


if __name__ == "__main__":
    main()
