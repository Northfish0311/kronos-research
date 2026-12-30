"""Score paired spot-metal H1 endpoints with the standard library. No model/network."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean

BASE = Path(__file__).resolve().parents[2] / "outputs/kronos-series-20261227/28_metals"
SYMBOLS = ("XAUUSD", "XAGUSD")
METHODS = ("flat", "raw", "calibrated")


def quantile(ordered, p):
    rank = p * (len(ordered) - 1)
    i = int(rank)
    return ordered[i] + (rank - i) * (ordered[i+1] - ordered[i])


def loss(predicted, actual):
    # Express both prices relative to the same issue close.
    return abs(predicted - actual) * 100 / (1 + actual)


def bootstrap(n, draws=10000):
    rng = Random(20261230)
    for _ in range(draws):
        starts = (rng.randrange(n) for _ in range((n+3)//4))
        yield [i % n for a in starts for i in range(a, a + 4)][:n]


def walk(results):
    assert len(results) == 212
    grid = [i / 20 for i in range(21)]
    past = {s: [0.] * len(grid) for s in SYMBOLS}
    last_due = None
    for i in range(106):
        pair = results[2*i:2*i+2]
        assert len({(r["issue"], r["due"], r["schedule_error_hours"]) for r in pair}) == 1
        issue, due = [datetime.fromisoformat(pair[0][k]) for k in ("issue", "due")]
        assert issue.tzinfo == due.tzinfo == timezone.utc and issue < due
        hours = (due - issue).total_seconds() / 3600
        offset = pair[0]["schedule_error_hours"]
        assert hours.is_integer() and hours >= 120
        assert float(offset).is_integer() and 120 <= hours + offset <= 288
        assert last_due is None or last_due == issue
        if i == 8:
            assert issue >= datetime(2024, 12, 1, tzinfo=timezone.utc)
        last_due = due
        for j, r in enumerate(pair):
            sym = SYMBOLS[j]
            assert (r["symbol"], r["index"], r["seed"]) == (sym, i, 20261230 + 2*i + j)
            actual = r["realized"]
            samples = sorted(r["samples"])
            assert len(samples) == 64 and all(math.isfinite(v) and v > -1 for v in samples + [actual])
            raw = fmean(samples)
            # All accumulated windows have matured at or before this issue.
            history = past[sym]
            scale = grid[min(range(len(grid)), key=history.__getitem__)]
            adjusted = scale * raw
            if i >= 8:
                yield dict(symbol=sym, issue=r["issue"], due=r["due"], realized=actual,
                           raw=raw, calibrated=adjusted, scale=scale, q05=quantile(samples, .05),
                           q95=quantile(samples, .95), flat_error=loss(0, actual),
                           raw_error=loss(raw, actual), calibrated_error=loss(adjusted, actual),
                           schedule_error_hours=r["schedule_error_hours"])
            for k, s in enumerate(grid):
                history[k] += loss(raw * s, actual)
    assert last_due == datetime(2026, 12, 1, tzinfo=timezone.utc)


def summary(windows):
    for symbol in SYMBOLS:
        group = [r for r in windows if r["symbol"] == symbol]
        n = len(group)
        assert n == 98
        for method in METHODS:
            err = [r[method+"_error"] for r in group]
            delta = [v - r["flat_error"] for v, r in zip(err, group)]
            if method == "flat":
                lo = hi = 0.
            else:
                estimates = sorted(sum(delta[i] for i in draw) / n for draw in bootstrap(n))
                lo, hi = [quantile(estimates, q) for q in (.025, .975)]
            yield dict(symbol=symbol, method=method, n=n, mape=fmean(err), delta=fmean(delta),
                       ci_lo=lo, ci_hi=hi, wins=sum(d < 0 for d in delta),
                       hits=sum(r.get(method, 0.) * r["realized"] > 0 for r in group),
                       calls=sum(r.get(method, 0.) != 0 for r in group),
                       always_up=sum(r["realized"] > 0 for r in group),
                       coverage=fmean(r["q05"] <= r["realized"] <= r["q95"] for r in group)
                       if method == "raw" else "",
                       width=100 * fmean(r["q95"]-r["q05"] for r in group) if method == "raw" else "",
                       zero_scale=sum(r["scale"] == 0 for r in group) if method == "calibrated" else 0)


def calculate(folder):
    archive = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
    assert archive["protocol"] == hashlib.sha256((folder / "protocol.json").read_bytes()).hexdigest()
    assert archive["parity"]["passed"] and len(archive["results"]) == 212
    windows = list(walk(archive["results"]))
    return {"windows.csv": windows, "scores.csv": list(summary(windows))}


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    for name, table in calculate(BASE).items():
        with (BASE / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    print((BASE / "scores.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
