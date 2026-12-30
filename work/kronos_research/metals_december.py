"""Supplementary December replay, separate from the 98 pre-specified windows."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import fmean

if __package__:
    from .series_28_metals import BASE, SYMBOLS, loss
else:
    from series_28_metals import BASE, SYMBOLS, loss


def run(folder):
    import pandas as pd
    from engine_static import StaticEngine
    from series_28_paths import calendar, dump
    earlier = json.loads((BASE/"samples.json").read_text(encoding="utf-8"))
    model = StaticEngine()
    assert model.metadata == earlier["model"]
    inventory = json.loads((folder / "inventory.json").read_text(encoding="utf-8"))
    output = {"sha256": {}, "method": "Three subsequent blocks of 120 H1 bars, same settings as study 28. Post hoc.", "rows":[]}
    for j, sym in enumerate(SYMBOLS):
        src = folder / (sym + "_H1.csv")
        output["sha256"][sym] = hashlib.sha256(src.read_bytes()).hexdigest()
        assert output["sha256"][sym] == inventory[sym]["csv_sha256"]
        frame = pd.read_csv(src, parse_dates=["time_utc"]).rename(columns={"time_utc":"timestamp"})
        frame["volume"] = frame["amount"] = 0.
        assert frame.timestamp.is_unique and frame.timestamp.is_monotonic_increasing
        start = int(frame.timestamp.searchsorted(pd.Timestamp("2026-12-01T00:00:00Z")))
        assert len(frame)-start == 459
        for i in range(3):
            k = start + 120 * i
            ctx = frame.iloc[k-400:k]
            schedule = calendar(frame.timestamp.iloc[:k])
            seed = 20261230 + 2*(106+i) + j
            pred = model.samples(ctx, schedule, count=64, seed=seed, temperature=.7, top_p=.9, decode_batch=8)
            base = frame.close.iloc[k-1]
            output["rows"].append(dict(symbol=sym, seed=seed,
                issue=(frame.timestamp.iloc[k-1]+pd.Timedelta(hours=1)).isoformat(),
                due=(frame.timestamp.iloc[k+119]+pd.Timedelta(hours=1)).isoformat(),
                realized=float(frame.close.iloc[k+119]/base - 1),
                samples=(pred[:,-1,3].astype(float)/base - 1).tolist()))
    print(score(BASE, output))
    dump(BASE/"december.json", output)


def score(folder, archive):
    prior = json.loads((folder/"samples.json").read_text(encoding="utf-8"))["results"]
    assert len(archive["rows"]) == 6
    dates, scores = [], {}
    for j, sym in enumerate(SYMBOLS):
        history = [r for r in prior if r["symbol"] == sym]
        fresh = [r for r in archive["rows"] if r["symbol"] == sym]
        assert len(fresh)==3 and len(history)==106
        dates.append([(r["issue"],r["due"]) for r in fresh])
        errors = []
        for i,r in enumerate(fresh):
            assert history[-1]["due"] == r["issue"] and r["issue"] < r["due"]
            assert datetime.fromisoformat(r["due"]).month == 12
            assert r["seed"] == 20261230 + 2*(106+i) + j
            assert len(r["samples"]) == 64 and all(-1 < v < float("inf") for v in r["samples"])
            previous = [(fmean(x["samples"]), x["realized"]) for x in history]
            s = min([k/20 for k in range(21)], key=lambda a: sum(loss(a*x,y) for x,y in previous))
            raw = fmean(r["samples"])
            errors.append([loss(p, r["realized"]) for p in (0., raw, raw*s)])
            history.append(r)
        scores[sym] = [round(fmean(x), 4) for x in zip(*errors)]
    assert dates[0] == dates[1]
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verified", type=Path, help="Re-run GPU sampling with local verified data")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    if args.verified:
        run(args.verified)
    else:
        print(score(BASE, json.loads((BASE/"december.json").read_text(encoding="utf-8"))))
