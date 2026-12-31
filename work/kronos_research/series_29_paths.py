"""Generate only the missing paired H1 metal endpoints. Requires local data and CUDA."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from series_28_paths import calendar, dump, digest

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/kronos-series-20261227/29_metals_history"
PREV = BASE.parent / "28_metals"
PLAN = "3f2321c46223987caa78124a2ffe2a385005ee110190a90f17ceb3afdb785729"


def checked(path, sha):
    raw = path.read_bytes()
    if digest(raw) != sha:
        raise ValueError(f"Unexpected digest for {path.name}")
    return json.loads(raw)


def inputs(folder):
    p = checked(BASE / "protocol.json", PLAN)
    prior = checked(PREV / "verification.json", p["source28"])["files"]
    old = checked(PREV/"samples.json", prior["samples.json"])
    dec = checked(PREV/"december.json", prior["december.json"])
    inv = checked(PREV/"inventory.json", prior["inventory.json"])
    frames = []
    for sym in p["symbols"]:
        file = folder/(sym + "_H1.csv")
        assert digest(file.read_bytes()) == inv[sym]["csv_sha256"] == dec["sha256"][sym]
        df = pd.read_csv(file, index_col="time_utc", parse_dates=["time_utc"],
                         usecols=["time_utc","open","high","low","close"])
        assert df.index.is_unique and df.index.is_monotonic_increasing
        assert np.isfinite(df.to_numpy()).all() and (df.to_numpy() > 0).all()
        frames.append(df)
    times = frames[0].index.intersection(frames[1].index)
    assert len(times) == 76852 and str(times.tz) == "UTC"
    positions = [df.index.get_indexer(times) for df in frames]
    aligned = []
    for df in frames:
        d = df.loc[times].reset_index().rename(columns={"time_utc":"timestamp"})
        d["volume"] = d["amount"] = 0.
        aligned.append(d)
    reused = {(r["symbol"],r["issue"]): r for r in old["results"] + dec["rows"]}
    assert len(reused) == 218
    return p, old, reused, times, positions, aligned


def iter_items(folder):
    p, old, reused, times, positions, aligned = inputs(folder)
    step = pd.Timedelta(hours=1)
    for i in range(636):
        k = 433 + 120 * i
        issue = (times[k-1] + step).isoformat()
        due = (times[k+119] + step).isoformat()
        schedule = calendar(aligned[0].timestamp.iloc[max(k-672,0):k])
        for j, (sym, df, idx) in enumerate(zip(p["symbols"], aligned, positions)):
            ctx = df.iloc[k-400:k].copy()
            realized = float(df.close.iloc[k+119] / ctx.close.iloc[-1] - 1)
            meta = dict(symbol=sym, issue=issue, due=due, index=i,
                        schedule_error_hours=int((schedule[-1] - times[k+119]).total_seconds()/3600),
                        context_extra=int(idx[k-1]-idx[k-400]-399),
                        target_extra=int(idx[k+119]-idx[k-1]-120),
                        realized=realized, seed=(20270000+2*i+j if i<527 else 20261230+2*(i-527)+j))
            if i >= 527:
                r = reused.pop((sym,issue))
                assert r["due"] == due and r["seed"] == meta["seed"]
                assert r.get("schedule_error_hours", meta["schedule_error_hours"]) == meta["schedule_error_hours"]
                assert abs(r["realized"]-realized) < 1e-12
                assert not meta["context_extra"] and not meta["target_extra"]
                meta.update(realized=r["realized"], samples=r["samples"])
            yield meta, ctx, schedule
    assert len(times) - k - 120 == 99 and not reused


def run(folder, cache, out):
    from engine_static import StaticEngine
    import torch
    if not __debug__ or out.exists():
        raise RuntimeError("Specify a fresh output path and run without -O")
    p, old, *_ = inputs(folder)
    sources = {name: digest(Path(__file__).with_name(name).read_bytes()) for name in old["source"]}
    assert sources == old["source"]
    sources[Path(__file__).name] = digest(Path(__file__).read_bytes())
    model = StaticEngine()
    assert model.metadata == old["model"]
    parity = model.parity(400,5)
    assert parity["passed"]
    config = dict(protocol=PLAN, source=sources, model=model.metadata,
                  gpu=torch.cuda.get_device_name(0), parity=parity)
    signature = digest(json.dumps(config, sort_keys=True).encode())
    cache = cache/signature
    cache.mkdir(parents=True, exist_ok=True)
    print("Parity passed", config["gpu"], signature, flush=True)
    started = time.monotonic()
    rows = []
    for meta, ctx, schedule in iter_items(folder):
        if "samples" in meta:
            rows.append(meta)
            continue
        path = cache / f"{meta['seed']}.json"
        if not path.exists():
            pred = model.samples(ctx, schedule, count=64, seed=meta["seed"],
                                 temperature=.7, top_p=.9, decode_batch=8)
            vals = pred[:,-1,3].astype("float64") / ctx.close.iloc[-1] - 1
            assert np.isfinite(vals).all() and (vals > -1).all()
            dump(path, dict(meta, samples=vals.tolist()))
        saved = json.loads(path.read_bytes())
        assert all(saved[k] == v for k,v in meta.items()) and len(saved["samples"]) == 64
        rows.append(saved)
        if len(rows) in (1,2,1054) or len(rows)%20 == 0:
            print(len(rows), "/ 1054", meta["issue"], round(time.monotonic()-started,2), "s", flush=True)
    assert len(rows) == 1272
    dump(out, dict(config,results=rows))
    print("Saved", len(rows), "endpoints, including 218 matched archived forecasts", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verified", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=ROOT/"scratch/metal-history")
    ap.add_argument("--output", type=Path, default=BASE/"endpoints.json")
    args = ap.parse_args()
    run(args.verified, args.cache, args.output)
