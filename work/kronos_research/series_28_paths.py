"""Rebuild matched spot-metal endpoint samples from local, pinned xarg-data chunks."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/kronos-series-20261227/28_metals"
PLAN = BASE / "protocol.json"
P = json.loads(PLAN.read_text(encoding="utf-8"))
SYMBOLS = P["symbols"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def bars(path):
    data = path.read_bytes()
    assert digest(data) == P["sha256"][path.name], path.name
    header, payload = lzma.decompress(data).split(b"\n", 1)
    h = json.loads(header)
    assert (h["source"], h["kind"], h["format"]) == ("dukascopy", "h1", "xm1-1")
    assert path.name == f"{h['symbol']}-{h['year']}.xz" and h["point"] == .001
    assert h["cols"] == "dt bo bh bl bc ao ah al ac bv av".split()
    dt, bo, bh, bl, bc, ao, ah, al, ac, _, _ = np.frombuffer(
        payload, dtype="<i4").reshape(11, h["n"])
    stamps = pd.to_datetime(h["t0"] + dt.cumsum() * 60, unit="s", utc=True)
    close = (bo + bc).cumsum()
    op = close - bc
    bid = np.array([op, np.maximum(op, close) + bh, np.minimum(op, close) - bl, close])
    ask = bid + np.array([ao, ah, al, ac])
    assert (bid <= ask).all() and (bid > 0).all()
    for o, hi, lo, c in (bid, ask):
        assert ((hi >= np.maximum(o, c)) & (lo <= np.minimum(o, c))).all()
    frame = pd.DataFrame((bid + ask).T * (.5 * h["point"]), columns=["open","high","low","close"])
    frame["timestamp"] = stamps
    frame["volume"] = frame["amount"] = 0.
    return frame


def inputs(raw):
    frames = [pd.concat([bars(raw / f"{sym}-{y}.xz") for y in (2024, 2025, 2026)],
                        ignore_index=True) for sym in SYMBOLS]
    ts = frames[0].timestamp
    assert ts.equals(frames[1].timestamp) and ts.is_monotonic_increasing and ts.is_unique
    assert len(ts) == 17260 and ts.diff().max() <= pd.Timedelta(hours=74)
    assert (ts == ts.dt.floor("h")).all()
    assert ts.iloc[-1] + pd.Timedelta(hours=1) == pd.Timestamp(P["end_exclusive"])
    assert sum(ts >= pd.Timestamp(P["begin"])) == P["bars_in_period"]
    return frames


def calendar(history):
    # Index by observed H1 opening times only. Missing market hours stay missing.
    stamps = set(history)
    step = pd.Timedelta(hours=1)
    weeks = [pd.Timedelta(weeks=i) for i in range(1, 5)]
    first = history.iloc[-1] + step
    times = []
    for k in range(24 * 12):
        t = first + step * k
        slot = first + step * (k % 168)
        if sum(slot - lag in stamps for lag in weeks) >= 2:
            times.append(t)
        if len(times) == P["horizon"]:
            return pd.DatetimeIndex(times)
    raise ValueError("No complete trading schedule inferred from past bars")


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    tmp.replace(path)


def run(raw, cache, out):
    from engine_static import StaticEngine
    import torch
    if not __debug__ or out.exists():
        raise RuntimeError("Use a new output path, without -O")
    frames = inputs(raw)
    cache.mkdir(exist_ok=True, parents=True)
    model = StaticEngine()
    parity = model.parity(P["lookback"], 5)
    assert parity["passed"]
    source = {n: digest(Path(__file__).with_name(n).read_bytes())
              for n in ("engine.py", "engine_cached.py", "engine_static.py", "series_28_paths.py")}
    config = dict(protocol=digest(PLAN.read_bytes()), model=model.metadata, gpu=torch.cuda.get_device_name(0),
                  source=source, parity=parity)
    print(config, flush=True)
    signature = digest(json.dumps(config, sort_keys=True).encode())
    h = P["horizon"]
    windows = P["warmup_windows"] + P["windows"]
    now = time.monotonic()
    results = []
    for i in range(windows):
        pos = len(frames[0]) - (windows - i) * h
        history = frames[0].timestamp.iloc[:pos]
        future = calendar(history)
        for j, df in enumerate(frames):
            ctx = df.iloc[pos-P["lookback"]:pos].copy()
            assert len(ctx) == P["lookback"]
            seed = 20261230 + i * 2 + j
            item = dict(symbol=SYMBOLS[j], seed=seed, index=i,
                        issue=(history.iloc[-1] + pd.Timedelta(hours=1)).isoformat(),
                        due=(df.timestamp.iloc[pos+h-1] + pd.Timedelta(hours=1)).isoformat(),
                        schedule_error_hours=(future[-1] - df.timestamp.iloc[pos+h-1]).total_seconds()/3600,
                        realized=float(df.close.iloc[pos+h-1] / ctx.close.iloc[-1] - 1))
            file = cache / f"{signature}-{seed}.json"
            if not file.exists():
                pred = model.samples(ctx, future, count=P["count"], seed=seed, temperature=P["temperature"],
                                     top_p=P["top_p"], decode_batch=P["decode_batch"])
                vals = pred[:, -1, 3].astype("float64") / ctx.close.iloc[-1] - 1
                assert np.isfinite(vals).all() and (vals > -1).all()
                dump(file, dict(item, samples=vals.tolist()))
            saved = json.loads(file.read_text(encoding="utf-8"))
            assert all(saved[k] == v for k, v in item.items()) and len(saved["samples"]) == P["count"]
            results.append(saved)
        if i % 5 == 0 or i == windows - 1:
            print(i+1, "/", windows, "pairs", round(time.monotonic()-now, 1), "s", flush=True)
    dump(out, dict(config, results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=ROOT/"scratch/metals")
    parser.add_argument("--output", type=Path, default=BASE/"samples.json")
    args = parser.parse_args()
    run(args.raw, args.cache, args.output)
