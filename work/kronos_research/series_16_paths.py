"""Matched 1024-hour mini generation, separate from the offline comparison."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from series_common import (ASSETS, DIR, DATES, cache_jobs, context_digest, frames, sample,
                           seed_for, sha, write)
from series_07_heads import MODEL, TOK

BASE = DIR / "16_context"
PLAN = sha(BASE / "protocol.json")
assert PLAN == "c9be9c6b60c18daca424a5dbb7cad30d652fe8ab5455bf75ab252f7a215523ed"


def inputs():
    data = frames()
    jobs = [job for job in cache_jobs() if job[0] in DATES]
    assert len(jobs) == 50
    assert all({(a,t) for s,a,t,*_ in jobs if s == group} ==
               {(a,pd.Timestamp(t)) for a in ASSETS for t in dates}
               for group, dates in DATES.items())
    for job in sorted(jobs, key=lambda j:(j[2],j[1])):
        split, a, t, _, digest = job
        short, anchor, paths, y = sample(data, job)
        grid = pd.date_range(end=t, periods=1025, freq="h")[:-1]
        ctx = data[a].loc[grid].reset_index(drop=True)
        assert len(ctx) == 1024 and ctx.timestamp.iloc[-1] < t and len(y) == 120
        pd.testing.assert_frame_equal(ctx.tail(400).reset_index(drop=True), short)
        meta = dict(asset=a, issued_at=str(t), seed=seed_for(a,t), context=context_digest(ctx),
                    lookback=1024, original=digest, model=MODEL["mini"], protocol=PLAN,
                    tokenizer=TOK["Kronos-Tokenizer-2k"], count=64, T=.7, top_p=.9)
        path = BASE / "samples" / (a + t.strftime("_%Y%m%d.npz"))
        yield path, meta, split, ctx, anchor, paths, y


def read(path, meta):
    with np.load(path, allow_pickle=False) as z:
        assert json.loads(str(z["metadata"])) == meta
        x = z["closes"].astype(float)
    assert x.shape == (64,120) and np.isfinite(x).all() and (x>0).all()
    return x


def generate():
    from engine_cached import CachedEngine
    assert not (BASE/"verification.json").exists()
    (BASE/"samples").mkdir(exist_ok=True)
    engine = CachedEngine("mini", "cuda", threads=2)
    parity = engine.parity(1024,5)
    assert parity["passed"] and engine.max_context >= 1144
    assert engine.metadata["Kronos-mini_sha256"] == MODEL["mini"]
    assert engine.metadata["Kronos-Tokenizer-2k_sha256"] == TOK["Kronos-Tokenizer-2k"]
    files, start = [], time.monotonic()
    for path, meta, _, ctx, *_ in inputs():
        if not path.exists():
            grid = pd.date_range(meta["issued_at"], periods=120, freq="h")
            result = engine.samples(ctx, grid, count=64, seed=meta["seed"], temperature=.7,
                                    top_p=.9, decode_batch=8)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, metadata=json.dumps(meta), closes=result[:,:,3])
            read(tmp,meta)
            tmp.replace(path)
        read(path,meta)
        files.append(dict(file=path.name, sha256=sha(path)))
        print(len(files), path.name, round(time.monotonic()-start,1), "s", flush=True)
    assert len(files) == 50
    write(BASE/"inference.json", dict(files=files, model=engine.metadata, parity=parity,
                                      source=sha(Path(__file__)), protocol=PLAN))


if __name__ == "__main__":
    generate()
