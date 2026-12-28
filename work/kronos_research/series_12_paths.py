"""Generate or verify the first-of-month mini paths used by the order flow study."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from series_common import ASSETS, DIR, context_digest, frames, seed_for, sha, write
from series_07_heads import MODEL, TOK

BASE = DIR / "12_ofi"
TIMES = pd.date_range("2025-01-01 01:00", periods=24, freq="MS", tz="UTC")
PLAN = sha(BASE / "protocol.json")
assert PLAN == "9394d91e72dfd9021e4a8906249363bc4eff2ffca10979fd054c47ea76e7e74d"
assert len(TIMES) == 24 and TIMES[-1] == pd.Timestamp("2026-12-01T01Z")


def key(asset, t):
    return asset + t.strftime("_%Y%m%d")


def reference(data, asset, t):
    i = data[asset].index.get_loc(t)
    ctx = data[asset].iloc[i-400:i].reset_index(drop=True)
    assert len(ctx) == 400 and ctx.timestamp.iloc[-1] == t - pd.Timedelta(hours=1)
    fields = dict(asset=asset, issue=str(t), seed=seed_for(asset, t),
                  context=context_digest(ctx), count=64, T=.7, top_p=.9,
                  protocol=PLAN, model=MODEL["mini"], tokenizer=TOK["Kronos-Tokenizer-2k"])
    return ctx, fields


def read(path, fields):
    with np.load(path, allow_pickle=False) as z:
        assert json.loads(str(z["metadata"])) == fields
        values = z["closes"].astype(float)
    assert values.shape == (64, 120) and np.isfinite(values).all() and (values > 0).all()
    return values


def generate():
    from engine_cached import CachedEngine
    assert not (BASE / "verification.json").exists()
    engine = CachedEngine("mini", "cuda", threads=2)
    parity = engine.parity()
    assert parity["passed"] and engine.metadata["Kronos-mini_sha256"] == MODEL["mini"]
    assert engine.metadata["Kronos-Tokenizer-2k_sha256"] == TOK["Kronos-Tokenizer-2k"]
    data = frames()
    folder = BASE / "samples"
    folder.mkdir(exist_ok=True)
    manifest = []
    start = time.monotonic()
    for t in TIMES:
        for asset in ASSETS:
            ctx, fields = reference(data, asset, t)
            path = folder / (key(asset, t) + ".npz")
            if not path.exists():
                paths = engine.samples(ctx, pd.date_range(t, periods=120, freq="h"), count=64,
                                       seed=fields["seed"], temperature=.7, top_p=.9, decode_batch=8)
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, metadata=json.dumps(fields), closes=paths[:, :, 3])
                read(tmp, fields)
                tmp.replace(path)
            read(path, fields)
            manifest.append(dict(file=path.name, sha256=sha(path)))
        print("Paths", len(manifest), "/48", round(time.monotonic()-start, 1), "s", flush=True)
    write(BASE / "inference.json", dict(files=manifest, model=engine.metadata, parity=parity,
                                        source=sha(Path(__file__)), protocol=PLAN))


if __name__ == "__main__":
    generate()
