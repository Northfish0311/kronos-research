"""Frozen monthly grid and restartable GPU generation, no scoring in this step."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from series_common import ASSETS, context_digest, seed_for, sha, write
from series_07_heads import MODEL, TOK
from series_16_paths import read as read_sample
from series_20_data import BASE, H, read

PLAN = sha(BASE/"protocol.json")
assert PLAN == "f7d2ccd3be4386430039036f069db0f9ebee25109f95d5ee4f814511a98f55fd"
DATES = pd.date_range("2022-01-01",periods=60,freq="MS",tz="UTC")+348*H
LOOKBACKS = (400,1024)


def calendar(data):
    rows = []
    for t in DATES:
        grid = pd.date_range(t-1024*H,periods=1144,freq="h")
        missing = {a:"|".join(map(str,grid.difference(data[a].index))) for a in ASSETS}
        rows.append(dict(issued_at=t,eligible=int(not any(missing.values())),**missing))
    return pd.DataFrame(rows)


def inputs(data):
    dates = calendar(data)
    for t in dates[dates.eligible==1].issued_at:
        for a in ASSETS:
            for n in LOOKBACKS:
                ctx = data[a].loc[pd.date_range(t-n*H,periods=n,freq="h")].reset_index(drop=True)
                assert ctx.timestamp.iloc[-1]==t-H and len(ctx)==n
                meta = dict(asset=a, issued_at=str(t), seed=seed_for(a,t), context=context_digest(ctx),
                            lookback=n, model=MODEL["mini"], protocol=PLAN,
                            tokenizer=TOK["Kronos-Tokenizer-2k"], count=64, T=.7, top_p=.9)
                path = BASE/"samples"/(a+t.strftime("_%Y%m%d_")+str(n)+".npz")
                yield path, meta, ctx


def generate():
    from engine_static import StaticEngine
    assert not (BASE/"verification.json").exists() and not (BASE/"inference.json").exists()
    (BASE/"samples").mkdir(exist_ok=True)
    data = read()
    dates = calendar(data)
    print(dates[dates.eligible==0].to_string(index=False),flush=True)
    assert dates.eligible.sum()==58
    engine = StaticEngine()
    parity = [engine.parity(n,5) for n in LOOKBACKS]
    assert all(p["passed"] for p in parity) and engine.max_context>=1144
    assert engine.metadata["Kronos-mini_sha256"]==MODEL["mini"]
    assert engine.metadata["Kronos-Tokenizer-2k_sha256"]==TOK["Kronos-Tokenizer-2k"]
    files, start = [], time.monotonic()
    for path,meta,ctx in inputs(data):
        if not path.exists():
            grid = pd.date_range(meta["issued_at"],periods=120,freq="h")
            out = engine.samples(ctx,grid,count=64,seed=meta["seed"],temperature=.7,top_p=.9,decode_batch=8)
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp,metadata=json.dumps(meta),closes=np.ascontiguousarray(out[:,:,3]))
            read_sample(temp,meta)
            temp.replace(path)
        read_sample(path,meta)
        files.append(dict(file=path.name,sha256=sha(path)))
        if len(files)<=4 or len(files)%8==0:
            print(len(files),path.name,round(time.monotonic()-start,2),"s",flush=True)
    assert len(files)==232 and len(list((BASE/"samples").glob("*.npz")))==232
    write(BASE/"inference.json",dict(files=files,model=engine.metadata,parity=parity,source=sha(Path(__file__)),
          engine={k:sha(Path(__file__).with_name(k)) for k in ("engine_static.py","engine_cached.py")},
          sources=sha(BASE/"sources.json"),protocol=PLAN))


if __name__=="__main__":
    generate()
