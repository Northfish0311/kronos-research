"""Re-run only the random sampling of the original raw ETH H120 panel."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from series_common import DIR, context_digest, frames, load, seed_for, sha, write
from series_16_paths import read
from series_07_heads import MODEL, TOK

BASE = DIR/"23_seeds"
PLAN = sha(BASE/"protocol.json")
assert PLAN=="bb5eac45ac63e72a34e507b3e947aad75b5b2b11b9a93f1ecc2e5d2427a6df97"
MASK = (0,0x9e3779b9,0x243f6a88,0xb7e15162,0x85ebca6b)
A = "ETHUSDT"
H = pd.Timedelta(hours=1)


def panel():
    src = DIR/"22_strength"
    v = load(src/"verification.json")
    assert sha(src/"windows.csv")==v["files"]["windows.csv"]
    w = pd.read_csv(src/"windows.csv",parse_dates=["issued_at","due"],float_precision="round_trip")
    w = w[w.signal=="raw1024"].sort_values("issued_at").copy()
    assert w.issued_at.nunique()==len(w)==53 and (w.due==w.issued_at+120*H).all()
    assert w.issued_at.diff().dropna().ge(120*H).all()
    w["near"] = w.predicted_pct.abs()<=.30
    assert w.near.sum()==5 and (w.prediction<w.anchor).sum()==20
    return w


def jobs():
    w = panel().sort_values(["near","issued_at"],ascending=[False,True])
    focus = pd.Timestamp("2026-01-29T14Z")
    w = pd.concat([w[w.issued_at==focus],w[w.issued_at!=focus]])
    data = frames()[A]
    seen = set()
    for row in w.itertuples(index=False):
        t = row.issued_at
        ctx = data.loc[pd.date_range(t-1024*H,periods=1024,freq="h")].reset_index(drop=True)
        assert ctx.timestamp.iloc[-1]==t-H and ctx.close.iloc[-1]==row.anchor
        assert data.at[t,"close"]==row.entry and data.at[t+119*H,"close"]==row.actual
        folder = DIR/("18_replication" if row.phase=="early" else "16_context")
        stem = A+t.strftime("_%Y%m%d")
        old = folder/"samples"/(stem+".npz")
        digest = next(r["sha256"] for r in load(folder/"samples.json") if r["file"]==old.name)
        assert sha(old)==digest
        with np.load(old,allow_pickle=False) as z:
            orig = json.loads(str(z["metadata"]))
        base = dict(asset=A,issued_at=str(t),context=context_digest(ctx),lookback=1024,
                    model=MODEL["mini"],tokenizer=TOK["Kronos-Tokenizer-2k"],count=64,T=.7,top_p=.9)
        expected = dict(**base,seed=seed_for(A,t),protocol=sha(folder/"protocol.json"),original=orig["original"])
        paths = read(old,expected)
        assert abs(paths[:,-1].mean()-row.prediction)<1e-8
        for batch in range(5 if row.near else 3):
            seed = orig["seed"]^MASK[batch]
            assert seed not in seen
            seen.add(seed)
            if batch==0:
                yield row,batch,old,orig,ctx
            else:
                path = BASE/"samples"/(stem+f"_s{batch}.npz")
                meta = dict(**base,seed=seed,protocol=PLAN,original=digest,batch=batch)
                yield row,batch,path,meta,ctx
    assert len(seen)==169


def generate():
    from engine_static import StaticEngine
    import torch
    assert not (BASE/"inference.json").exists() and not (BASE/"verification.json").exists()
    assert sha(DIR/"22_strength/verification.json")==load(BASE/"protocol.json")["source"]
    bench = load(DIR/"16_context/cache_benchmark.json")
    for name,digest in bench["sources"].items():
        assert sha(Path(__file__).with_name(name))==digest
    engine = StaticEngine()
    assert engine.metadata==load(DIR/"18_replication/inference.json")["model"]
    device = torch.cuda.get_device_name(0)
    assert device==bench["gpu"]
    parity = engine.parity(1024,5)
    assert parity["passed"]
    print(device,parity,flush=True)
    (BASE/"samples").mkdir(exist_ok=True)
    files,start = [],time.monotonic()
    for row,batch,path,meta,ctx in jobs():
        if not batch:
            continue
        if not path.exists():
            grid = pd.date_range(row.issued_at,periods=120,freq="h")
            out = engine.samples(ctx,grid,count=64,seed=meta["seed"],temperature=.7,top_p=.9,decode_batch=8)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,metadata=json.dumps(meta),closes=np.ascontiguousarray(out[:,:,3]))
            read(tmp,meta)
            tmp.replace(path)
        values = read(path,meta)
        files.append(dict(file=path.name,sha256=sha(path)))
        if row.near or len(files)%8==0:
            print(len(files),path.name,round(100*(values[:,-1].mean()/row.anchor-1),6),
                  round(time.monotonic()-start,1),"s",flush=True)
    assert len(files)==len(list((BASE/"samples").glob("*.npz")))==116
    write(BASE/"inference.json",dict(files=files,model=engine.metadata,gpu=device,parity=parity,
          protocol=PLAN,source=sha(Path(__file__)),benchmark=sha(DIR/"16_context/cache_benchmark.json")))


if __name__=="__main__":
    generate()
