"""Earlier paired replication of the context experiment, reusing short paths."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from series_common import ASSETS, DIR, DATES, cache_jobs, context_digest, frames, load, sample, save, seed_for, sha, write
from series_07_heads import MODEL, TOK
from series_16_paths import read

BASE = DIR/"18_replication"
PLAN = sha(BASE/"protocol.json")
assert PLAN == "8f8542619004eabf800852e59b488cf8c705234fef6808fd3eac31557e808b29"
H = pd.Timedelta(hours=1)


def inputs():
    data = frames()
    jobs = sorted([j for j in cache_jobs() if j[0] in ("calibration","validation")],
                  key=lambda j:(j[2],j[1]))
    assert len(jobs) == 60
    for job in jobs:
        split,a,t,_,digest = job
        short, price, paths, y = sample(data,job)
        i = data[a].index.get_loc(t)
        record = dict(asset=a, issued_at=t, available_hours=i, original=digest,
                      included=i>=1024, reason="ok" if i>=1024 else "insufficient_context")
        if i<1024:
            assert t.strftime("%Y-%m-%d") in ("2024-11-19","2024-12-12")
            yield record,None
            continue
        ctx = data[a].iloc[i-1024:i].reset_index(drop=True)
        assert ctx.timestamp.iloc[0]==t-1024*H and ctx.timestamp.iloc[-1]==t-H
        pd.testing.assert_frame_equal(ctx.tail(400).reset_index(drop=True),short)
        meta = dict(asset=a,issued_at=str(t),seed=seed_for(a,t),context=context_digest(ctx),
                    lookback=1024,original=digest,model=MODEL["mini"],protocol=PLAN,
                    tokenizer=TOK["Kronos-Tokenizer-2k"],count=64,T=.7,top_p=.9)
        path = BASE/"samples"/(a+t.strftime("_%Y%m%d.npz"))
        yield record,(path,ctx,meta,price,paths,y)


def generate():
    from engine_static import StaticEngine
    assert not (BASE/"verification.json").exists()
    bench = load(DIR/"16_context/cache_benchmark.json")
    static = [r for r in bench["rows"] if r["method"]=="static"]
    assert len(static)==100 and all(r["equal_closes"]==7680 for r in static)
    for name,digest in bench["sources"].items():
        assert sha(Path(__file__).with_name(name))==digest
    engine = StaticEngine()
    parity = engine.parity(1024)
    assert parity["passed"] and engine.metadata["Kronos-mini_sha256"]==MODEL["mini"]
    assert engine.metadata["Kronos-Tokenizer-2k_sha256"]==TOK["Kronos-Tokenizer-2k"]
    (BASE/"samples").mkdir(exist_ok=True)
    files = []
    for record,item in inputs():
        if item is None:
            continue
        path,ctx,meta,*_ = item
        if not path.exists():
            y = pd.date_range(record["issued_at"],periods=120,freq="h")
            values = engine.samples(ctx,y,count=64,seed=meta["seed"],temperature=.7,top_p=.9,decode_batch=8)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,metadata=json.dumps(meta),closes=values[:,:,3])
            read(tmp,meta)
            tmp.replace(path)
        read(path,meta)
        files.append(dict(file=path.name,sha256=sha(path)))
        print(len(files),path.name,flush=True)
    assert len(files)==56
    write(BASE/"inference.json",dict(files=files,model=engine.metadata,parity=parity,
          benchmark=sha(DIR/"16_context/cache_benchmark.json"),source=sha(Path(__file__)),protocol=PLAN))


def evaluate():
    info = load(BASE/"inference.json")
    assert info["protocol"]==PLAN and info["source"]==sha(Path(__file__))
    assert info["benchmark"]==sha(DIR/"16_context/cache_benchmark.json") and info["parity"]["passed"]
    files = {f["file"]:f["sha256"] for f in info["files"]}
    rows,coverage = [],[]
    for record,item in inputs():
        coverage.append(record)
        if item is None:
            continue
        path,ctx,meta,price,short,y = item
        assert sha(path)==files[path.name]
        long = read(path,meta)
        assert len(y)==120 and y[-1]!=price and not np.array_equal(long,short)
        rows.append(dict(asset=record["asset"],issued_at=record["issued_at"],due=record["issued_at"]+120*H,
            anchor=price,actual=y[-1],raw400=short[:,-1].mean(),raw1024=long[:,-1].mean()))
    c,w = pd.DataFrame(coverage),pd.DataFrame(rows)
    assert len(c)==60 and len(files)==len(w)==56 and c.groupby("issued_at").included.nunique().eq(1).all()
    assert w.groupby("issued_at").asset.apply(set).map(lambda x:x==set(ASSETS)).all()
    assert w.issued_at.drop_duplicates().diff().dropna().ge(120*H).all()
    assert w.due.max()<=min(DATES["old"])
    reports = []
    for a in ["ETHUSDT","BTCUSDT","ALL"]:
        d = w if a=="ALL" else w[w.asset==a]
        up = d.actual>d.anchor
        hit,loss = {},{}
        report = dict(asset=a,n=len(d),dates=d.issued_at.nunique(),up=int(up.sum()),down=int((~up).sum()),
                      flat_mape=100*(d.anchor/d.actual-1).abs().mean())
        for n in ("400","1024"):
            p = d["raw"+n]
            hit[n] = (p-d.anchor)*(d.actual-d.anchor)>0
            loss[n] = 100*(p/d.actual-1).abs()
            report.update({"hits"+n:int(hit[n].sum()),"abstain"+n:int((p==d.anchor).sum()),
                           "mape"+n:loss[n].mean(),"move"+n:100*(p/d.anchor-1).abs().mean()})
        assert report["abstain400"]==report["abstain1024"]==0
        report["only400"] = int((hit["400"]&~hit["1024"]).sum())
        report["only1024"] = int((hit["1024"]&~hit["400"]).sum())
        draw = np.random.default_rng(20261228).integers(28,size=(10000,28))
        for key,diff in [("accuracy",100*(hit["1024"].astype(int)-hit["400"].astype(int))),
                         ("mape",loss["1024"]-loss["400"])]:
            delta = diff.groupby(d.issued_at).mean().to_numpy()
            assert len(delta)==28
            lo,hi = np.percentile(delta[draw].mean(axis=1),[2.5,97.5])
            report.update({key+"_diff_pp":delta.mean(),key+"_lo":lo,key+"_hi":hi})
        reports.append(report)
    scores = pd.DataFrame(reports)
    save("18_replication",__file__,{"windows.csv":w,"scores.csv":scores,"coverage.csv":c},
         {"samples.json":info["files"]},dict(protocol_sha256=PLAN,derived_from=load(BASE/"protocol.json")["source"],
          inference_sha256=sha(BASE/"inference.json"),matched=56,dates=28,scheduled=60,paths=64))
    print(scores.round(5).to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate",action="store_true")
    if parser.parse_args().generate:
        generate()
    evaluate()
