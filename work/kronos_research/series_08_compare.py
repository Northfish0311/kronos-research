"""Recheck raw sizes, then nested sampling counts on the fixed reference paths."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from series_common import (ASSETS, DATES, DIR, OUT, cache_jobs, frames, load, sample, save,
                           score, seed_for, sha)
from series_07_heads import reference,MODEL,TOK

CONF=sha(DIR/"amendment.json")


def row(a,t,split,name,origin,truth,paths):
    price=paths.mean(axis=0)
    assert price.shape==truth.shape==(120,) and (price>0).all()
    return dict(asset=a,issued_at=t,split=split,h=120,anchor=origin,actual=truth[-1],
                method=name,predicted=price[-1],ape=100*abs(price[-1]-truth[-1])/truth[-1],
                hit=np.nan if price[-1]==origin else int((price[-1]-origin)*(truth[-1]-origin)>0),
                path_mape=100*np.mean(abs(price-truth)/truth))


def metrics(table,ref):
    result=score(table,ref,aggregate=table.split.nunique()>1)
    for i,r in result.iterrows():
        x=table[table.method==r.method]
        if r.asset!="ALL": x=x[x.asset==r.asset]
        if r.split!="combined": x=x[x.split==r.split]
        assert len(x)==r.n
        result.loc[i,"path_mape"]=x.path_mape.mean()
        ret=x.predicted/x.anchor-1
        actual=x.actual/x.anchor-1
        result.loc[i,"mean_pred_pct"]=100*ret.mean()
        result.loc[i,"mean_abs_pred_pct"]=100*ret.abs().mean()
        result.loc[i,"median_abs_pred_pct"]=100*ret.abs().median()
        result.loc[i,"mean_abs_actual_pct"]=100*actual.abs().mean()
        result.loc[i,"predicted_down"]=int((ret<0).sum())
        result.loc[i,"actual_down"]=int((actual<0).sum())
        result.loc[i,"windows_beating_flat"]=int((abs(x.predicted-x.actual)<abs(x.anchor-x.actual)).sum())
    return result


def sizes():
    data=frames()
    baseline=pd.read_csv(OUT/"legacy_comparison.csv",parse_dates=["issued_at"]).set_index(["asset","issued_at","model"])
    rows=[]
    for t in DATES["old"]:
        for a in ASSETS:
            i=data[a].index.get_loc(t)
            truth=data[a].close.iloc[i:i+120].to_numpy()
            origin=float(data[a].close.iloc[i-1])
            rows.append(row(a,t,"old","flat",origin,truth,np.full((1,120),origin)))
            for tag in ["mini","small","base"]:
                paths=reference(tag,a,t,data)
                v=row(a,t,"old",tag,origin,truth,paths)
                expected=baseline.loc[(a,t,tag)]
                np.testing.assert_allclose([v["path_mape"],v["ape"]],[expected.path_mape,expected.endpoint],
                                         atol=1e-7,rtol=0)
                assert seed_for(a,t)==expected.seed
                rows.append(v)
    table=pd.DataFrame(rows)
    assert len(table)==144
    report=metrics(table,"flat")
    save("08_sizes",__file__,{"windows.csv":table,"metrics.csv":report},{},
         dict(device="cached",verified_legacy=108,SC=8,amendment=CONF))
    print(report.round(4).to_string(index=False))


def samples(offline=False):
    data=frames()
    if offline:
        frozen=load(DIR/"03_history/manifest.json")
        metadata=frozen["model"]
        parity=frozen["parity"]
    else:
        from engine_cached import CachedEngine
        model=CachedEngine("mini","cuda",threads=2)
        metadata=model.metadata
        parity=model.parity()
    assert parity["passed"] and metadata["Kronos-mini_sha256"]==MODEL["mini"]
    assert metadata["Kronos-Tokenizer-2k_sha256"]==TOK["Kronos-Tokenizer-2k"]
    out=DIR/"08_sampling"/"samples"
    out.mkdir(parents=True,exist_ok=True)
    rows,checks=[],[]
    start=time.monotonic()
    for job in cache_jobs():
        split,a,t,_,old_hash=job
        if split not in DATES: continue
        ctx,anchor,first,truth=sample(data,job)
        seed=seed_for(a,t)^0x9e3779b9
        src=hashlib.sha256(ctx.to_csv(index=False).encode()).hexdigest()
        meta=dict(asset=a,issued_at=str(t),seed=seed,sha256_input=src,first64=old_hash,SC=64,
                  T=.7,top_p=.9,model=metadata,amendment=CONF)
        f=out/(a+t.strftime("_%Y%m%d.npz"))
        if not f.exists():
            if offline: raise FileNotFoundError(f)
            paths=model.samples(ctx,pd.date_range(t,periods=120,freq="h"),count=64,seed=seed,
                                temperature=.7,top_p=.9,decode_batch=8)
            np.savez_compressed(f,metadata=json.dumps(meta),closes=paths[:,:,3])
        with np.load(f,allow_pickle=False) as z:
            assert json.loads(str(z["metadata"]))==meta
            second=z["closes"].astype(float)
        assert second.shape==first.shape==(64,120) and not np.array_equal(first,second)
        assert (second>0).all() and np.isfinite(second).all()
        both=np.vstack((first,second))
        checks.append(dict(file=f.name,sha256=sha(f),seed=seed,prior=old_hash))
        for n in [16,32,64,128]:
            rows.append(row(a,t,split,f"sc{n}",anchor,truth,both[:n]))
        rows.append(row(a,t,split,"second64",anchor,truth,second))
        rows.append(row(a,t,split,"flat",anchor,truth,np.full((1,120),anchor)))
        if len(checks)%5==0 or len(checks)==1:
            print("New paths",len(checks),"/50",round(time.monotonic()-start,1),"s",flush=True)
    table=pd.DataFrame(rows)
    assert len(checks)==50
    report=metrics(table,"sc64")
    assert abs(report.query("method=='sc64' and asset=='ALL' and split=='combined'").mape.iloc[0]-3.91138644)<1e-7
    p=table.pivot(index=["asset","issued_at"],columns="method",values="predicted")
    np.testing.assert_allclose(p.sc128,(p.sc64+p.second64)/2,rtol=1e-12)
    flips=int(((p.sc64-p.flat)*(p.second64-p.flat)<0).sum())
    save("08_sampling",__file__,{"windows.csv":table,"metrics.csv":report},{"samples.json":checks},
        dict(device="cached" if offline else "cuda",additional_batches=len(checks),amendment=CONF,flips_between_64=flips,
             mean_abs_difference_pct=100*float((abs(p.sc64-p.second64)/p.flat).mean()),parity=parity))
    print(report[report.asset=="ALL"].round(5).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["sizes","samples","offline"])
    args=p.parse_args()
    if args.mode=="sizes": sizes()
    else: samples(offline=args.mode=="offline")
