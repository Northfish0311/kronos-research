"""46 predetermined monthly stress dates. No reuse of later calibration parameters."""
import argparse
import concurrent.futures
import time
import json
import hashlib
import requests
import numpy as np
import pandas as pd
from series_common import (ASSETS, DIR, HORIZONS, PLAN, fit_scale, load, prediction, save, score, seed_for, sha, write)
from fetch_data import validate

D=DIR/"03_history"
DATES=pd.date_range("2021-01-01","2024-10-01",freq="MS",tz="UTC")+pd.Timedelta(days=14,hours=12)
assert len(DATES)==46
SOURCE="https://data-api.binance.vision/api/v3/klines"
FIELDS=["open","high","low","close","volume","amount"]


def name(a,t):
    return a+"_"+t.strftime("%Y%m%d")


def fetch(a):
    s=requests.Session()
    s.trust_env=False
    for i,t in enumerate(DATES):
        path=D/"raw"/(name(a,t)+".json")
        if path.exists(): continue
        start=t-pd.Timedelta(hours=400)
        end=t+pd.Timedelta(hours=120)
        params=dict(symbol=a,interval="1h",startTime=int(start.timestamp()*1000),
                    endTime=int(end.timestamp()*1000)-1,limit=520)
        for attempt in range(4):
            try:
                r=s.get(SOURCE,params=params,timeout=(8,24))
                r.raise_for_status()
                rows=r.json()
                assert isinstance(rows,list) and 480<=len(rows)<=520
                path.write_bytes(r.content)
                break
            except (ValueError,requests.RequestException):
                if attempt==3: raise
                time.sleep(1+attempt)
        if i%10==0: print(a,i+1,"/46",flush=True)


def table(rows):
    return pd.DataFrame(dict(timestamp=pd.to_datetime([x[0] for x in rows],unit="ms",utc=True),
        **{col:[float(x[j]) for x in rows] for col,j in zip(FIELDS,[1,2,3,4,5,7])},
        close_time_ms=[int(x[6]) for x in rows]))


def acquire():
    (D/"raw").mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch,ASSETS))
    audit=[]
    chunks=[]
    for t in DATES:
        for a in ASSETS:
            path=D/"raw"/(name(a,t)+".json")
            x=table(load(path))
            grid=pd.date_range(t-pd.Timedelta(hours=400),periods=520,freq="h")
            missing=grid.difference(x.timestamp)
            assert x.timestamp.is_unique and x.timestamp.is_monotonic_increasing
            assert pd.DatetimeIndex(x.timestamp).difference(grid).empty
            if not len(missing): validate(x,grid[0],grid[-1]+pd.Timedelta(hours=1))
            audit.append(dict(asset=a,issued_at=str(t),rows=len(x),sha256=sha(path),missing=list(map(str,missing))))
            chunks.append(x.assign(asset=a,issued_at=t))
    pd.concat(chunks,ignore_index=True).to_csv(D/"windows_h1.csv",index=False)
    write(D/"sources.json",dict(endpoint=SOURCE,start_offset=-400,end_offset=120,records=audit,
                                csv_sha256=sha(D/"windows_h1.csv")))
    print("missing",[(x["asset"],x["issued_at"],len(x["missing"])) for x in audit if x["missing"]],flush=True)


def infer():
    from engine_cached import CachedEngine
    spec=load(D/"sources.json")
    assert spec["csv_sha256"]==sha(D/"windows_h1.csv")
    assert len(spec["records"])==92
    df=pd.read_csv(D/"windows_h1.csv",parse_dates=["timestamp","issued_at"])
    excluded={pd.Timestamp(i["issued_at"]) for i in spec["records"] if i["missing"]}
    print("Excluded with data gaps",sorted(map(str,excluded)),flush=True)
    model=CachedEngine("mini","cuda",threads=2)
    parity=model.parity()
    assert parity["passed"] and model.metadata["Kronos-mini_sha256"]=="a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c"
    assert model.metadata["Kronos-Tokenizer-2k_sha256"]=="b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717"
    (D/"samples").mkdir(exist_ok=True)
    rows,manifest=[],[]
    start=time.monotonic()
    for t in DATES:
        if t in excluded: continue
        for a in ASSETS:
            x=df[(df.asset==a)&(df.issued_at==t)].reset_index(drop=True)
            validate(x,t-pd.Timedelta(hours=400),t+pd.Timedelta(hours=120))
            ctx=x.iloc[:400][["timestamp",*FIELDS,"close_time_ms"]].copy()
            assert ctx.timestamp.iloc[-1]==t-pd.Timedelta(hours=1)
            path=D/"samples"/(name(a,t)+".npz")
            meta=dict(asset=a,issue=str(t),seed=seed_for(a,t),context=hashlib.sha256(
                ctx.to_csv(index=False).encode()).hexdigest(),weights=model.metadata,count=64,T=.7,top_p=.9)
            if not path.exists():
                paths=model.samples(ctx,pd.date_range(t,periods=120,freq="h"),count=64,
                     seed=meta["seed"],temperature=.7,top_p=.9,decode_batch=8)
                np.savez_compressed(path,closes=paths[:,:,3],metadata=json.dumps(meta))
            with np.load(path,allow_pickle=False) as z:
                assert meta==json.loads(str(z["metadata"]))
                closes=z["closes"].astype(float)
            assert closes.shape==(64,120) and np.isfinite(closes).all() and (closes>0).all()
            anchor=float(ctx.close.iloc[-1])
            manifest.append(dict(name=path.name,sha256=sha(path),**{k:meta[k] for k in ("asset","issue","context","seed")}))
            raw=closes.mean(axis=0)
            for h in HORIZONS:
                rows.append(dict(asset=a,issued_at=t,h=h,due=t+pd.Timedelta(hours=h),anchor=anchor,
                     raw=raw[h-1],actual=x.close.iloc[399+h],split="early_"+str(t.year)))
            if len(manifest)%6==0 or len(manifest)==1:
                print(len(manifest),"samples",round(time.monotonic()-start,1),"s",flush=True)
    allrows=pd.DataFrame(rows)
    assert len(allrows)==(46-len(excluded))*2*len(HORIZONS)
    dates=sorted(allrows.issued_at.unique())
    z=allrows[(allrows.h==120)&allrows.issued_at.isin(dates[12:])].copy()
    for i,r in z.iterrows():
        for modelname,asset in [("pooled",None),("separate",r.asset)]:
            k,n,last=fit_scale(allrows,r.issued_at,120,asset,12)
            assert n==dates.index(r.issued_at) and last<=r.issued_at
            z.loc[i,modelname]=k
    ret=z.raw/z.anchor-1
    prices=pd.concat([prediction(z,m,v) for m,v in dict(flat=ret*0,raw=ret,pooled=ret*z.pooled,
                                                       separate=ret*z.separate).items()],ignore_index=True)
    report=score(prices,"flat")
    allr=allrows[allrows.h==120]
    raw_score=score(pd.concat([prediction(allr,"flat",0.),prediction(allr,"raw",allr.raw/allr.anchor-1)]),"flat")
    save("03_history",__file__,{"endpoints.csv":allrows,"scales.csv":z,"calibrated_metrics.csv":report,
        "raw_metrics.csv":raw_score},{"manifest.json":dict(samples=manifest,model=model.metadata,parity=parity)},
        dict(scheduled=46,included=len(dates),excluded_gaps=sorted(map(str,excluded)),warmup=12,
        input_sha256=sha(D/"windows_h1.csv"),sources_sha256=sha(D/"sources.json"),device=model.device))
    print(raw_score[raw_score.method=="raw"].round(4).to_string(index=False),flush=True)
    print(report[report.split=="combined"].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["fetch","run"])
    args=p.parse_args()
    if args.mode=="fetch": acquire()
    else: infer()
