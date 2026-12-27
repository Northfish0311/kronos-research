"""Match funding, historical open interest and spot taker flow by observation time."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io
import time
import zipfile
import requests
import numpy as np
import pandas as pd
from series_common import (ASSETS, OLD, OUT, DIR, DATES, PRICES, VOLUME, inputs, model, prediction,
                           score, save, sha, write, frames, load)

D=DIR/"04_flows"
RAW=D/"raw"
FUND="https://fapi.binance.com/fapi/v1/fundingRate"
OI="https://data.binance.vision/data/futures/um/daily/metrics"
HOUR=pd.Timedelta(hours=1)


def pool():
    train,obs=inputs()
    anchors=sorted(train[train.h==120].issued_at.unique())[::5]
    train=train[(train.h==120)&train.issued_at.isin(anchors)].copy()
    train["split"]="train"
    test=obs[(obs.h==120)&obs.split.isin(DATES)]
    cols=["asset","issued_at","due","h","split","anchor","actual","target",*PRICES,*VOLUME]
    return pd.concat([train[cols],test[cols]],ignore_index=True)


def fetch(session,url,dest,params=None):
    if dest.is_file():return True
    for i in range(3):
        try:
            r=session.get(url,params=params,timeout=(6,15))
            if r.status_code==404: return False
            r.raise_for_status()
            if dest.suffix==".zip":
                if not zipfile.is_zipfile(io.BytesIO(r.content)):raise ValueError("Not zip")
            elif not isinstance(r.json(),list) or not len(r.json()):raise ValueError("Empty response")
            dest.write_bytes(r.content)
            return True
        except (requests.RequestException,ValueError):
            if i==2:return False
            time.sleep(i+1)


def acquire():
    RAW.mkdir(exist_ok=True,parents=True)
    req=pool()
    def worker(tasks):
        s=requests.Session()
        s.trust_env=False
        for a,t in tasks:
            label=a+"-metrics-"+t.strftime("%Y-%m-%d")+".zip"
            url=OI+"/"+a+"/"+label
            ok=fetch(s,url,RAW/label)
            if not ok: print("Unavailable",label,flush=True)
    for a in ASSETS:
        s=requests.Session()
        s.trust_env=False
        t=req.issued_at.min()-pd.Timedelta(days=3)
        end=req.issued_at.max()
        while t<end:
            upper=min(t+pd.Timedelta(days=160),end)
            params=dict(symbol=a,startTime=int(t.timestamp()*1000),endTime=int(upper.timestamp()*1000)-1,limit=1000)
            f=RAW/(a+"-funding-"+t.strftime("%Y-%m-%d")+".json")
            assert fetch(s,FUND,f,params),f
            assert len(load(f))<1000
            t=upper
        print(a,"funding ok",flush=True)
    jobs=[(r.asset,r.issued_at) for r in req.itertuples()]
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(worker,[jobs[i::4] for i in range(4)]))
    print("Open interest files",len(list(RAW.glob("*.zip"))),"/",len(jobs),flush=True)


def prepare():
    data=frames()
    req=pool()
    audit,report=[],[]
    files={}
    for a in ASSETS:
        k=[]
        for base in [OLD/"data",OUT/"extension"]:
            meta=load(base/(a+".meta.json"))
            for q in meta["pages"]:
                p=base/Path(q["file"].replace(chr(92),"/"))
                assert sha(p)==q["sha256"]
                k.extend(load(p))
        d=data[a]
        assert pd.DatetimeIndex(pd.to_datetime([x[0] for x in k],unit="ms",utc=True)).equals(d.index)
        np.testing.assert_allclose([float(x[7]) for x in k],d.amount,rtol=1e-12)
        buy=pd.Series([float(x[10]) for x in k],index=d.index)
        assert ((buy>=0)&(buy<=d.amount+1e-5)).all()
        imbalance=2*buy.rolling(24).sum()/d.amount.rolling(24).sum()-1
        funding=[]
        for p in sorted(RAW.glob(a+"-funding-*.json")):
            files[p.name]=sha(p)
            funding.extend(load(p))
        assert all(x["symbol"]==a for x in funding)
        funds=pd.Series([float(x["fundingRate"]) for x in funding],index=pd.to_datetime(
            [x["fundingTime"] for x in funding],unit="ms",utc=True)).sort_index()
        assert funds.index.is_unique
        for r in req[req.asset==a].itertuples():
            t=r.issued_at
            f=funds[(funds.index<=t-HOUR)&(funds.index>t-25*HOUR)]
            p=RAW/(a+"-metrics-"+t.strftime("%Y-%m-%d")+".zip")
            rec=dict(asset=a,issued_at=t,reason="ok")
            audit.append(rec)
            if f.empty or t-f.index[-1]>10*HOUR or len(f)<3:
                rec["reason"]="funding_unavailable"
                continue
            if not p.is_file():
                rec["reason"]="oi_file_unavailable"
                continue
            files[p.name]=sha(p)
            with zipfile.ZipFile(p) as z:
                assert len(z.namelist())==1
                rows=pd.read_csv(z.open(z.namelist()[0]))
            assert rows.symbol.eq(a).all()
            rows.index=pd.to_datetime(rows.create_time,utc=True)
            v=rows.sum_open_interest.astype(float).sort_index()
            v=v[(v.index<=t-HOUR)&(v>0)]
            early=v[v.index<=t-3*HOUR]
            if v.empty or early.empty or t-HOUR-v.index[-1]>pd.Timedelta(minutes=15) or t-3*HOUR-early.index[-1]>pd.Timedelta(minutes=15):
                rec["reason"]="oi_too_old"
                continue
            assert v.index[-1]<=t-HOUR and f.index[-1]<=t-HOUR and early.index[-1]<=t-3*HOUR
            vol=d.volume.loc[t-24*HOUR:t-HOUR].sum()
            report.append(dict(asset=a,issued_at=t,oi_time=v.index[-1],early_oi_time=early.index[-1],
                 funding_time=f.index[-1],funding_24h=f.sum(),flow_24h=imbalance.loc[t-HOUR],
                 oi_change=np.log(v.iloc[-1]/early.iloc[-1]),oi_ratio=np.log(v.iloc[-1]/vol)))
    pd.DataFrame(audit).to_csv(D/"availability.csv",index=False)
    pd.DataFrame(report).to_csv(D/"features.csv",index=False)
    write(D/"sources.json",dict(funding=FUND,oi=OI,spot="Binance H1 field 10, reported taker buy quote amount",
        files=files,lag="OI / funding observations at least one hour old. Public archives can be revised."))
    print(pd.DataFrame(audit).reason.value_counts())


def run():
    req=pool()
    features=pd.read_csv(D/"features.csv")
    for col in ["issued_at","oi_time","early_oi_time","funding_time"]:
        features[col]=pd.to_datetime(features[col],utc=True,format="mixed")
    assert ((features.oi_time<=features.issued_at-HOUR)&(features.funding_time<=features.issued_at-HOUR)&
            (features.early_oi_time<=features.issued_at-3*HOUR)).all()
    tab=req.merge(features,on=["asset","issued_at"],validate="one_to_one")
    tab=tab[tab.groupby("issued_at").asset.transform("size")==2].copy()
    tr=tab[tab.split=="train"]
    te=tab[tab.split!="train"]
    assert len(tr)==212 and te.issued_at.nunique()==25 and te.split.nunique()==2
    assert tr.due.max()<=te.issued_at.min()
    te=te.merge(pd.read_csv(DIR/"01_assets/windows.csv",parse_dates=["issued_at"]).query(
        "h==120 and method=='fixed'")[["asset","issued_at","predicted"]],on=["asset","issued_at"],validate="one_to_one")
    frozen=te.predicted/te.anchor-1
    results=[prediction(te,"fixed",frozen),prediction(te,"flat",0.)]
    params={}
    for name,extra in dict(control=[],taker=["flow_24h"],funding=["funding_24h"],oi=["oi_change","oi_ratio"],
                      combined_flow=["flow_24h","funding_24h","oi_change","oi_ratio"]).items():
        z,params[name]=fit(tr,te,extra)
        z=np.clip(z,-.3,.3)
        results.append(prediction(te,name,z))
        if name in ("control","combined_flow"):
            results.append(prediction(te,"fusion_"+name,(z+frozen)/2))
    rows=pd.concat(results,ignore_index=True)
    metrics=score(rows,"control")
    pair=score(rows[rows.method.isin(["flat","fusion_control","fusion_combined_flow"])],"fusion_control")
    save("04_flows",__file__,{"windows.csv":rows,"metrics.csv":metrics,"paired.csv":pair,
           "matched_input.csv":tab},{"coefficients.json":params},
         dict(train_dates=len(tr)//2,test_dates=len(te)//2,requested_dates=len(req)//2,
              input_sha256=sha(D/"features.csv"),availability_sha256=sha(D/"availability.csv"),
              sources_sha256=sha(D/"sources.json"),latest_train_due=str(tr.due.max())))
    print(metrics[metrics.asset=="ALL"].pivot(index="method",columns="split",values="mape").round(4))
    print(pair[(pair.asset=="ALL")&(pair.method=="fusion_combined_flow")].round(4).to_string(index=False))


def fit(tr,te,extra):
    def add(x):return x.assign(eth=(x.asset=="ETHUSDT").astype(float))
    return model(add(tr),add(te),PRICES+VOLUME+["eth"]+extra)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["fetch","prepare","run"])
    args=p.parse_args()
    {"fetch":acquire,"prepare":prepare,"run":run}[args.mode]()
