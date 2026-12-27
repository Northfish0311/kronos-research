"""Compare raw mean close at each fixed endpoint against last price on the same dates."""
import numpy as np
import pandas as pd
from series_common import (DIR,HORIZONS,DATES,cache_jobs,frames,load,prediction,sample,save,score,sha)


def run():
    data=frames()
    p=DIR/"03_history"
    verified=load(p/"verification.json")
    assert verified["input_sha256"]==sha(p/"windows_h1.csv")
    assert verified["files"]["manifest.json"]==sha(p/"manifest.json")
    early=pd.read_csv(p/"windows_h1.csv",parse_dates=["timestamp","issued_at"])
    rows=[]
    def add(split,a,t,anchor,closes,truth):
        assert closes.shape==(64,120) and len(truth)==120
        for h in HORIZONS:
            rows.append(dict(split=split,asset=a,issued_at=t,h=h,anchor=anchor,
                        raw=closes[:,h-1].mean(),actual=truth[h-1]))
    for j in cache_jobs():
        if j[0] in DATES:
            _,anchor,paths,actual=sample(data,j)
            add(*j[:3],anchor,paths,actual)
    for job in load(p/"manifest.json")["samples"]:
        f=p/"samples"/job["name"]
        assert sha(f)==job["sha256"]
        t=pd.Timestamp(job["issue"])
        a=job["asset"]
        df=early[(early.asset==a)&(early.issued_at==t)]
        assert len(df)==520 and df.timestamp.iloc[400]==t
        with np.load(f,allow_pickle=False) as z:
            add("historical",a,t,df.close.iloc[399],z["closes"].astype(float),df.close.iloc[400:].to_numpy())
    x=pd.DataFrame(rows)
    assert len(x)==660 and x.groupby(["issued_at","asset"]).size().eq(5).all()
    x["down"]=x.actual<x.anchor
    prices=pd.concat([prediction(x,"flat",0.),prediction(x,"raw",x.raw/x.anchor-1)],ignore_index=True)
    results=[]
    for phase,mask in [("2026",prices.split.isin(DATES)),("2021_2024",prices.split=="historical")]:
        d=prices[mask]
        report=score(d,"flat",aggregate=phase=="2026")
        report["phase"]=phase
        for i,row in report.iterrows():
            z=d[(d.h==row.h)&(d.method==row.method)]
            if row.asset!="ALL":z=z[z.asset==row.asset]
            if row.split!="combined":z=z[z.split==row.split]
            assert len(z)==row.n
            report.loc[i,"always_down_hits"]=int((z.actual<z.anchor).sum())
            report.loc[i,"always_up_hits"]=int((z.actual>z.anchor).sum())
        results.append(report)
    result=pd.concat(results,ignore_index=True)
    agg=result[(result.asset=="ALL")&result.split.isin(["combined","historical"])]
    for phase,ref in [("2026",3.91139),("2021_2024",7.34617)]:
        v=agg[(agg.phase==phase)&(agg.h==120)&(agg.method=="raw")]
        assert len(v)==1 and abs(v.mape.iloc[0]-ref)<1e-5
    save("05_horizons",__file__,{"windows.csv":prices,"metrics.csv":result},{},
         dict(same_paths=True,early_dates=41,recent_dates=25,asset_horizons=len(x),samples=64))
    print(agg[agg.method=="raw"][["phase","h","n","mape","vs_flat_pp","lo","hi","hits","always_down_hits","always_up_hits"]].round(5).to_string(index=False))


if __name__=="__main__": run()
