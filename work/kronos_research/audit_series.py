"""Read stored forecasts and recompute timeline, endpoint and path diagnostics without Torch."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from series_common import DIR,ASSETS,DATES,frames,load,sha,seed_for,score,fit_scale,prediction
from series_07_heads import reference


def compare(got,expected,keys,names):
    got=got.set_index(keys).sort_index()
    expected=expected.set_index(keys).sort_index()
    assert got.index.is_unique and got.index.equals(expected.index)
    np.testing.assert_allclose(got[names].to_numpy(float),expected[names].to_numpy(float),
                               equal_nan=True,rtol=1e-9,atol=1e-9)


def audit_history():
    folder=DIR/"03_history"
    evidence=load(folder/"verification.json")
    source=load(folder/"sources.json")
    report=load(folder/"manifest.json")
    bars=pd.read_csv(folder/"windows_h1.csv",parse_dates=["issued_at","timestamp"])
    completeness=[]
    for x in source["records"]:
        t=pd.Timestamp(x["issued_at"])
        asset=x["asset"]
        d=bars[(bars.asset==asset)&(bars.issued_at==t)]
        expected=pd.date_range(t-pd.Timedelta(hours=400),periods=520,freq="h")
        missing=list(map(str,expected.difference(d.timestamp)))
        assert len(d)==x["rows"] and missing==x["missing"]
        assert len(missing)+len(d)==520 and d.timestamp.is_unique
        completeness.append((asset,t,not missing))
    assert len(completeness)==92
    dates={t for a,t,ok in completeness if ok}-{t for a,t,ok in completeness if not ok}
    assert len(dates)==evidence["included"]==41
    assert set((pd.Timestamp(x["issue"]),x["asset"]) for x in report["samples"])=={
        (t,a) for t in dates for a in ASSETS}
    z=pd.read_csv(folder/"endpoints.csv",parse_dates=["issued_at","due"])
    assert len(z)==410
    for x in report["samples"]:
        t=pd.Timestamp(x["issue"])
        asset=x["asset"]
        f=folder/"samples"/x["name"]
        assert sha(f)==x["sha256"]
        with np.load(f,allow_pickle=False) as sample:
            paths=sample["closes"].astype(float)
            meta=json.loads(str(sample["metadata"]))
        assert meta["seed"]==seed_for(asset,t) and meta["context"]==x["context"]
        assert paths.shape==(64,120)
        block=bars[(bars.asset==asset)&(bars.issued_at==t)]
        series=z[(z.asset==asset)&(z.issued_at==t)]
        assert len(series)==5
        for r in series.itertuples():
            assert block.timestamp.iloc[399+r.h]==r.due-pd.Timedelta(hours=1)
            np.testing.assert_allclose([block.close.iloc[399],block.close.iloc[399+r.h],paths[:,r.h-1].mean()],
                                       [r.anchor,r.actual,r.raw],rtol=0,atol=1e-8)
    saved=pd.read_csv(folder/"scales.csv",parse_dates=["issued_at","due"])
    assert len(saved)==58
    for r in saved.itertuples():
        for label,asset in [("pooled",None),("separate",r.asset)]:
            scale,_,_=fit_scale(z,r.issued_at,120,asset,12)
            assert getattr(r,label)==scale
    y=z[z.h==120]
    raw=score(pd.concat([prediction(y,"flat",0.),prediction(y,"raw",y.raw/y.anchor-1)]),"flat")
    compare(raw,pd.read_csv(folder/"raw_metrics.csv"),["split","asset","method"],["mape","hits","n"])
    print("03 verified all scheduled dates, input gaps, retained paths and scale history",flush=True)


def audit_tuning(tag,data):
    folder=DIR/("07_"+tag)
    training=load(folder/"training.json")
    expected=pd.read_csv(folder/"windows.csv",parse_dates=["issued_at"])
    records=[]
    for a in ASSETS:
        spec=training["assets"][a]
        losses=np.array(spec["validation_losses"])
        assert len(losses)==13 and np.isfinite(losses).all()
        assert spec["selected_epoch"]==np.argmin(losses)
        assert spec["best_nonzero"]==1+np.argmin(losses[1:])
        assert pd.Timestamp(spec["train_last_due"])<pd.Timestamp("2026-05-06T12Z")
        assert pd.Timestamp(spec["validation_last_due"])<DATES["old"][0]
        for t in DATES["old"]:
            i=data[a].index.get_loc(t)
            anchor=float(data[a].close.iloc[i-1])
            truth=data[a].close.iloc[i:i+120].to_numpy(float)
            original=reference(tag,a,t,data).mean(0)
            with np.load(folder/"samples"/(a+t.strftime("_%Y%m%d.npz")),allow_pickle=False) as f:
                meta=json.loads(str(f["metadata"]))
                candidate=f["closes"].astype(float)
            assert candidate.shape==(8,120) and meta["seed"]==seed_for(a,t) and meta["asset"]==a
            assert meta["weight"]==spec["trained_head"] and meta["issued_at"]==str(t)
            trained=candidate.mean(0)
            selected=trained if spec["selected_epoch"] else original
            for k,pred in dict(flat=np.full(120,anchor),raw=original,trained=trained,selected=selected).items():
                err=100*abs(pred/truth-1)
                records.append(dict(asset=a,issued_at=t,method=k,split="old",h=120,
                   predicted=pred[-1],anchor=anchor,actual=truth[-1],ape=err[-1],path_mape=err.mean(),
                   hit=np.nan if pred[-1]==anchor else int(np.sign(pred[-1]-anchor)==np.sign(truth[-1]-anchor))))
    got=pd.DataFrame(records)
    assert len(got)==144
    compare(got,expected,["asset","issued_at","method"],["anchor","actual","predicted","ape","path_mape","hit"])
    report=score(got,"raw",aggregate=False)
    compare(report,pd.read_csv(folder/"metrics.csv"),["asset","method"],["n","mape","hits","lo","hi","win_dates"])
    print("07",tag,"verified 36 raw/selected/trained matches",flush=True)


if __name__=="__main__":
    audit_history()
    data=frames()
    for folder in sorted(DIR.glob("07_*/verification.json")):
        audit_tuning(load(folder)["tag"],data)
