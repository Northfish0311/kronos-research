"""Rolling H120 log-price interval comparison on the two matched panels."""
import math
from pathlib import Path
import numpy as np
import pandas as pd

from series_common import ASSETS, DIR, cache_jobs, frames, load, sample, save, sha
from series_09_probability import read_windows

BASE = DIR/"17_intervals"
PLAN = sha(BASE/"protocol.json")
assert PLAN == "65c8b7a60d08358f54fae87d3a0151ed55835cae7e3e548708f3cf99f68bd709"
SPECS = {"flat_constant":("anchor","constant"), "flat_rv":("anchor","rv"),
         "half_constant":("mid","constant"), "half_rv":("mid","rv"), "half_paths":("mid","dispersion")}


def panel():
    data = frames()
    source = read_windows()
    rows = []

    def add(a,t,ctx,values):
        assert values.shape == (64,120) and len(ctx)==400
        assert pd.DatetimeIndex(ctx.timestamp).equals(pd.date_range(end=t, periods=401, freq="h")[:-1])
        v = values[:,-1]
        rv = np.linalg.norm(np.diff(np.log(ctx.close.to_numpy()[-121:])))
        lo,hi = np.quantile(v,[.1,.9])
        p = ctx.close.iloc[-1]
        rows.append(dict(asset=a, issued_at=t, anchor=p, mid=(p+v.mean())/2, rv=rv,
                         constant=1., dispersion=np.log(v).std(), low=lo, high=hi))

    for job in cache_jobs():
        ctx,_,x,_ = sample(data,job)
        add(job[1],job[2],ctx,x)
    old = DIR/"03_history"
    bars = pd.read_csv(old/"windows_h1.csv",parse_dates=["issued_at","timestamp"])
    for item in load(old/"manifest.json")["samples"]:
        a,t = item["asset"],pd.Timestamp(item["issue"])
        ctx = bars[(bars.asset==a)&(bars.issued_at==t)].iloc[:400]
        path = old/"samples"/item["name"]
        assert sha(path)==item["sha256"]
        with np.load(path,allow_pickle=False) as z:
            add(a,t,ctx,z["closes"].astype(float))
    tab = source[["asset","issued_at","anchor","due","phase","split","exit"]].merge(
        pd.DataFrame(rows),on=["asset","issued_at","anchor"],validate="one_to_one")
    assert len(tab)==192 and (tab[["rv","dispersion"]]>0).all().all()
    return tab


def predict(hist, pair):
    assert len(pair)==2 and set(pair.asset)==set(ASSETS) and pair.issued_at.nunique()==1
    assert hist.due.max()<=pair.issued_at.iloc[0] and hist.groupby("issued_at").size().eq(2).all()
    assert "exit" not in pair and hist.phase.eq(pair.phase.iloc[0]).all()
    k = math.ceil((len(hist)+1)*.8)
    out = {"raw":(pair.low,pair.high)}
    for key,(center,scale) in SPECS.items():
        scores = np.abs(np.log(hist.exit/hist[center]))/hist[scale]
        half = np.sort(scores)[k-1]*pair[scale]
        out[key] = (pair[center]*np.exp(-half),pair[center]*np.exp(half))
    return out


def evaluate(tab):
    rows = []
    for phase, block in tab.groupby("phase"):
        for t,pair in block[block.split!="train"].groupby("issued_at"):
            history = block[block.due<=t]
            for name,(lo,hi) in predict(history,pair.drop(columns="exit")).items():
                assert ((lo>0)&(hi>lo)).all()
                gap = (lo-pair.exit).clip(lower=0)+(pair.exit-hi).clip(lower=0)
                z = pair[["issued_at","phase","split","asset","anchor","exit"]].copy()
                rows.append(z.assign(method=name,n_history=len(history),latest_due=history.due.max(),
                    lower=lo,upper=hi,covered=gap==0,below=pair.exit<lo,above=pair.exit>hi,
                    half_width_pct=50*(hi-lo)/pair.anchor,score=100*(hi-lo+10*gap)/pair.anchor))
    windows = pd.concat(rows,ignore_index=True)
    assert len(windows)==648
    results = []
    for phase, block in windows.groupby("phase"):
        groups = [("combined",block)]
        if phase=="recent":
            groups.extend(block.groupby("split"))
        for split,part in groups:
            for asset in ["ALL",*ASSETS]:
                d = part if asset=="ALL" else part[part.asset==asset]
                assert d.groupby(["method","issued_at"]).size().eq(2 if asset=="ALL" else 1).all()
                daily = d.pivot_table(index="issued_at",columns="method",values="score")
                assert not daily.isna().any().any()
                draws = np.random.default_rng(20261228).integers(len(daily),size=(10000,len(daily)))
                for name,g in d.groupby("method"):
                    diff = (daily[name]-daily.half_constant).to_numpy()
                    lo,hi = np.percentile(diff[draws].mean(axis=1),[2.5,97.5])
                    results.append(dict(phase=phase,split=split,asset=asset,method=name,n=len(g),dates=len(daily),
                        covered=g.covered.sum(),below=g.below.sum(),above=g.above.sum(),
                        half_width_pct=g.half_width_pct.mean(),score=g.score.mean(),vs_half_constant=diff.mean(),
                        lo=lo,hi=hi,better=(diff< -1e-12).sum(),worse=(diff>1e-12).sum()))
    return windows,pd.DataFrame(results)


def run():
    table = panel()
    windows,scores = evaluate(table)
    assert len(scores)==72
    check = pd.read_csv(DIR/"15_risk/windows.csv",parse_dates=["issued_at"])
    x = table.merge(check[["asset","issued_at","rv120"]],on=["asset","issued_at"],validate="one_to_one")
    assert len(x)==108
    np.testing.assert_allclose(x.rv,x.rv120,atol=1e-12,rtol=0)
    save("17_intervals",__file__,{"panel.csv":table,"windows.csv":windows,"scores.csv":scores},{},
         dict(protocol_sha256=PLAN,derived_from=load(BASE/"protocol.json")["source"],
              matched=108,dates=54,nominal=.8,paths=64))
    print(scores.query("asset=='ALL'").round(4).to_string(index=False))


if __name__ == "__main__":
    run()
