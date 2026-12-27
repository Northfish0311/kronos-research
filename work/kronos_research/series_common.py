"""Shared causal regression, cache and paired scoring routines for the numbered studies."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from github_study_data import PROJECT, OLD, OUT, DATES, PROTOCOL, ASSETS, load, sha, write, frames

DIR=PROJECT/"outputs/kronos-series-20261227"
F=PROJECT/"outputs/kronos-factors-20261227"
PREV=PROJECT/"outputs/kronos-stars-20261227"
PLAN=load(DIR/"plan.json")
HORIZONS=(4,12,24,72,120)
PRICES=["ret24","ret120","ret336","vol24","vol120","range120"]
VOLUME=["quote_ratio24_120","signed_quote24","vwap_dev24"]
CROSS=["market_ret24","market_ret120","relative_ret24","relative_ret120"]
CUTOFF=pd.Timestamp("2026-05-06T12Z")
if not __debug__: raise RuntimeError("Assertions required")
assert sha(DIR/"plan.json")=="60e0e5f3827181264c26bef0640329074be285fcd5397369c31b7d0b1ce943a5"


def inputs():
    for k in ["training_sample","forecasts","observations"]:
        assert sha(F/(k+".csv"))==PLAN["inputs"][k]
    tr,obs=[pd.read_csv(F/(n+".csv"),parse_dates=["issued_at","due"]) for n in ["training_sample","observations"]]
    assert tr.due.max()<=CUTOFF and len(obs)==220
    assert not obs.duplicated(["asset","issued_at","h"]).any()
    for table in [tr,obs]:
        assert (table.due==table.issued_at+pd.to_timedelta(table.h,unit="h")).all()
        assert (table.groupby(["issued_at","h"]).asset.nunique()==2).all()
    return tr,obs


def model(train, test, keys, y=None, logistic=False):
    assert train.due.max()<=test.issued_at.min()
    X=train[keys].to_numpy(float)
    center, scale=X.mean(0),X.std(0)
    assert (scale>1e-12).all()
    def transform(table):
        return np.c_[np.ones(len(table)),np.clip((table[keys].to_numpy(float)-center)/scale,-5,5)]
    x,z=transform(train),transform(test)
    y=np.asarray(train.target if y is None else y,float)
    reg=np.diag([0.]+[len(train)*.1]*len(keys))
    sigmoid=lambda a:1/(1+np.exp(-np.clip(a,-35,35)))
    if logistic:
        w=np.zeros(x.shape[1])
        for _ in range(40):
            p=sigmoid(x@w)
            d=np.linalg.solve(x.T@((p*(1-p))[:,None]*x)+reg,x.T@(p-y)+reg@w)
            w-=d
            if abs(d).max()<1e-10: break
        else: raise RuntimeError("No convergence")
    else:
        w=np.linalg.solve(x.T@x+reg,x.T@y)
    return (sigmoid(z@w) if logistic else z@w),dict(features=keys,mean=center.tolist(),std=scale.tolist(),
        weights=w.tolist(),n=len(train),latest_label=str(train.due.max()))


def fit_scale(rows,at,h,asset=None,min_dates=30):
    x=rows[(rows.h==h)&(rows.due<=at)].sort_values(["issued_at","asset"])
    assert x.issued_at.nunique()>=min_dates and x.groupby("issued_at").asset.nunique().eq(2).all()
    if asset is not None: x=x[x.asset==asset]
    assert x.due.max()<=at and x.issued_at.max()<at
    grid=np.arange(21)/20
    pred=x.anchor.to_numpy()[:,None]+(x.raw-x.anchor).to_numpy()[:,None]*grid
    y=x.actual.to_numpy()[:,None]
    return float(grid[np.argmin((abs(pred-y)/y).mean(0))]),x.issued_at.nunique(),x.due.max()


def prediction(test, method, ret):
    x=test[["split","issued_at","asset","h","anchor","actual"]].copy()
    x["method"]=method
    x["return"]=np.asarray(ret,float)
    x["predicted"]=x.anchor*(1+x["return"])
    assert np.isfinite(x.predicted).all() and (x.predicted>0).all()
    x["ape"]=100*abs(x.predicted-x.actual)/x.actual
    x["hit"]=np.where((x.predicted==x.anchor)|(x.anchor==x.actual),np.nan,
                      ((x.predicted-x.anchor)*(x.actual-x.anchor)>0).astype(float))
    return x


def score(rows,ref="fixed",aggregate=True):
    assert not rows.duplicated(["issued_at","asset","method","h"]).any()
    collect=[]
    for h,block in rows.groupby("h"):
        for split in list(block.split.unique())+(["combined"] if aggregate else []):
            u=block if split=="combined" else block[block.split==split]
            for a in ["ALL",*ASSETS]:
                d=u if a=="ALL" else u[u.asset==a]
                assert d.groupby(["issued_at","method"]).size().eq(2 if a=="ALL" else 1).all()
                pivot=d.pivot_table(index="issued_at",columns="method",values="ape")
                assert not pivot.isna().any().any() and ref in pivot and "flat" in pivot
                indices=np.random.default_rng(20261227).integers(len(pivot),size=(10000,len(pivot)))
                for name in pivot:
                    z=d[d.method==name]
                    diff=(pivot[name]-pivot[ref]).to_numpy()
                    ci=np.percentile(diff[indices].mean(axis=1),[2.5,97.5])
                    collect.append(dict(split=split,h=h,asset=a,method=name,dates=len(pivot),n=len(z),
                        mape=z.ape.mean(),vs_flat_pp=(pivot[name]-pivot.flat).mean(),ref=ref,
                        vs_ref_pp=diff.mean(),lo=ci[0],hi=ci[1],win_dates=(diff< -1.e-10).sum(),
                        hits=int(z.hit.sum()),directions=z.hit.count(),abstain=z.hit.isna().sum()))
    return pd.DataFrame(collect)


def save(folder,source,tables,notes,checks):
    dest=DIR/folder
    dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/"verification.json").exists(),"Use a new directory for a different run"
    files={}
    for name,obj in {**tables,**notes}.items():
        if name.endswith(".csv"): obj.to_csv(dest/name,index=False)
        else: write(dest/name,obj)
        files[name]=sha(dest/name)
    write(dest/"verification.json",dict(passed=True,plan_sha256=sha(DIR/"plan.json"),
        source_sha256=sha(Path(source)),common_sha256=sha(Path(__file__)),files=files,**checks))
    print(folder,"verified",checks,flush=True)


def cache_jobs():
    w=pd.read_csv(OLD/"experiments/ridge_20261111/window_metrics.csv").set_index(["asset","issued_at"])
    for x in PROTOCOL["windows"]:
        a,t=x["asset"],x["issued_at"]
        row=w.loc[a,t]
        yield ("old" if x["split"]=="test" else x["split"],a,pd.Timestamp(t),OLD/"cache"/row.cache,row.cache_sha256)
    for x in load(OUT/"new_samples/manifest.json"):
        yield ("later",x["asset"],pd.Timestamp(x["issued_at"]),OUT/"new_samples"/x["file"],x["sha256"])


def seed_for(a,t):
    return int(hashlib.sha256((a+str(t-pd.Timedelta(hours=1))+str(PROTOCOL["seed"])).encode()).hexdigest()[:8],16)


def context_digest(ctx):
    """Use the original Windows CSV representation on every replay platform."""
    return hashlib.sha256(ctx.to_csv(index=False, lineterminator="\r\n").encode("utf-8")).hexdigest()


def sample(data,job):
    split,a,t,path,digest=job
    i=data[a].index.get_loc(t)
    ctx=data[a].iloc[i-400:i].reset_index(drop=True)
    assert sha(path)==digest
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        paths=z["paths"]
    assert meta["asset"]==a and meta["seed"]==seed_for(a,t) and meta["samples"]==64
    assert (meta["lookback"],meta["horizon"],meta["temperature"],meta["top_p"])==(400,120,.7,.9)
    assert meta["engine"]["Kronos-mini_sha256"]=="a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c"
    assert meta["engine"]["Kronos-Tokenizer-2k_sha256"]=="b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717"
    if split=="later":
        assert str(t)==meta["issued_at"] and context_digest(ctx)==meta["context_sha256"]
    else: assert meta["end"]==i and meta["data_sha256"]==PROTOCOL["data_hashes"][a]
    assert paths.shape==(64,120,6) and np.isfinite(paths).all() and (paths[:,:,3]>0).all()
    return ctx,float(ctx.close.iloc[-1]),paths[:,:,3].astype(float),data[a].close.iloc[i:i+120].to_numpy(float)
