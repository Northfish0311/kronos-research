"""Pre-specified forecast comparison, plus a separate audit of saved forward files."""
import os
import sys
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from github_study_data import HERE, OUT, OLD, PAPER, H, LB, ASSETS, DATES, PROTOCOL, plan, write, load, sha, frames

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_PROGRESS_BARS='1')
sys.path[:0] = [str(HERE / "research_ext"), str(HERE / "chronos_ext")]


def feats(d, idx):
    # Every feature at row i is available on the close of row i, before the target.
    c, v = d.close, d.volume
    f = pd.DataFrame(index=d.index)
    for n in (1, 6, 24, 72, 120, 168, 336):
        f[f"ret{n}"] = c.pct_change(n)
    for n in (24, 120, 336):
        f[f"std{n}"] = np.log(c).diff().rolling(n).std()
        f[f"range{n}"] = d.high.rolling(n).max() / d.low.rolling(n).min() - 1
        f[f"volume{n}"] = v / v.rolling(n).mean()
    f["asset_id"] = idx
    return f


def trees(data, jobs):
    import lightgbm as lgb
    assert lgb.__version__ == "4.6.0"
    train, target, test, meta = [], {24:[], H:[]}, [], {}
    ft = {a:feats(data[a], i) for i,a in enumerate(ASSETS)}
    for a in ASSETS:
        d = data[a]
        first = d.index.get_loc(DATES['old'][0])
        ends = np.arange(LB, first-H+1, 12)
        assert d.index[ends[-1]+H-1] < DATES['old'][0]
        train.append(ft[a].iloc[ends-1])
        c = d.close.to_numpy()
        for h in target:
            target[h].append(c[ends+h-1] / c[ends-1]-1)
        meta[a] = dict(training_examples=len(ends), last_train_target_close=str(d.index[ends[-1]+H-1]+pd.Timedelta(hours=1)))
    test=pd.DataFrame([ft[a].iloc[data[a].index.get_loc(t)-1] for _,a,t in jobs]).reset_index(drop=True)
    train=pd.concat(train,ignore_index=True)
    assert np.isfinite(train).all().all() and np.isfinite(test).all().all()
    predictions={}
    for h,y in target.items():
        ds=lgb.Dataset(train,label=np.concatenate(y))
        booster=lgb.train(plan["lgb_params"],ds,num_boost_round=plan["trees"])
        (OUT/f"lgb_{h}h.txt").write_text(booster.model_to_string(), encoding="utf-8")
        predictions[h]=booster.predict(test,num_threads=2)
    write(OUT/"lgb_meta.json",dict(version=lgb.__version__, features=list(train.columns), split=meta))
    return predictions


def bolt(xs):
    import torch
    from chronos import BaseChronosPipeline
    torch.set_num_threads(2)
    rev="b2a474ce261ca45f27a2113e01fc731cf34f9095"
    p=HERE/"bolt_tiny"/rev
    assert sha(p/"model.safetensors")=="75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32"
    assert sha(p/"config.json")=="278f0086733031635fb1c861cb01c1bad6477420c7fcb19381a2993e335785e0"
    pipeline=BaseChronosPipeline.from_pretrained(str(p),device_map="cpu",local_files_only=True)
    assert pipeline.model_prediction_length==64
    med=pipeline.quantiles.index(0.5)
    pred=[]
    with torch.inference_mode():
        for i in range(0,len(xs),10):
            batch=torch.tensor(np.stack(xs[i:i+10]),dtype=torch.float32)
            forecast=pipeline.predict(batch,prediction_length=120,limit_prediction_length=False)
            pred.append(forecast[:,med,:].numpy().astype(float))
    v=np.vstack(pred)
    assert v.shape==(len(xs),120) and np.isfinite(v).all() and (v>0).all()
    return v


def cached_kronos(data,jobs):
    old_cache = pd.read_csv(OLD/"experiments/ridge_20261111/window_metrics.csv")
    old_cache = old_cache.loc[old_cache.split=="test"].set_index(["asset","issued_at"])
    new_cache = {(j["asset"],j["issued_at"]):j for j in load(OUT/"new_samples/manifest.json")}
    engine=load(OUT/"new_samples/engine.json")
    assert engine["parity"]["passed"] and engine["plan_sha256"]==sha(OUT/"plan.json")
    assert engine["engine_sha256"]==sha(HERE/"engine.py") and engine["cached_sha256"]==sha(HERE/"engine_cached.py")
    raw, checks = [], []
    for split,a,t in jobs:
        key=(a,str(t))
        d=data[a]
        i=d.index.get_loc(t)
        if split=="old":
            job=old_cache.loc[key]
            path=OLD/"cache"/job.cache
            assert sha(path)==job.cache_sha256
        else:
            job=new_cache[key]
            path=OUT/"new_samples"/job["file"]
            assert sha(path)==job["sha256"]
        with np.load(path,allow_pickle=False) as z:
            m=json.loads(str(z["metadata"]))
            paths=z["paths"]
        assert m["asset"]==a and m["samples"]==64 and m["lookback"]==LB and m["horizon"]==H
        assert m["temperature"]==.7 and m["top_p"]==.9
        assert m["engine"]["Kronos-mini_sha256"]==engine["metadata"]["Kronos-mini_sha256"]
        assert m["engine"]["Kronos-Tokenizer-2k_sha256"]==engine["metadata"]["Kronos-Tokenizer-2k_sha256"]
        assert paths.shape == (64,H,6) and np.isfinite(paths).all() and (paths[:,:,3]>0).all()
        if split=="old":
            assert m["end"]==i and m["data_sha256"]==PROTOCOL["data_hashes"][a]
        else:
            x=d.iloc[i-LB:i].reset_index(drop=True)
            assert m["issued_at"]==str(t) and hashlib.sha256(x.to_csv(index=False).encode()).hexdigest()==m["context_sha256"]
        invalid=(paths[:,:,1]<paths[:,:,[0,2,3]].max(2))|(paths[:,:,2]>paths[:,:,[0,1,3]].min(2))
        checks.append(dict(asset=a,issued_at=str(t),split=split,invalid=int(invalid.sum()),total=invalid.size,cache_sha256=sha(path)))
        raw.append(paths[:,:,3].astype(float).mean(axis=0))
    pd.DataFrame(checks).to_csv(OUT/"generation_check.csv",index=False)
    return np.array(raw)


def saved(data):
    audit=[]
    for stamp in ("20261103T0200Z","20261106T1400Z","20261106T1500Z","20261111T0800Z"):
        folder=OLD/"forward"/stamp
        s,check=load(folder/"summary.json"),load(folder/"verification.json")
        assert check["passed"] and sha(folder/"summary.json")==check["summary_sha256"]
        t=pd.Timestamp(s['data_snapshot']['issued_after_utc'])
        for a in ASSETS:
            i=data[a].index.get_loc(t)
            c=data[a].close
            actual=c.iloc[i:i+H].to_numpy()
            origin=c.iloc[i-1]
            q=s["assets"][a]
            assert np.isclose(origin,q["last_close"],rtol=0,atol=1e-8)
            file=folder/(a+"_forecast.csv")
            f=pd.read_csv(file)
            assert pd.DatetimeIndex(pd.to_datetime(f.close_time_utc,utc=True)).equals(pd.date_range(t+pd.Timedelta(hours=1),periods=H,freq='h'))
            for h,row in q["points"].items():
                assert abs(f.forecast_close.iloc[int(h)-1]-row["forecast"])<1e-7
            np.testing.assert_allclose(f.flat_baseline.to_numpy(),origin,atol=1e-8,rtol=0)
            rec=dict(issued_at=str(t),asset=a,anchor=origin,actual=actual[-1],forecast=f.forecast_close.iloc[-1],
                     actual_return_pct=(actual[-1]/origin-1)*100,forecast_return_pct=(f.forecast_close.iloc[-1]/origin-1)*100,
                     hit=int(np.sign(actual[-1]-origin)==np.sign(f.forecast_close.iloc[-1]-origin)),forecast_sha256=sha(file))
            for key in ['forecast_close','flat_baseline','raw_mean64']:
                error=np.abs(f[key].to_numpy()/actual-1)*100
                rec[key+'_path']=error.mean()
                rec[key+'_endpoint']=error[-1]
            audit.append(rec)
    pd.DataFrame(audit).to_csv(OUT/"saved_forecasts.csv",index=False)


def main():
    data=frames()
    saved(data)
    jobs=[(s,a,t) for s,ts in DATES.items() for t in ts for a in ASSETS]
    xs,ys=[],[]
    for s,a,t in jobs:
        d=data[a];i=d.index.get_loc(t)
        xs.append(d.close.iloc[i-LB:i].to_numpy(float))
        ys.append(d.close.iloc[i:i+H].to_numpy(float))
    history,actual=np.stack(xs),np.stack(ys)
    assert history.shape==(50,400) and actual.shape==(50,120)
    last=history[:,-1,None]
    raw=cached_kronos(data,jobs)
    spec=load(OLD/"selection.json")["spec"]
    assert spec["bins"]==[.5,.85,.75,.8,.5]
    paths=dict(flat=np.repeat(last,H,axis=1),kronos_raw=raw,kronos_calibrated=last+(raw-last)*np.asarray(spec["scale"]))
    pred=trees(data,jobs)
    paths["chronos_bolt"]=bolt(xs)
    models=[*paths,"lightgbm"]
    recs,signals=[],[]
    for j,(split,a,t) in enumerate(jobs):
        anchor=last[j,0]
        signal=dict(split=split,asset=a,issued_at=str(t),anchor=anchor,momentum=anchor/history[j,-121]-1)
        for name in models:
            prices={h:(paths[name][j,h-1] if name in paths else anchor*(1+pred[h][j])) for h in (24,H)}
            assert all(np.isfinite(p) and p>0 for p in prices.values())
            row=dict(split=split,asset=a,issued_at=str(t),model=name,anchor=anchor)
            if name in paths:
                row['path_mape']=float(100*np.mean(np.abs(paths[name][j]/actual[j]-1)))
            for h,p in prices.items():
                y=actual[j,h-1]
                row[f"p{h}"]=p;row[f"y{h}"]=y
                row[f"ape{h}"]=float(abs(p/y-1)*100)
                if name!="flat":
                    row[f"hit{h}"]=int(np.sign(p-anchor)==np.sign(y-anchor))
            recs.append(row)
            if name!="flat": signal[name]=prices[H]/anchor-1
        signals.append(signal)
    df=pd.DataFrame(recs);sig=pd.DataFrame(signals)
    df.to_csv(OUT/"predictions.csv",index=False)
    sig.to_csv(OUT/"signals.csv",index=False)
    np.savez_compressed(OUT/"close_paths.npz",actual=actual,**paths)
    reference=pd.read_csv(PAPER/"signals.csv").sort_values(['asset','issued_at'])
    orig=sig[sig.split=='old'].sort_values(['asset','issued_at'])
    for a,b in [('momentum','momentum_return'),('kronos_raw','raw_return'),('kronos_calibrated','calibrated_return')]:
        np.testing.assert_allclose(orig[a],reference[b],rtol=0,atol=1e-12)
    stats=[]
    for split,dates in DATES.items():
        for asset in ["ALL",*ASSETS]:
            sample=df[df.split==split]
            if asset!="ALL": sample=sample[sample.asset==asset]
            tab=sample.pivot(index='issued_at',columns=['model','asset'],values='ape120')
            assert not tab.isna().any().any() and len(tab)==len(dates)
            draw=np.random.default_rng(314159).integers(0,len(tab),size=(10000,len(tab)))
            for name in models:
                g=sample[sample.model==name]
                delta=(tab[name]-tab["flat"]).mean(axis=1).to_numpy()
                lo,hi=np.quantile(delta[draw].mean(axis=1),[.025,.975])
                stats.append(dict(split=split,asset=asset,model=name,n=len(g),ape120=g.ape120.mean(),
                    ape24=g.ape24.mean(),path_mape=g.path_mape.mean(),hit120=g.hit120.sum(min_count=1),
                    hit24=g.hit24.sum(min_count=1),delta120=delta.mean(),ci_low=lo,ci_high=hi))
    summary=pd.DataFrame(stats)
    summary.to_csv(OUT/"forecast_metrics.csv",index=False)
    print(summary[summary.asset=="ALL"].round(4).to_string(index=False))
    write(OUT/"forecast_manifest.json",dict(plan_sha256=sha(OUT/"plan.json"),script=sha(Path(__file__)),
            files={p:sha(OUT/p) for p in ['predictions.csv','signals.csv','saved_forecasts.csv','close_paths.npz','generation_check.csv',
                  'lgb_meta.json','lgb_24h.txt','lgb_120h.txt','forecast_metrics.csv']}))


if __name__=="__main__":
    main()
