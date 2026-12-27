"""Frozen two-year factor comparison for BTC and ETH hourly closes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from github_study_data import ASSETS, DATES, OLD, OUT, PROJECT, frames, load, plan, sha, write
from github_replay import accounting, run_bt, stats
from verify_starred_methods import load_sample

HERE = Path(__file__).resolve().parent
DEST = PROJECT / "outputs/kronos-factors-20261227"
PREVIOUS = PROJECT / "outputs/kronos-stars-20261227"
CONFIG = load(DEST / "plan.json")
HORIZONS = (24, 120)
CUTOFF = pd.Timestamp(CONFIG["training_cutoff"])
START = pd.Timestamp(CONFIG["training_start"])
P_GROUPS = CONFIG["feature_groups"]
VARIANTS = CONFIG["variants"]
MODELS = ("flat", "kronos_raw", "kronos_calibrated", "lightgbm",
          "price", "price_volume", "price_cross", "all", "fusion")


def preflight():
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled")
    for folder, family in ((OLD, "old"), (OUT, "study"), (PREVIOUS, "previous")):
        for file, digest in CONFIG["pinned"][family].items():
            assert sha(folder / file) == digest, file
    assert CUTOFF == pd.Timestamp("2026-05-06T12:00:00Z")
    assert START == pd.Timestamp("2024-11-19T04:00:00Z")
    assert ASSETS == ["BTCUSDT", "ETHUSDT"]
    assert CONFIG["training_stride_hours"] == 24
    assert CONFIG["horizons"] == list(HORIZONS)
    assert plan["threshold"] == .005 and plan["fee"] == .001 and plan["slippage"] == .0005


def basis(data):
    features = {}
    for asset, d in data.items():
        p = d.close
        x = pd.DataFrame(index=d.index)
        log = np.log(p).diff()
        x["ret24"] = p.pct_change(24)
        x["ret120"] = p.pct_change(120)
        x["ret336"] = p.pct_change(336)
        x["vol24"] = log.rolling(24).std() * np.sqrt(24)
        x["vol120"] = log.rolling(120).std() * np.sqrt(120)
        x["range120"] = d.high.rolling(120).max() / d.low.rolling(120).min() - 1
        q24 = d.amount.rolling(24).sum()
        q120 = d.amount.rolling(120).sum()
        v24 = d.volume.rolling(24).sum()
        x["quote_ratio24_120"] = np.log(q24 * 5 / q120)
        x["signed_quote24"] = (np.sign(d.close - d.open) * d.amount).rolling(24).sum() / q24
        x["vwap_dev24"] = p / (q24 / v24) - 1
        features[asset] = x
    for asset in ASSETS:
        other = next(a for a in ASSETS if a != asset)
        x = features[asset]
        y = features[other]
        x["market_ret24"] = (x.ret24 + y.ret24) / 2
        x["market_ret120"] = (x.ret120 + y.ret120) / 2
        x["relative_ret24"] = x.ret24 - y.ret24
        x["relative_ret120"] = x.ret120 - y.ret120
        x["asset_eth"] = float(asset == "ETHUSDT")
        x["market_vol120"] = (x.vol120 + y.vol120) / 2
    return features


def feature_at(features, asset, issue):
    """issue is next target bar open, prior hour is last available close."""
    t = issue - pd.Timedelta(hours=1)
    row = features[asset].loc[t].copy()
    keys = list(dict.fromkeys(sum((v for v in P_GROUPS.values()), [])))
    assert row[keys].notna().all() and np.isfinite(row[keys].to_numpy(float)).all()
    return row


def check_feature_timing(data, features):
    """Changing candles from issue time onward must leave every input unchanged."""
    dates = [pd.Timestamp("2026-05-06T12:00:00Z"), DATES["old"][0], DATES["later"][0]]
    checks = 0
    for issue in dates:
        future_changed = {}
        for asset in ASSETS:
            frame = data[asset].copy()
            future = frame.index >= issue
            for field in ("open", "high", "low", "close", "volume", "amount"):
                frame.loc[future, field] = frame.loc[future, field] * 1.01
            future_changed[asset] = frame
        altered = basis(future_changed)
        for asset in ASSETS:
            before = feature_at(features, asset, issue)
            after = feature_at(altered, asset, issue)
            pd.testing.assert_series_equal(before, after)
            checks += 1
    return checks


def historical(data, features, horizon):
    """Daily anchors, pooled assets. Every target label is fully matured by cutoff."""
    times = pd.date_range(START, CUTOFF - pd.Timedelta(hours=horizon),
                          freq="24h", tz="UTC")
    assert len(times) > 400
    rows = []
    for t in times:
        for asset in ASSETS:
            d = data[asset]
            previous = t - pd.Timedelta(hours=1)
            anchor = float(d.loc[previous, "close"])
            y = float(d.loc[t + pd.Timedelta(hours=horizon-1), "close"])
            last_close = pd.Timestamp(d.loc[t + pd.Timedelta(hours=horizon-1), "close_time_ms"], unit="ms", tz="UTC")
            assert last_close < CUTOFF
            x = feature_at(features, asset, t)
            rows.append(dict(asset=asset, issued_at=t, h=horizon, due=t+pd.Timedelta(hours=horizon),
                             anchor=anchor, actual=y, target=y/anchor-1,
                             **{k:float(x[k]) for k in features[asset].columns}))
    train = pd.DataFrame(rows)
    assert train.due.max() <= CUTOFF and train.issued_at.max() < CUTOFF
    assert train.groupby("issued_at").asset.nunique().eq(2).all()
    return train


def ridge_fit(table, variant):
    group_names = VARIANTS[variant]
    names = [name for group in group_names for name in P_GROUPS[group]]
    assert len(names) == len(set(names))
    x = table[names].to_numpy(float)
    y = table.target.to_numpy(float)
    centre = x.mean(axis=0)
    scale = x.std(axis=0)
    assert np.all(scale > 1e-12)
    z = np.clip((x-centre)/scale, -5, 5)
    z = np.column_stack([np.ones(len(z)), z])
    penalty = np.diag([0.] + [len(z)*.1]*(len(names)))
    coef = np.linalg.solve(z.T@z + penalty, z.T@y)
    assert np.isfinite(coef).all()
    return dict(variant=variant,names=names,centre=centre,scale=scale,coef=coef,n=len(z),
                min_due=str(table.due.min()),max_due=str(table.due.max()))


def ridge_predict(model, features):
    z = np.clip((features[model["names"]].to_numpy(float)-model["centre"])/model["scale"],-5,5)
    z = np.column_stack([np.ones(len(z)),z])
    return np.clip(z@model["coef"], -.3, .3)


def observations(data, features):
    records = pd.read_csv(PREVIOUS/"inputs.csv",parse_dates=["issued_at","due"])
    assert len(records) == 220
    records["actual"] = records.y
    records["target"] = records.y/records.anchor - 1
    for name in list(dict.fromkeys(sum((v for v in P_GROUPS.values()), []))) + ["market_vol120"]:
        records[name] = np.nan
    for i, item in records.iterrows():
        x = feature_at(features,item.asset,item.issued_at)
        for name in list(dict.fromkeys(sum((v for v in P_GROUPS.values()), []))) + ["market_vol120"]:
            records.at[i,name] = float(x[name])
        d = data[item.asset]
        idx = d.index.get_loc(item.issued_at)
        assert idx >= 400 and d.index[idx-1]+pd.Timedelta(hours=1)==item.issued_at
        assert float(d.close.iloc[idx-1]) == item.anchor
        assert float(d.close.iloc[idx+item.h-1]) == item.actual
        if item.h==120:
            np.testing.assert_allclose(item.momentum,
                                       item.anchor/d.close.iloc[idx-121]-1,rtol=0,atol=1e-12)
    assert records.notna().all().all()
    return records


def evaluate(observed, models, high_vol):
    predictions = pd.read_csv(OUT/"predictions.csv").set_index(["split","asset","issued_at","model"])
    assert predictions.index.is_unique
    result = []
    for item in observed.itertuples():
        if item.split=="calibration":
            continue
        x = observed.loc[[item.Index]]
        r = item.raw
        a = item.anchor
        p = {"flat":a, "kronos_raw":r, "kronos_calibrated":a+.5*(r-a)}
        for variant in ("price","price_volume","price_cross","all"):
            ret = ridge_predict(models[item.h][variant],x)[0]
            p[variant]=a*(1+ret)
        p["fusion"] = .5*p["kronos_calibrated"]+.5*p["all"]
        if item.split in DATES:
            z=predictions.loc[(item.split,item.asset,str(item.issued_at),"lightgbm")]
            p["lightgbm"] = float(z[f"p{item.h}"])
            for method in ("flat","kronos_raw","kronos_calibrated"):
                orig = predictions.loc[(item.split,item.asset,str(item.issued_at),method)]
                np.testing.assert_allclose(p[method],orig[f"p{item.h}"],rtol=0,atol=2e-6)
        market = "up" if item.market_ret120 >=0 else "down"
        volatility = "high" if item.market_vol120 >= high_vol else "low"
        for name,price in p.items():
            assert np.isfinite(price) and price>0
            predicted=price/a-1
            hit = np.nan if abs(predicted)<1e-14 else int(np.sign(predicted)==np.sign(item.target))
            result.append(dict(split=item.split,asset=item.asset,issued_at=item.issued_at,h=item.h,model=name,
                anchor=a,predicted=price,actual=item.actual,forecast_return=predicted,actual_return=item.target,
                ape=100*abs(price-item.actual)/item.actual,hit=hit,trend=market,vol_state=volatility))
    df=pd.DataFrame(result)
    assert len(df[(df.split=="validation")])==12*2*8
    assert len(df[(df.split=="old")])==36*2*9
    assert len(df[(df.split=="later")])==14*2*9
    return df


def metrics(predicted):
    rows=[]
    for split in ("validation","old","later"):
        for h in HORIZONS:
            test=predicted[(predicted.split==split)&(predicted.h==h)]
            for asset in ["ALL",*ASSETS]:
                sub=test if asset=="ALL" else test[test.asset==asset]
                daily=sub.pivot_table(index="issued_at",columns="model",values="ape")
                assert daily.index.is_unique and "flat" in daily.columns
                assert len(daily)==({"validation":6,"old":18,"later":7}[split])
                rng=np.random.default_rng(20261227+h+len(daily))
                indices=rng.integers(len(daily),size=(10000,len(daily)))
                for model in sorted(daily.columns):
                    delta=(daily[model]-daily.flat).to_numpy()
                    res=np.percentile(delta[indices].mean(axis=1),[2.5,97.5])
                    z=sub[sub.model==model]
                    rows.append(dict(split=split,h=h,asset=asset,model=model,n=len(z),dates=len(daily),
                        mape=float(z.ape.mean()),delta_vs_flat_pp=delta.mean(),ci_low=res[0],ci_high=res[1],
                        date_wins=int((delta<0).sum()),direction_hits=int(z.hit.fillna(0).sum()),
                        directional_n=int(z.hit.count())))
    return pd.DataFrame(rows)


def regime_stats(predicted):
    rows=[]
    for split in ("validation","old","later"):
        part=predicted[(predicted.split==split)&(predicted.h==120)]
        for name,field in [("trend","trend"),("vol_state","vol_state")]:
            for value in sorted(part[field].unique()):
                sub=part[part[field]==value]
                for model in sorted(sub.model.unique()):
                    z=sub[sub.model==model]
                    rows.append(dict(split=split,group=name,value=value,model=model,n=len(z),dates=z.issued_at.nunique(),
                         mape=z.ape.mean(),mean_realized_return=z.actual_return.mean(),hit=int(z.hit.fillna(0).sum())))
    return pd.DataFrame(rows)


def paper(data,predicted):
    methods=["price","price_volume","price_cross","all","fusion"]
    allresults,errors=[],[]
    for split,dates in DATES.items():
        for delay in (0,1):
            for method in methods:
                curves,counts,exposures=[],[],[]
                for asset in ASSETS:
                    d=data[asset]
                    test=predicted[(predicted.split==split)&(predicted.asset==asset)&
                                   (predicted.h==120)&(predicted.model==method)].sort_values("issued_at")
                    assert pd.DatetimeIndex(test.issued_at).equals(dates)
                    flags=list(test.forecast_return > .005)
                    block=d.loc[dates[0]:dates[-1]+pd.Timedelta(hours=119),
                                ["open","high","low","close","volume"]].copy()
                    assert len(block)==120*len(dates)
                    changes={i*120+delay:bool(flag) for i,flag in enumerate(flags)}
                    changes[len(block)]=False
                    manual,expected=accounting(block,changes)
                    curve,trades=run_bt(block,changes)
                    assert len(expected)==len(trades)
                    np.testing.assert_allclose(manual,curve,rtol=0,atol=1e-9)
                    for got,(index,side,price,qty,fee) in zip(trades,expected):
                        assert (got["i"],got["side"])==(index,side)
                        np.testing.assert_allclose([got["fill"],got["quantity"],got["fee"]],
                                                     [price,qty,fee],rtol=1e-10,atol=1e-11)
                    errors.append(float(np.max(abs(manual-curve))))
                    curves.append(curve)
                    counts.append(len(expected))
                    exposures.append(100*(sum(flags)*120-int(flags[-1])*delay)/len(block))
                for asset,curve,count,exposure in zip([*ASSETS,"ALL"],curves+[np.mean(curves,axis=0)],
                                                counts+[sum(counts)],exposures+[np.mean(exposures)]):
                    allresults.append(dict(split=split,delay_h=delay,asset=asset,model=method,
                                           orders=count,exposure_pct=exposure,
                                           **stats(curve)))
    assert len(errors)==40 and max(errors)<1e-9
    return pd.DataFrame(allresults),max(errors)


def main():
    preflight()
    data=frames()
    features=basis(data)
    timing_checks=check_feature_timing(data,features)
    models,training={},{}
    for h in HORIZONS:
        t=historical(data,features,h)
        training[h]=t
        models[h]={key:ridge_fit(t,key) for key in ("price","price_volume","price_cross","all")}
    vol_cut=training[120].market_vol120.median()
    observed=observations(data,features)
    preds=evaluate(observed,models,vol_cut)
    reported=metrics(preds)
    regimes=regime_stats(preds)
    replay,error=paper(data,preds)
    files={}
    for name,df in [("training_sample",pd.concat(training.values())),("observations",observed),
                    ("forecasts",preds),("metrics",reported),("regimes",regimes),("paper",replay)]:
        path=DEST/(name+".csv")
        df.to_csv(path,index=False)
        files[path.name]=sha(path)
    desc={h:{k:dict(names=m["names"],mean=m["centre"].tolist(),std=m["scale"].tolist(),
                    coef=m["coef"].tolist(),n=m["n"],min_due=m["min_due"],max_due=m["max_due"])
              for k,m in models[h].items()} for h in HORIZONS}
    write(DEST/"coefficients.json",desc)
    files["coefficients.json"]=sha(DEST/"coefficients.json")
    write(DEST/"verification.json",dict(passed=True,training_cutoff=str(CUTOFF),last_training_due={
        h:str(t.due.max()) for h,t in training.items()},model_count=8,vol_threshold=vol_cut,
        reference_cache_rows=len(observed),paper_backtrader_runs=40,max_paper_equity_difference=error,
        future_candle_perturbations=timing_checks,
        source_sha256=sha(Path(__file__)),plan_sha256=sha(DEST/"plan.json"),files=files))
    print(reported[(reported.asset=="ALL")].round(4).to_string(index=False),flush=True)
    print(replay[(replay.asset=="ALL")&(replay.delay_h==0)].round(4).to_string(index=False),flush=True)
    print("Verification passed",files,flush=True)


if __name__=="__main__":
    main()
