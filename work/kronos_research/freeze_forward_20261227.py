"""Freeze public-data BTC and ETH 120h forecasts, with no account access."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

from engine_cached import CachedEngine
from fetch_data import validate
from github_study_data import OLD, OUT, PROJECT, PROTOCOL, frames, load, sha, write
from verify_multifactor import basis, feature_at, ridge_predict

DEST=PROJECT/"outputs/kronos-forward-20261227"
FACTOR=PROJECT/"outputs/kronos-factors-20261227"
SPEC=load(DEST/"plan.json")
ASSETS=SPEC["assets"]
HOST="https://data-api.binance.vision"
HOUR=3_600_000
BEGIN=pd.Timestamp("2026-12-22T02:00:00Z")
TAIL_START=pd.Timestamp("2026-12-22T12:00:00Z")
COLUMNS=["timestamp","open","high","low","close","volume","amount","close_time_ms"]


def pins():
    p=SPEC["pinned"]
    assert sha(OLD/"protocol.json")==p["protocol"]
    assert sha(OLD/"selection.json")==p["selection"]
    for a,short in (("BTCUSDT","btc"),("ETHUSDT","eth")):
        assert sha(OLD/"data"/(a+".csv"))==p["old_"+short]
        assert sha(OUT/"extension"/(a+".csv"))==p["extension_"+short]
    assert sha(FACTOR/"coefficients.json")==p["factor_coefficients"]
    assert sha(FACTOR/"verification.json")==p["factor_report"]
    assert sha(FACTOR/"interval_verification.json")==p["interval_calibration"]
    assert SPEC["lookback"]==400 and SPEC["horizon"]==120 and SPEC["sample_count"]==64
    assert SPEC["temperature"]==.7 and SPEC["top_p"]==.9
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0).startswith("NVIDIA GeForce MX250")


def acquire():
    """Persist the complete HTTP response before running the model."""
    saved=DEST/"snapshot.json"
    if saved.exists():
        manifest=load(saved)
        for asset,digest in manifest["raw_sha256"].items():
            assert sha(DEST/(asset+"_raw.json"))==digest
        return manifest
    session=requests.Session()
    session.trust_env=False
    clock=session.get(HOST+"/api/v3/time",timeout=(7,25))
    clock.raise_for_status()
    server_ms=int(clock.json()["serverTime"])
    assert abs(server_ms-int(time.time()*1000))<120000
    cutoff_ms=(server_ms//HOUR)*HOUR
    cutoff=pd.Timestamp(cutoff_ms,unit="ms",tz="UTC")
    assert cutoff>TAIL_START
    manifest=dict(source=HOST,server_time_ms=server_ms,cutoff_utc=str(cutoff),
                  raw_sha256={},overlap_start_utc=str(BEGIN),closed_bars_only=True)
    start_ms=int(BEGIN.timestamp()*1000)
    for asset in ASSETS:
        response=session.get(HOST+"/api/v3/klines",params=dict(symbol=asset,interval="1h",
            startTime=start_ms,endTime=cutoff_ms-1,limit=1000),timeout=(7,35))
        response.raise_for_status()
        payload=response.content
        series=json.loads(payload)
        assert isinstance(series,list) and 10<len(series)<1000
        assert len({int(row[0]) for row in series})==len(series)
        assert all(len(row)>=8 and int(row[6])<cutoff_ms for row in series)
        path=DEST/(asset+"_raw.json")
        path.write_bytes(payload)
        manifest["raw_sha256"][asset]=sha(path)
    write(saved,manifest)
    return manifest


def recent_frame(asset,manifest):
    path=DEST/(asset+"_raw.json")
    assert sha(path)==manifest["raw_sha256"][asset]
    raw=json.loads(path.read_text(encoding="utf-8"))
    records=[]
    for row in raw:
        records.append(dict(timestamp=pd.Timestamp(int(row[0]),unit="ms",tz="UTC"),
            open=float(row[1]),high=float(row[2]),low=float(row[3]),close=float(row[4]),
            volume=float(row[5]),amount=float(row[7]),close_time_ms=int(row[6])))
    out=pd.DataFrame(records)
    cutoff=pd.Timestamp(manifest["cutoff_utc"])
    expected=pd.date_range(BEGIN,cutoff,freq="h",inclusive="left")
    assert pd.DatetimeIndex(out.timestamp).equals(expected)
    assert (out.close_time_ms == out.timestamp.astype("int64")//1_000_000+HOUR-1).all()
    assert (out.close_time_ms < manifest["server_time_ms"]).all()
    return out


def assembled(manifest):
    previous=frames()
    result={}
    cutoff=pd.Timestamp(manifest["cutoff_utc"])
    assert cutoff == pd.Timestamp(manifest["server_time_ms"],unit="ms",tz="UTC").floor("h")
    checks={}
    for asset in ASSETS:
        old=previous[asset].reset_index(drop=True)
        incoming=recent_frame(asset,manifest)
        overlap=incoming[incoming.timestamp<TAIL_START]
        earlier=old[old.timestamp>=BEGIN]
        assert len(overlap)==len(earlier)==10
        assert pd.DatetimeIndex(overlap.timestamp).equals(pd.DatetimeIndex(earlier.timestamp))
        for col in COLUMNS[1:]:
            np.testing.assert_allclose(overlap[col].to_numpy(),earlier[col].to_numpy(),
                                       rtol=1e-12,atol=1e-8)
        new=incoming[incoming.timestamp>=TAIL_START]
        assert len(new)>0
        together=pd.concat([old,new],ignore_index=True)
        validate(together,pd.Timestamp(PROTOCOL["data_start"]),cutoff)
        assert together.close_time_ms.iloc[-1]<manifest["server_time_ms"]
        together.to_csv(DEST/(asset+"_context_data.csv"),index=False)
        result[asset]=together.set_index("timestamp",drop=False)
        checks[asset]=dict(overlap_rows=len(overlap),new_closed_bars=len(new),
                           first_new_utc=str(new.timestamp.iloc[0]),
                           last_closed_open_utc=str(new.timestamp.iloc[-1]),
                           full_rows=len(together),
                           file_sha256=sha(DEST/(asset+"_context_data.csv")))
    return result,checks


def engine_forecast(data,manifest):
    cutoff=pd.Timestamp(manifest["cutoff_utc"])
    engine=CachedEngine("mini","cuda",threads=2)
    parity=engine.parity()
    assert parity["passed"]
    assert engine.metadata["Kronos-mini_sha256"]==SPEC["model_sha256"]
    assert engine.metadata["Kronos-Tokenizer-2k_sha256"]==SPEC["tokenizer_sha256"]
    selection=load(OLD/"selection.json")["spec"]
    assert selection["aggregate"]=="mean64" and len(selection["scale"])==120
    assert all(selection["scale"][h-1]==.5 for h in (24,120))
    reference=load(FACTOR/"coefficients.json")
    interval=load(FACTOR/"interval_verification.json")["fit"]["120"]
    features=basis(data)
    estimates=[]
    rows=[]
    files={}
    for asset in ASSETS:
        d=data[asset]
        x=d.iloc[-400:].reset_index(drop=True)
        issue=x.timestamp.iloc[-1]+pd.Timedelta(hours=1)
        assert issue==cutoff
        future=pd.date_range(issue,periods=120,freq="h")
        seed=int(hashlib.sha256((asset+str(x.timestamp.iloc[-1])+str(PROTOCOL["seed"])).encode()).hexdigest()[:8],16)
        signature=dict(asset=asset,issued_at_utc=str(issue),context_start_utc=str(x.timestamp.iloc[0]),
                       context_end_utc=str(x.timestamp.iloc[-1]),context_sha256=hashlib.sha256(
                           x.to_csv(index=False).encode()).hexdigest(),model_metadata=engine.metadata,
                       plan_sha256=sha(DEST/"plan.json"),seed=seed,samples=64,horizon=120,
                       temperature=.7,top_p=.9)
        cache=DEST/(asset+"_samples.npz")
        if cache.exists():
            with np.load(cache,allow_pickle=False) as z:
                assert json.loads(str(z["metadata"]))==signature
                paths=z["paths"]
        else:
            paths=engine.samples(x,future,count=64,seed=seed,temperature=.7,top_p=.9,decode_batch=8)
            np.savez_compressed(cache,paths=paths,metadata=json.dumps(signature,sort_keys=True))
        assert paths.shape==(64,120,6) and np.isfinite(paths).all() and (paths[:,:,3]>0).all()
        invalid=(paths[:,:,1]<paths[:,:,[0,2,3]].max(axis=2))|(
                 paths[:,:,2]>paths[:,:,[0,1,3]].min(axis=2))
        anchor=float(x.close.iloc[-1])
        raw=paths[:,:,3].astype(float).mean(axis=0)
        calibrated=anchor+(raw-anchor)*np.asarray(selection["scale"])
        feature_vector=feature_at(features,asset,issue)
        spec=reference["120"]["all"]
        model=dict(names=spec["names"],centre=np.array(spec["mean"]),
                   scale=np.array(spec["std"]),coef=np.array(spec["coef"]))
        feature_return=float(ridge_predict(model,feature_vector.to_frame().T)[0])
        feature_price=anchor*(1+feature_return)
        fusion=.5*(float(calibrated[-1])+feature_price)
        p_up=float(np.mean(paths[:,-1,3]>anchor))
        spread=float(np.std(paths[:,-1,3]/anchor-1,ddof=1))
        half=float(interval["multiplier"])*anchor*spread
        flat_half=float(interval["flat_half_width"])*anchor
        for i,t in enumerate(future):
            rows.append(dict(asset=asset,target_open_utc=t,flat=anchor,
                 kronos_raw=float(raw[i]),kronos_calibrated=float(calibrated[i]),
                 path_up_fraction=float(np.mean(paths[:,i,3]>anchor))))
        estimates.append(dict(asset=asset,issue_utc=str(issue),due_utc=str(issue+pd.Timedelta(hours=120)),
            anchor=anchor,raw24=float(raw[23]),raw120=float(raw[-1]),
            calibrated24=float(calibrated[23]),calibrated120=float(calibrated[-1]),
            all_factor120=feature_price,fusion120=fusion,raw_return120_pct=100*(raw[-1]/anchor-1),
            calibrated_return120_pct=100*(calibrated[-1]/anchor-1),
            all_factor_return120_pct=100*feature_return,
            fusion_return120_pct=100*(fusion/anchor-1),path_up_fraction120=p_up,
            diagnostic_filter_long=bool(calibrated[-1]/anchor-1>.005 and p_up>=.75),
            raw_sample_q10=float(np.quantile(paths[:,-1,3],.1)),
            raw_sample_q90=float(np.quantile(paths[:,-1,3],.9)),
            calibrated_early_interval_low=float(calibrated[-1]-half),
            calibrated_early_interval_high=float(calibrated[-1]+half),
            flat_early_interval_low=anchor-flat_half,flat_early_interval_high=anchor+flat_half,
            generated_bars=invalid.size,invalid_generated_ohlc=int(invalid.sum()),
            sample_sha256=sha(cache),context_sha256=signature["context_sha256"],
            sample_seed=seed))
        files[cache.name]=sha(cache)
        print(asset,"anchor",anchor,"calibrated120",calibrated[-1],"samples",files[cache.name],flush=True)
        torch.cuda.empty_cache()
    path=DEST/"forecast_paths.csv"
    pd.DataFrame(rows).to_csv(path,index=False)
    files[path.name]=sha(path)
    result=dict(plan_sha256=sha(DEST/"plan.json"),snapshot_sha256=sha(DEST/"snapshot.json"),
                forecast_issued_utc=str(cutoff),forecast_due_utc=str(cutoff+pd.Timedelta(hours=120)),
                model_metadata=engine.metadata,parity=parity,estimated=estimates,files=files,
                caveat="Prospective paper-only forecasts. Targets are not yet observed. Do not score until maturity.")
    write(DEST/"forecast_manifest.json",result)
    return result


def main():
    pins()
    manifest=acquire()
    data,checks=assembled(manifest)
    forecasts=engine_forecast(data,manifest)
    files={p.name:sha(p) for p in DEST.iterdir() if p.is_file() and p.name!="verification.json"}
    write(DEST/"verification.json",dict(passed=True,plan_sha256=sha(DEST/"plan.json"),
        snapshot_sha256=sha(DEST/"snapshot.json"),context_checks=checks,
        forecast_issued_utc=forecasts["forecast_issued_utc"],
        forecast_due_utc=forecasts["forecast_due_utc"],
        model_parity=forecasts["parity"],source_sha256=sha(Path(__file__)),files=files,
        paper_only=True,real_orders=0))
    print(json.dumps(forecasts["estimated"],ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
