"""Non-overlapping BTC/ETH paper forecasts. No retrospective issuance or orders."""
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from series_common import ASSETS,DIR,PROJECT,OLD,PLAN,HORIZONS,seed_for,load,sha,write
from score_forward_20261227 import current, get_actual, HOST, ROOT, HOUR
from fetch_data import validate

STORE=PROJECT/"outputs/forward"
LENGTH=pd.Timedelta(hours=120)
ONE=pd.Timedelta(hours=1)


def now():
    return pd.Timestamp.now(tz="UTC")


def clock(s):
    r=s.get(HOST+"/api/v3/time",timeout=(7,25))
    r.raise_for_status()
    t=pd.Timestamp(int(r.json()["serverTime"]),unit="ms",tz="UTC")
    if abs(t-now())>pd.Timedelta(minutes=2): raise ValueError("Server and local clocks disagree")
    return t


def stamp(t):return t.strftime("%Y%m%dT%H00Z")


def immutable(folder,name,payload):
    dest=folder/name
    with dest.open("x",encoding="utf-8") as f:
        json.dump(payload,f,ensure_ascii=False,indent=2,allow_nan=False)


def records():
    legacy,t,due=current()
    assert sha(ROOT/"forecast_manifest.json")==PLAN["inputs"]["forward_manifest"]
    items=[dict(path=ROOT,issue=t,due=due,manifest=legacy,digest=sha(ROOT/"forecast_manifest.json"))]
    for p in sorted(STORE.glob("*/forecast_manifest.json")):
        meta=load(p)
        t=pd.Timestamp(meta["forecast_issued_utc"])
        made=pd.Timestamp(meta["created_utc"])
        due=pd.Timestamp(meta["forecast_due_utc"])
        assert p.parent.name==stamp(t) and items[-1]["due"]<=t<=made<t+ONE
        assert meta["paper_only"] and due==t+LENGTH and meta["previous_sha256"]==items[-1]["digest"]
        assert [r["asset"] for r in meta["estimated"]]==ASSETS
        assert all(sha(p.parent/name)==digest for name,digest in meta["files"].items())
        items.append(dict(path=p.parent,issue=t,due=due,manifest=meta,digest=sha(p)))
    return items


def evaluate(item,tables):
    paths=pd.read_csv(item["path"]/"forecast_paths.csv",parse_dates=["target_open_utc"])
    result=[]
    for x in item["manifest"]["estimated"]:
        a=x["asset"]
        fc=paths[paths.asset==a].reset_index(drop=True)
        actual=tables[a]
        assert len(actual)==len(fc)==120
        assert pd.DatetimeIndex(actual.target_open_utc).equals(pd.date_range(item["issue"],periods=120,freq="h"))
        assert pd.DatetimeIndex(fc.target_open_utc).equals(pd.DatetimeIndex(actual.target_open_utc))
        assert np.isfinite(actual.close).all() and (actual.close>0).all()
        anchor=x["anchor"]
        for h in HORIZONS:
            methods={k:float(fc[k].iloc[h-1]) for k in ["flat","kronos_raw","kronos_calibrated"]}
            assert methods["flat"]==anchor
            if h in [24,120]:
                np.testing.assert_allclose([methods["kronos_raw"],methods["kronos_calibrated"]],
                    [x[f"raw{h}"],x[f"calibrated{h}"]],rtol=0,atol=1e-7)
            if h==120 and "all_factor120" in x:
                methods.update(all_factor=x["all_factor120"],fusion=x["fusion120"])
            truth=float(actual.close.iloc[h-1])
            for method,yhat in methods.items():
                assert np.isfinite(yhat) and yhat>0
                result.append(dict(asset=a,issue_utc=str(item["issue"]),h=h,method=method,anchor=anchor,
                    actual=truth,prediction=yhat,ape_pct=100*abs(yhat-truth)/truth,
                    hit=None if yhat==anchor or truth==anchor else int((yhat-anchor)*(truth-anchor)>0)))
    return pd.DataFrame(result)


def score_path(item):
    return STORE/"scores"/stamp(item["issue"])


def scored(item):
    folder=score_path(item)
    if not folder.exists(): return False
    check=load(folder/"verified.json")
    assert check["forecast_sha256"]==item["digest"] and pd.Timestamp(check["server_time"])>=item["due"]
    assert all(sha(folder/name)==digest for name,digest in check["files"].items())
    return True


def settle(s,item,server):
    assert server>=item["due"] and not scored(item)
    folder=score_path(item)
    folder.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        dest=Path(tmp)/"verified"
        dest.mkdir()
        actual={}
        for a in ASSETS:
            payload,table=get_actual(s,a,item["issue"],item["due"],int(server.timestamp()*1000))
            (dest/(a+".json")).write_bytes(payload)
            actual[a]=table
        result=evaluate(item,actual)
        result.to_csv(dest/"scores.csv",index=False)
        immutable(dest,"verified.json",dict(forecast_sha256=item["digest"],server_time=str(server),
            due=str(item["due"]),files={p.name:sha(p) for p in sorted(dest.iterdir())}))
        dest.rename(folder)
    assert scored(item)
    print("Verified",folder.name,flush=True)


def issue(s,previous,srv,cache="cached"):
    from series_03_history import table
    t=srv.floor("h")
    assert scored(previous) and t>=previous["due"]
    dest=STORE/stamp(t)
    assert not dest.exists()
    plan=load(ROOT/"plan.json")
    assert sha(OLD/"selection.json")==plan["pinned"]["selection"]
    scale=np.asarray(load(OLD/"selection.json")["spec"]["scale"])
    assert np.allclose(scale,np.repeat([.5,.85,.75,.8,.5],24))
    if cache=="static":
        from engine_static import StaticEngine as Engine
    elif cache=="cached":
        from engine_cached import CachedEngine as Engine
    else:
        raise ValueError("Unknown cache implementation")
    engine=Engine("mini","cuda",threads=2)
    assert engine.parity()["passed"]
    assert engine.metadata["Kronos-mini_sha256"]==plan["model_sha256"]
    assert engine.metadata["Kronos-Tokenizer-2k_sha256"]==plan["tokenizer_sha256"]
    forecast=[]
    estimates=[]
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        folder=Path(tmp)/"forecast"
        folder.mkdir()
        for a in ASSETS:
            r=s.get(HOST+"/api/v3/klines",params=dict(symbol=a,interval="1h",limit=400,
              startTime=int((t-400*ONE).timestamp()*1000),endTime=int(t.timestamp()*1000)-1),timeout=(7,30))
            r.raise_for_status()
            z=table(r.json())
            validate(z,t-400*ONE,t)
            (folder/(a+"_input.json")).write_bytes(r.content)
            times=pd.date_range(t,periods=120,freq="h")
            anchor=float(z.close.iloc[-1])
            seed=seed_for(a,t)
            samples=engine.samples(z,times,count=64,seed=seed,temperature=.7,top_p=.9,decode_batch=8)
            assert samples.shape==(64,120,6) and (samples[:,:,3]>0).all()
            np.savez_compressed(folder/(a+"_samples.npz"),closes=samples[:,:,3])
            raw=samples[:,:,3].astype(float).mean(0)
            fixed=anchor+(raw-anchor)*scale
            estimates.append(dict(asset=a,anchor=anchor,seed=seed,raw24=raw[23],raw120=raw[-1],
                                  calibrated24=fixed[23],calibrated120=fixed[-1]))
            forecast.append(pd.DataFrame(dict(asset=a,target_open_utc=times,flat=anchor,
                     kronos_raw=raw,kronos_calibrated=fixed)))
        pd.concat(forecast).to_csv(folder/"forecast_paths.csv",index=False)
        made=clock(s)
        assert t<=made<t+ONE,"Crossed hour during generation. Retry on a newer closed bar."
        immutable(folder,"forecast_manifest.json",dict(forecast_issued_utc=str(t),forecast_due_utc=str(t+LENGTH),
            previous_sha256=previous["digest"],gap_hours=int((t-previous["due"])/ONE),created_utc=str(made),
            estimated=estimates,model=engine.metadata,cache=cache,source=HOST,lookback=400,sc=64,temperature=.7,
            top_p=.9,paper_only=True,calibration=scale[::24].tolist(),
            files={p.name:sha(p) for p in sorted(folder.iterdir())}))
        folder.rename(dest)
    print("Frozen",stamp(t),"due",str(t+LENGTH),flush=True)


def main(mode,cache="cached"):
    items=records()
    waiting=[x for x in items if not scored(x)]
    last=items[-1]
    ts=now()
    print(json.dumps(dict(records=len(items),pending=len(waiting),as_of=str(ts),
          last_issue=str(last["issue"]),next_due=str(last["due"]),ready=ts>=last["due"]),indent=2))
    if mode=="status" or ts<last["due"]: return
    s=requests.Session()
    s.trust_env=False
    server=clock(s)
    for item in waiting:
        if server>=item["due"]: settle(s,item,server)
    if mode=="cycle" and server>=last["due"] and scored(last):
        issue(s,last,clock(s),cache=cache)
        assert len(records())==len(items)+1


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["status","score","cycle"])
    parser.add_argument("--cache",choices=["cached","static"],default="cached",
                        help="Optional GPU inference cache for a new paper forecast during cycle")
    args=parser.parse_args()
    main(args.mode,cache=args.cache)
