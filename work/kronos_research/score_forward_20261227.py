"""Score the frozen 2026-12-27 BTC/ETH forecast after both 120h targets close."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from github_study_data import PROJECT, load, sha, write

ROOT=PROJECT/"outputs/kronos-forward-20261227"
HOST="https://data-api.binance.vision"
HOUR=3_600_000


def current():
    protocol=load(ROOT/"plan.json")
    checks=load(ROOT/"verification.json")
    forecast=load(ROOT/"forecast_manifest.json")
    assert checks["passed"] and checks["paper_only"] and checks["real_orders"]==0
    assert checks["plan_sha256"]==sha(ROOT/"plan.json")
    assert forecast["plan_sha256"]==sha(ROOT/"plan.json")
    assert all(sha(ROOT/name)==digest for name,digest in checks["files"].items())
    assert protocol["assets"]==["BTCUSDT","ETHUSDT"]
    issue=pd.Timestamp(forecast["forecast_issued_utc"])
    due=pd.Timestamp(forecast["forecast_due_utc"])
    assert due==issue+pd.Timedelta(hours=120)
    return forecast,issue,due


def get_actual(session,asset,issue,due,server_ms):
    first=int(issue.timestamp()*1000)
    end=int(due.timestamp()*1000)-1
    response=session.get(HOST+"/api/v3/klines",params=dict(symbol=asset,interval="1h",
                        startTime=first,endTime=end,limit=120),timeout=(7,35))
    response.raise_for_status()
    payload=response.content
    raw=json.loads(payload)
    assert isinstance(raw,list) and len(raw)==120
    stamps=pd.DatetimeIndex(pd.to_datetime([int(row[0]) for row in raw],unit="ms",utc=True))
    assert stamps.equals(pd.date_range(issue,periods=120,freq="h"))
    assert all(len(row)>=8 and int(row[6])==int(row[0])+HOUR-1 and
               int(row[6])<server_ms and float(row[4])>0 for row in raw)
    return payload,pd.DataFrame(dict(target_open_utc=stamps,open=[float(x[1]) for x in raw],
             high=[float(x[2]) for x in raw],low=[float(x[3]) for x in raw],
             close=[float(x[4]) for x in raw],volume=[float(x[5]) for x in raw],
             amount=[float(x[7]) for x in raw]))


def main(status):
    forecast,issue,due=current()
    if status:
        print(json.dumps(dict(issued=str(issue),due=str(due),local_now_utc=str(pd.Timestamp.now(tz="UTC")),
                              scoring_allowed=pd.Timestamp.now(tz="UTC")>=due),indent=2))
        return
    if pd.Timestamp.now(tz="UTC")<due:
        raise RuntimeError("Forecast has not matured; wait until "+str(due))
    if (ROOT/"score.json").exists():
        raise FileExistsError("Forecast has already been scored; saved result is immutable")
    session=requests.Session()
    session.trust_env=False
    response=session.get(HOST+"/api/v3/time",timeout=(7,25))
    response.raise_for_status()
    server_ms=int(response.json()["serverTime"])
    assert server_ms>=int(due.timestamp()*1000)
    assert abs(server_ms-int(time.time()*1000))<120000
    actual={}
    raw_files={}
    for info in forecast["estimated"]:
        asset=info["asset"]
        payload,table=get_actual(session,asset,issue,due,server_ms)
        actual[asset]=table
        raw_files[asset]=payload
    predicted=pd.read_csv(ROOT/"forecast_paths.csv",parse_dates=["target_open_utc"])
    answers=[]
    for info in forecast["estimated"]:
        asset=info["asset"]
        table=actual[asset]
        part=predicted[predicted.asset==asset].reset_index(drop=True)
        assert len(part)==120 and pd.DatetimeIndex(part.target_open_utc).equals(pd.DatetimeIndex(table.target_open_utc))
        for h in (24,120):
            truth=float(table.close.iloc[h-1])
            proposals=dict(flat=info["anchor"],kronos_raw=info[f"raw{h}"],
                           kronos_calibrated=info[f"calibrated{h}"])
            if h==120:
                proposals.update(all_factor=info["all_factor120"],fusion=info["fusion120"])
            for method,price in proposals.items():
                answers.append(dict(asset=asset,h=h,method=method,anchor=info["anchor"],
                    prediction=price,actual=truth,ape_pct=100*abs(price-truth)/truth,
                    direction_hit=int(np.sign(price-info["anchor"])==np.sign(truth-info["anchor"])) if
                          price!=info["anchor"] else None))
        for model in ("flat","kronos_raw","kronos_calibrated"):
            score=100*np.mean(abs(part[model].to_numpy(float)-table.close.to_numpy(float))/
                              table.close.to_numpy(float))
            answers.append(dict(asset=asset,h="120_path",method=model,anchor=info["anchor"],
                prediction=None,actual=None,ape_pct=float(score),direction_hit=None))
    evidence={}
    for asset,table in actual.items():
        path=ROOT/(asset+"_actual_raw.json")
        path.write_bytes(raw_files[asset])
        evidence[path.name]=sha(path)
        path=ROOT/(asset+"_actual_h1.csv")
        table.to_csv(path,index=False)
        evidence[path.name]=sha(path)
    result=pd.DataFrame(answers)
    path=ROOT/"scores.csv"
    result.to_csv(path,index=False)
    evidence[path.name]=sha(path)
    write(ROOT/"score.json",dict(issued_utc=str(issue),due_utc=str(due),server_time_ms=server_ms,
        forecast_sha256=sha(ROOT/"forecast_manifest.json"),results=evidence,
        interpretation="Prospective score of frozen paper-only forecasts; report each asset and baseline"))
    print(result.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--status",action="store_true")
    args=parser.parse_args()
    main(args.status)
