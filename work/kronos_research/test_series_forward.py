"""Offline audit of real closed old candles and the new forward scoring path."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import pandas as pd
import series_06_forward as fw
from series_common import ASSETS,DATES,OLD,OUT,frames,cache_jobs,sample,load


def run():
    origin=fw.records()[0]
    t=DATES["old"][0]
    data=frames()
    gold=pd.read_csv(OUT/"predictions.csv",parse_dates=["issued_at"])
    all_prices=[]
    estimates=[]
    actual={}
    dates=pd.date_range(t,periods=120,freq="h")
    scale=np.asarray(load(OLD/"selection.json")["spec"]["scale"])
    for a in ASSETS:
        j=next(j for j in cache_jobs() if j[1:3]==(a,t))
        _,anchor,paths,truth=sample(data,j)
        raw=paths.mean(0)
        fixed=anchor+(raw-anchor)*scale
        estimates.append(dict(asset=a,anchor=anchor,raw24=raw[23],raw120=raw[-1],
                            calibrated24=fixed[23],calibrated120=fixed[-1]))
        all_prices.append(pd.DataFrame(dict(asset=a,target_open_utc=dates,flat=anchor,
                       kronos_raw=raw,kronos_calibrated=fixed)))
        actual[a]=pd.DataFrame(dict(target_open_utc=dates,close=truth))
    with TemporaryDirectory() as tmp:
        p=Path(tmp)
        pd.concat(all_prices).to_csv(p/"forecast_paths.csv",index=False)
        rec=dict(issue=t,due=t+fw.LENGTH,manifest={"estimated":estimates},path=p,digest="offline-fixture")
        got=fw.evaluate(rec,actual)
        n=0
        for row in got[got.h.isin([24,120])].itertuples():
            want=gold[(gold.issued_at==t)&(gold.asset==row.asset)&(gold.model==row.method)]
            assert len(want)==1
            np.testing.assert_allclose(want[f"ape{row.h}"].iloc[0],row.ape_pct,rtol=0,atol=1e-8)
            n+=1
        assert n==12
        with patch.object(fw,"STORE",p/"ledger"),patch.object(fw,"get_actual",
             side_effect=lambda s,a,*args:(b"[]",actual[a])) as fetch:
            try: fw.settle(None,rec,rec["due"]-pd.Timedelta(seconds=1))
            except AssertionError: pass
            else: raise AssertionError("Premature evaluation")
            fetch.assert_not_called()
            fw.settle(None,rec,rec["due"])
            assert fw.scored(rec)
            try: fw.settle(None,rec,rec["due"])
            except AssertionError: pass
            else: raise AssertionError("Duplicate score accepted")
            assert fetch.call_count==2
        with patch.object(fw,"now",return_value=origin["due"]-fw.ONE),patch.object(fw,"clock") as clock:
            fw.main("cycle")
            fw.main("cycle",cache="static")
            clock.assert_not_called()
        with patch.object(fw,"records",side_effect=[[origin],[origin,object()]]), \
             patch.object(fw,"now",return_value=origin["due"]), \
             patch.object(fw,"clock",return_value=origin["due"]), \
             patch.object(fw,"scored",return_value=True),patch.object(fw,"issue") as issue:
            fw.main("cycle",cache="static")
            issue.assert_called_once()
            assert issue.call_args.kwargs == {"cache":"static"}
    print("PASS: 12 historical metrics, no premature download, maturity boundary, duplicate protection")


if __name__=="__main__": run()
