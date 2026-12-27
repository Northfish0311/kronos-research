"""Audit whether Kronos-mini's 64 saved paths identify unreliable forecasts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from github_study_data import ASSETS, DATES, OLD, OUT, PROJECT, frames, load, sha, write
from github_replay import accounting, run_bt, stats

DEST = PROJECT / "outputs/kronos-factors-20261227"
PREVIOUS = PROJECT / "outputs/kronos-stars-20261227"
SPEC = load(DEST / "uncertainty_plan.json")
HORIZONS = (24, 120)


def records(data):
    assert sha(OLD/"experiments/ridge_20261111/window_metrics.csv")==SPEC["pinned"]["oldMetrics"]
    assert sha(OUT/"new_samples/manifest.json")==SPEC["pinned"]["newManifest"]
    assert sha(PREVIOUS/"inputs.csv")==SPEC["pinned"]["previousInputs"]
    old = pd.read_csv(OLD/"experiments/ridge_20261111/window_metrics.csv").set_index(["asset","issued_at"])
    later = {(x["asset"],x["issued_at"]):x for x in load(OUT/"new_samples/manifest.json")}
    prev = pd.read_csv(PREVIOUS/"inputs.csv",parse_dates=["issued_at"])
    rows=[]
    for (asset,t), group in prev.groupby(["asset","issued_at"]):
        assert len(group)==2
        split=group.split.iloc[0]
        if split=="later":
            item=later[asset,str(t)]
            cache=OUT/"new_samples"/item["file"]
            digest=item["sha256"]
        else:
            item=old.loc[(asset,str(t))]
            assert split==("old" if item.split=="test" else item.split)
            cache=OLD/"cache"/item.cache
            digest=item.cache_sha256
        assert sha(cache)==digest
        with np.load(cache,allow_pickle=False) as z:
            meta=json.loads(str(z["metadata"]))
            paths=z["paths"]
        assert paths.shape==(64,120,6) and np.isfinite(paths).all()
        assert meta["asset"]==asset and meta["samples"]==64
        d=data[asset]
        idx=d.index.get_loc(t)
        anchor=float(d.close.iloc[idx-1])
        assert anchor==group.anchor.iloc[0]
        if split=="later":
            assert meta["issued_at"]==str(t)
        else:
            assert meta["end"]==idx
        for r in group.itertuples():
            values=paths[:,r.h-1,3].astype(float)
            assert np.all(values>0)
            np.testing.assert_allclose(values.mean(),r.raw,rtol=0,atol=2e-6)
            actual=float(r.y)
            returns=values/anchor-1
            low,high=np.quantile(values,[.1,.9])
            p_up=float(np.mean(values>anchor))
            rows.append(dict(asset=asset,issued_at=t,split=split,h=r.h,anchor=anchor,actual=actual,
                             p_up=p_up,std_return=float(returns.std(ddof=1)),
                             q10=low,q90=high,covered80=int(low<=actual<=high),
                             confident=int(p_up>=.75 or p_up<=.25),
                             predicted_direction=int(np.sign(r.raw-anchor)),
                             actual_direction=int(np.sign(actual-anchor)),
                             raw_ape=100*abs(r.raw-actual)/actual,
                             flat_ape=100*abs(anchor-actual)/actual,
                             calibrated_ape=100*abs(anchor+.5*(r.raw-anchor)-actual)/actual))
    result=pd.DataFrame(rows)
    assert len(result)==220
    assert result.groupby(["split","h"]).size().to_dict()=={
      ("calibration",24):48,("calibration",120):48,("validation",24):12,("validation",120):12,
      ("old",24):36,("old",120):36,("later",24):14,("later",120):14}
    return result


def describe(tab):
    med={h:float(tab[(tab.split=="calibration")&(tab.h==h)].std_return.median()) for h in HORIZONS}
    tab["spread_group"]=["high" if row.std_return>=med[row.h] else "low" for row in tab.itertuples()]
    summary=[]
    for split in ("validation","old","later"):
        for h in HORIZONS:
            base=tab[(tab.split==split)&(tab.h==h)]
            for category,column in [("ALL",None),("dispersion","spread_group"),("confidence","confident")]:
                if column is None:
                    groups=[("ALL",base)]
                else:
                    groups=list(base.groupby(column))
                for value,sample in groups:
                    summary.append(dict(split=split,h=h,category=category,value=value,n=len(sample),
                        dates=sample.issued_at.nunique(),mean_p_up=sample.p_up.mean(),
                        mean_spread=sample.std_return.mean(),coverage80=sample.covered80.mean(),
                        direction_hit=(sample.predicted_direction==sample.actual_direction).mean(),
                        flat_mape=sample.flat_ape.mean(),raw_mape=sample.raw_ape.mean(),
                        calibrated_mape=sample.calibrated_ape.mean()))
    return tab,pd.DataFrame(summary),med


def paper(data,table):
    assert sha(PREVIOUS/"paper.csv")==SPEC["pinned"]["previousPaper"]
    expected=pd.read_csv(PREVIOUS/"paper.csv").set_index(["split","delay_h","asset","method"])
    previous_signals=pd.read_csv(OUT/"signals.csv").set_index(["split","asset","issued_at"])
    rows=[]
    checks=[]
    for split,dates in DATES.items():
        for delay in (0,1):
            for method in ("frozen","filtered"):
                curves,orders,exposure=[],[],[]
                for asset in ASSETS:
                    df=data[asset]
                    check=table[(table.split==split)&(table.asset==asset)&(table.h==120)].sort_values("issued_at")
                    assert pd.DatetimeIndex(check.issued_at).equals(dates)
                    raw=previous_signals.loc[[(split,asset,str(t)) for t in dates],
                                             "kronos_calibrated"].to_numpy(float)
                    fixed=raw>.005
                    flags=fixed & (check.p_up.to_numpy()>=.75) if method=="filtered" else fixed
                    block=df.loc[dates[0]:dates[-1]+pd.Timedelta(hours=119),
                                 ["open","high","low","close","volume"]].copy()
                    changes={i*120+delay:bool(f) for i,f in enumerate(flags)}
                    changes[len(block)]=False
                    manual,trades=accounting(block,changes)
                    btcurve,filled=run_bt(block,changes)
                    assert len(trades)==len(filled)
                    np.testing.assert_allclose(manual,btcurve,atol=1e-9,rtol=0)
                    checks.append(float(abs(manual-btcurve).max()))
                    curves.append(btcurve)
                    orders.append(len(trades))
                    exposure.append(100*(sum(flags)*120-int(flags[-1])*delay)/len(block))
                for asset,curve,n,exp in zip([*ASSETS,"ALL"],curves+[np.mean(curves,axis=0)],
                                             orders+[sum(orders)],exposure+[np.mean(exposure)]):
                    result=stats(curve)
                    if method=="frozen":
                        reference=expected.loc[(split,delay,asset,"kronos_calibrated")]
                        np.testing.assert_allclose([result["net_pct"],result["drawdown_pct"],n,exp],
                            [reference.net_pct,reference.drawdown_pct,reference.orders,reference.exposure_pct],
                            atol=1e-8,rtol=0)
                    rows.append(dict(split=split,delay_h=delay,asset=asset,method=method,
                                     orders=n,exposure_pct=exp,**result))
    assert len(checks)==16 and max(checks)<1e-9
    return pd.DataFrame(rows),max(checks)


def compare_holding_dates(data,table,paper_results):
    """Descriptive timing comparison with one BTC and one ETH holding block."""
    dates=DATES["later"]
    blocks={asset:data[asset].loc[dates[0]:dates[-1]+pd.Timedelta(hours=119),
                            ["open","high","low","close","volume"]].copy() for asset in ASSETS}
    observed={}
    signals=pd.read_csv(OUT/"signals.csv").set_index(["split","asset","issued_at"])
    for asset in ASSETS:
        z=table[(table.split=="later")&(table.h==120)&(table.asset==asset)].sort_values("issued_at")
        raw=signals.loc[[("later",asset,str(t)) for t in dates],"kronos_calibrated"].to_numpy(float)
        active=np.flatnonzero((raw>.005)&(z.p_up.to_numpy()>=.75))
        assert len(active)==1
        observed[asset]=int(active[0])
    outcomes=[]
    for btc_index in range(len(dates)):
        for eth_index in range(len(dates)):
            equity=[]
            for asset,chosen in zip(ASSETS,(btc_index,eth_index)):
                changes={i*120:(i==chosen) for i in range(len(dates))}
                changes[len(blocks[asset])]=False
                curve,orders=accounting(blocks[asset],changes)
                assert len(orders)==2
                equity.append(curve)
            performance=stats(np.mean(equity,axis=0))
            outcomes.append(dict(btc_window=btc_index,eth_window=eth_index,
                                 btc_issue=dates[btc_index],eth_issue=dates[eth_index],
                                 **performance))
    results=pd.DataFrame(outcomes)
    realised=results.loc[(results.btc_window==observed[ASSETS[0]])&
                         (results.eth_window==observed[ASSETS[1]]),"net_pct"].iloc[0]
    reference=paper_results.loc[(paper_results.split=="later")&(paper_results.delay_h==0)&
                                (paper_results.asset=="ALL")&(paper_results.method=="filtered"),"net_pct"].iloc[0]
    np.testing.assert_allclose(realised,reference,rtol=0,atol=1e-9)
    return results,dict(schedules=len(results),observed=dict(observed),net_pct=float(realised),
        median_pct=float(results.net_pct.median()),better=int((results.net_pct>realised+1e-9).sum()),
        best_pct=float(results.net_pct.max()),worst_pct=float(results.net_pct.min()),
        interpretation="Post-hoc descriptive schedule comparison; prior rule outcomes were already viewed")


def main():
    data=frames()
    original=records(data)
    table,summary,cutoffs=describe(original)
    comparison,error=paper(data,table)
    timing,timing_summary=compare_holding_dates(data,table,comparison)
    result={}
    for name,frame in [("uncertainty_rows",table),("uncertainty_summary",summary),
                       ("uncertainty_paper",comparison),("uncertainty_timing",timing)]:
        path=DEST/(name+".csv")
        frame.to_csv(path,index=False)
        result[path.name]=sha(path)
    write(DEST/"uncertainty_timing.json",timing_summary)
    result["uncertainty_timing.json"]=sha(DEST/"uncertainty_timing.json")
    write(DEST/"uncertainty_verification.json",dict(passed=True,source_sha256=sha(Path(__file__)),
        plan_sha256=sha(DEST/"uncertainty_plan.json"),rows=len(table),median_training_spread=cutoffs,
        paper_runs=16,max_paper_equity_difference=error,files=result))
    print(summary.round(4).to_string(index=False),flush=True)
    print(comparison[(comparison.asset=="ALL")&(comparison.delay_h==0)].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
