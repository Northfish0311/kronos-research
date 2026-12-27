"""Calibrate empirical 80% forecast intervals from early saved Kronos windows."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from github_study_data import PROJECT, load, sha, write

DEST=PROJECT/"outputs/kronos-factors-20261227"
PREVIOUS=PROJECT/"outputs/kronos-stars-20261227"
SPEC=load(DEST/"interval_plan.json")


def kth(values):
    values=np.sort(np.asarray(values,float))
    assert len(values)==48 and np.isfinite(values).all()
    index=min(len(values),math.ceil((len(values)+1)*.8))-1
    return float(values[index]),index+1


def main():
    assert sha(DEST/"uncertainty_rows.csv")==SPEC["pinned_uncertainty_rows_sha256"]
    source=pd.read_csv(DEST/"uncertainty_rows.csv",parse_dates=["issued_at"])
    assert sha(PREVIOUS/"inputs.csv")==SPEC["pinned_inputs_sha256"]
    inputs=pd.read_csv(PREVIOUS/"inputs.csv",parse_dates=["issued_at"])
    source=source.merge(inputs[["asset","issued_at","h","raw"]],
                        on=["asset","issued_at","h"],validate="one_to_one")
    assert len(source)==220 and (source.anchor>0).all() and (source.std_return>0).all()
    records=[]
    scales={}
    for h in (24,120):
        cal=source[(source.h==h)&(source.split=="calibration")]
        assert len(cal)==48 and cal.issued_at.nunique()==24
        center=cal.anchor+.5*(cal.raw-cal.anchor)
        residual=np.abs(cal.actual-center)/(cal.anchor*cal.std_return)
        raw_flat=np.abs(cal.actual-cal.anchor)/cal.anchor
        score,order=kth(residual)
        flat,order2=kth(raw_flat)
        assert order==order2==40
        scales[h]=dict(samples=len(cal),dates=cal.issued_at.nunique(),multiplier=score,flat_half_width=flat,
                       fit_latest_issue=str(cal.issued_at.max()),fit_latest_due=str((cal.issued_at+pd.Timedelta(hours=h)).max()))
        testing=source[(source.h==h)&(source.split!="calibration")]
        assert len(testing)==62
        assert (testing.issued_at>=(cal.issued_at+pd.Timedelta(hours=h)).max()).all()
        for row in testing.itertuples():
            middle=row.anchor+.5*(row.raw-row.anchor)
            half_width=score*row.anchor*row.std_return
            methods={
                "raw_samples":(row.q10,row.q90),
                "calibrated_samples":(middle-half_width,middle+half_width),
                "flat_history":(row.anchor*(1-flat),row.anchor*(1+flat)),
            }
            for method,(lo,hi) in methods.items():
                assert 0<lo<hi
                records.append(dict(split=row.split,h=h,asset=row.asset,issued_at=row.issued_at,
                    model=method,lower=lo,upper=hi,actual=row.actual,
                    covered=int(lo<=row.actual<=hi),half_width_pct=50*(hi-lo)/row.anchor))
    table=pd.DataFrame(records)
    assert len(table)==372
    stats=[]
    for (split,h,model),group in table.groupby(["split","h","model"]):
        for asset in ["ALL","BTCUSDT","ETHUSDT"]:
            sub=group if asset=="ALL" else group[group.asset==asset]
            assert len(sub) in (6,7,12,14,18,36)
            stats.append(dict(split=split,h=h,asset=asset,model=model,n=len(sub),
                dates=sub.issued_at.nunique(),coverage=sub.covered.mean(),
                half_width_pct=sub.half_width_pct.mean()))
    info=pd.DataFrame(stats)
    table.to_csv(DEST/"intervals.csv",index=False)
    info.to_csv(DEST/"interval_metrics.csv",index=False)
    write(DEST/"interval_verification.json",dict(passed=True,fit=scales,source_sha256=sha(Path(__file__)),
        plan_sha256=sha(DEST/"interval_plan.json"),rows=len(table),
        files={name:sha(DEST/name) for name in ["intervals.csv","interval_metrics.csv"]}))
    print(info[info.asset=="ALL"].round(4).to_string(index=False),flush=True)
    print(scales,flush=True)


if __name__=="__main__":
    main()
