"""Compare shared and per-asset model fits using the same dated observations."""
from series_common import (ASSETS, DATES, F, PRICES, VOLUME, CROSS, PREV, CUTOFF,
    cache_jobs,fit_scale,inputs,model,prediction,sample,save,score,frames)
import numpy as np
import pandas as pd


def run():
    train,obs=inputs()
    data=frames()
    caches=list(cache_jobs())
    assert len(caches)==110
    for j in caches:
        _,a,t,*_=j
        _,anchor,paths,truth=sample(data,j)
        u=obs[(obs.asset==a)&(obs.issued_at==t)].sort_values("h")
        assert u.h.tolist()==[24,120]
        np.testing.assert_allclose(u.raw,paths[:,[23,119]].mean(0),atol=1e-7,rtol=0)
        np.testing.assert_allclose(u.actual,truth[[23,119]],atol=1e-7,rtol=0)
        np.testing.assert_allclose(u.anchor,anchor,atol=1e-7,rtol=0)
    reference=pd.read_csv(PREV/"audit.csv",parse_dates=["issued_at"]).set_index(["h","issued_at"])
    pred=pd.read_csv(F/"forecasts.csv",parse_dates=["issued_at"]).set_index(["h","asset","issued_at","model"])
    coefficients,records,rows={},[],[]
    for h in (24,120):
        test=obs[(obs.h==h)&obs.split.isin(DATES)].copy().reset_index(drop=True)
        hist=train[train.h==h]
        assert len(test)==50 and hist.due.max()<=CUTOFF
        pool,coefficients[f"pooled_{h}"]=model(hist,test,PRICES+["asset_eth"]+VOLUME+CROSS)
        test["pool"]=np.clip(pool,-.30,.30)
        for a in ASSETS:
            mask=test.asset==a
            y,coefficients[f"{a}_{h}"]=model(hist[hist.asset==a],test[mask],PRICES+VOLUME+CROSS)
            test.loc[mask,"ind"]=np.clip(y,-.30,.30)
        for t in sorted(test.issued_at.unique()):
            unknown=obs.copy()
            unknown.loc[unknown.due>t,"actual"]*=3
            for a in [None,*ASSETS]:
                val,n,last=fit_scale(obs,t,h,a)
                assert (val,n,last)==fit_scale(unknown.iloc[::-1],t,h,a)
                assert (val,n,last)==fit_scale(obs[obs.due<=t],t,h,a)
                if a:
                    other=obs.copy()
                    other.loc[other.asset!=a,"actual"]*=1.37
                    assert (val,n,last)==fit_scale(other,t,h,a)
                    test.loc[(test.issued_at==t)&(test.asset==a),"sep_scale"]=val
                else:
                    assert val==reference.loc[(h,t),"scale"]
                    test.loc[test.issued_at==t,"shared_scale"]=val
                records.append(dict(h=h,asset=a or "ALL",issued_at=t,dates=n,last_due=last,scale=val))
        for k in test.itertuples():
            assert abs(pred.loc[(h,k.asset,k.issued_at,"all"),"forecast_return"]-k.pool)<1e-10
        raw=test.raw/test.anchor-1
        for name,v in dict(flat=raw*0,raw=raw,fixed=.5*raw,pooled=raw*test.shared_scale,
              separate=raw*test.sep_scale,ridge_pooled=test.pool,ridge_separate=test.ind,
              fusion_pooled=(.5*raw+test.pool)/2,fusion_separate=(raw*test.sep_scale+test.ind)/2).items():
            rows.append(prediction(test,name,v))
    scores=pd.concat(rows,ignore_index=True)
    summary=score(scores)
    audit=pd.DataFrame(records)
    assert len(audit)==150 and (audit.last_due<=audit.issued_at).all()
    pairs=score(scores[scores.method.isin(["separate","pooled","flat"])],"pooled")
    save("01_assets",__file__,{"windows.csv":scores,"metrics.csv":summary,"scales.csv":audit,
        "paired.csv":pairs[pairs.method=="separate"]},{"coefficients.json":coefficients},
        dict(caches=len(caches),maturity_checks=len(audit),future_change_checks=len(audit),
             other_asset_isolation=100,paired_dates=25,matched_pooled_fits=50))
    print(summary[(summary.h==120)&(summary.split=="combined")].pivot(index="method",columns="asset",values="mape").round(5))
    print(audit.groupby(["h","asset"]).scale.agg(["min","median","max"]))
    print(summary[(summary.h==120)&(summary.asset=="ALL")&summary.method.isin(["separate","pooled","fixed"])].round(4).to_string(index=False))


if __name__=="__main__": run()
