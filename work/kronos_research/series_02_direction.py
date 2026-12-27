"""Separate forecasts of sign and magnitude of terminal return. Daily training anchors."""
from series_common import ASSETS, DATES, PRICES, VOLUME, inputs, model, prediction, save, score
import numpy as np
import pandas as pd


def run():
    train,obs=inputs()
    params,prices,parts={},[],[]
    for h in (24,120):
        for a in ASSETS:
            tr=train[(train.asset==a)&(train.h==h)]
            test=obs[(obs.asset==a)&(obs.h==h)&obs.split.isin(DATES)].copy()
            assert len(test)==25 and tr.due.max()<=test.issued_at.min()
            p,params[f"sign_{a}_{h}"]=model(tr,test,PRICES+VOLUME,(tr.target>0).astype(float),logistic=True)
            ell,params[f"size_{a}_{h}"]=model(tr,test,PRICES+VOLUME,np.log1p(100*tr.target.abs()))
            mag=np.maximum(0,np.expm1(ell))/100
            raw=(test.raw/test.anchor-1).to_numpy()
            test["probability"]=p
            test["magnitude"]=mag
            test["median_train"]=tr.target.abs().median()
            test["raw_move"]=abs(raw)
            test["fixed_move"]=abs(raw)/2
            test["realized_move"]=test.target.abs()
            test["brier"]=(p-(test.target>0).astype(float))**2
            test["base_brier"]=(float((tr.target>0).mean())-(test.target>0).astype(float))**2
            parts.append(test[["asset","h","split","issued_at","probability","magnitude","median_train",
                         "raw_move","fixed_move","realized_move","brier","base_brier"]])
            for name,r in dict(flat=raw*0,raw=raw,fixed=raw/2,hard=np.sign(p-.5)*mag,
                       expected=(2*p-1)*mag,kronos_sign=np.sign(raw)*mag).items():
                prices.append(prediction(test,name,r))
    rows=pd.concat(prices,ignore_index=True)
    summary=score(rows)
    components=pd.concat(parts,ignore_index=True)
    mag_scores=[]
    for h,group in components.groupby("h"):
        for s in ("old","later","combined"):
            u=group if s=="combined" else group[group.split==s]
            for a in ["ALL",*ASSETS]:
                z=u if a=="ALL" else u[u.asset==a]
                mag_scores.append(dict(h=h,split=s,asset=a,n=len(z),brier=z.brier.mean(),
                   base_brier=z.base_brier.mean(),actual_mean_pct=100*z.realized_move.mean(),
                   **{k+"_mae_pp":100*(z[k]-z.realized_move).abs().mean()
                      for k in ["fixed_move","raw_move","median_train","magnitude"]}))
    sizes=pd.DataFrame(mag_scores)
    assert len(rows)==600 and len(components)==100
    assert np.isfinite(sizes.select_dtypes("number")).all().all()
    save("02_direction",__file__,{"windows.csv":rows,"metrics.csv":summary,
       "components.csv":components,"magnitude.csv":sizes},{"coefficients.json":params},
       dict(paired_dates=25,models=len(params),last_label=str(train.due.max()),
            first_scored=str(obs[obs.split.isin(DATES)].issued_at.min())))
    print(sizes[(sizes.asset=="ALL")&(sizes.h==120)].round(4).to_string(index=False))
    print(summary[(summary.h==120)&(summary.asset=="ALL")].pivot(index="method",columns="split",values="mape").round(5))
    print(summary[(summary.asset=="ALL")&(summary.split=="combined")][["h","method","mape","hits","directions"]].round(4).to_string(index=False))


if __name__=="__main__": run()
