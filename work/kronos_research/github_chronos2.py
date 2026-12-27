"""Post-hoc direct 120-step forecast cross-check, kept separate from the original plan."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from github_study_data import OUT, HERE, ASSETS, DATES, H, LB, plan, sha, write, load, frames

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
sys.path.insert(0,str(HERE/"chronos_ext"))
from github_replay import run_bt, accounting, stats, THRESHOLD
from github_checks import holding_return

DEST=OUT/"supplement_chronos2"
REV="ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a"
PATH=HERE/"chronos2_small"/REV


def main():
    import torch
    from chronos import Chronos2Pipeline
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True)
    assert sha(PATH/"config.json")=="f2780468adc8b16322aa0b6e28b26476c9401ecf64ab53292b6d2b0d3f423722"
    assert sha(PATH/"model.safetensors")=="492290ae82bb89f9769e3479ce90b3179de1f33e600c34daa0352531538b23cd"
    pipeline=Chronos2Pipeline.from_pretrained(str(PATH),device_map="cpu",local_files_only=True)
    assert pipeline.model_prediction_length>=H
    print(type(pipeline).__name__,pipeline.model_prediction_length,flush=True)
    data=frames()
    primary=pd.read_csv(OUT/"predictions.csv")
    baseline=primary[primary.model=="flat"].set_index(["split","asset","issued_at"])
    preds=[];curves=[];score=[];orders=[];trade=[];checks=[]
    for split,ts in DATES.items():
        for t in ts:
            for a in ASSETS:
                d=data[a]
                idx=d.index.get_loc(t)
                # Each call sees only one series before the prediction anchor.
                ctx=d.close.iloc[idx-LB:idx].to_numpy()
                assert len(ctx)==LB and d.index[idx-1]==t-pd.Timedelta(hours=1)
                with torch.inference_mode():
                    q,_=pipeline.predict_quantiles(inputs=ctx.astype('float32').reshape(1,1,LB),
                        prediction_length=H,quantile_levels=[.5],cross_learning=False,limit_prediction_length=True)
                p=q[0][0,:,0].cpu().numpy().astype(float)
                assert p.shape==(H,) and np.isfinite(p).all() and (p>0).all()
                y=d.close.iloc[idx:idx+H].to_numpy()
                ref=baseline.loc[(split,a,str(t))]
                assert abs(y[-1]-ref.y120)<1e-7 and abs(ctx[-1]-ref.anchor)<1e-7
                ape=100*abs(p/y-1)
                hit=(np.sign(p-ctx[-1])==np.sign(y-ctx[-1]))
                preds.append(dict(split=split,asset=a,issued_at=str(t),anchor=ctx[-1],
                                  p24=p[23],p120=p[-1],y24=y[23],y120=y[-1],
                                  hit24=int(hit[23]),hit120=int(hit[-1]),ape24=ape[23],ape120=ape[-1],
                                  path_mape=ape.mean(),delta120=ape[-1]-ref.ape120,
                                  pred_ret=p[-1]/ctx[-1]-1))
                curves.append(p)
    table=pd.DataFrame(preds)
    assert len(table)==50
    table.to_csv(DEST/"predictions.csv",index=False)
    np.savez_compressed(DEST/"paths.npz",close=np.stack(curves))
    for split,ts in DATES.items():
        for a in ["ALL",*ASSETS]:
            g=table[table.split==split]
            if a!="ALL": g=g[g.asset==a]
            grouped=g.groupby("issued_at").delta120.mean().to_numpy()
            samples=np.random.default_rng(314159).choice(grouped,(10000,len(grouped)),replace=True).mean(1)
            lo,hi=np.quantile(samples,[.025,.975])
            score.append(dict(split=split,asset=a,model="chronos2",n=len(g),ape120=g.ape120.mean(),
                              ape24=g.ape24.mean(),path_mape=g.path_mape.mean(),hit120=g.hit120.sum(),
                              hit24=g.hit24.sum(),delta120=g.delta120.mean(),ci_low=lo,ci_high=hi))
        for delay in (0,1):
            portfolio=[];n=0;hours=0
            for a in ASSETS:
                d=data[a]
                block=d.loc[ts[0]:ts[-1]+pd.Timedelta(hours=H-1),["open","high","low","close","volume"]].copy()
                st=table[(table.asset==a)&(table.split==split)]
                assert pd.DatetimeIndex(pd.to_datetime(st.issued_at,utc=True)).equals(ts)
                targets=st.pred_ret.to_numpy()>THRESHOLD
                changes={i*H+delay:bool(v) for i,v in enumerate(targets)}
                changes[len(block)]=False
                curve,fills=run_bt(block,changes)
                ref,expected=accounting(block,changes)
                assert len(fills)==len(expected)
                checks.append(float(np.max(abs(curve-ref))))
                if delay==0:
                    assert abs(curve[-1]-1-holding_return(d,ts,targets))<1e-9
                pos=np.zeros(len(block),dtype=bool)
                for r,ex in zip(fills,expected):
                    assert (r["i"],r['side'])==ex[:2]
                    np.testing.assert_allclose([r["fill"],r["quantity"],r["fee"]],ex[2:],atol=1e-11,rtol=1e-10)
                    pos[r["i"]:]=r["side"]=="buy"
                    orders.append(dict(asset=a,split=split,delay_h=delay,utc=str(ts[0]+pd.Timedelta(hours=r["i"])),**r))
                n+=len(fills);hours+=int(pos.sum());portfolio.append(curve)
                trade.append(dict(split=split,delay_h=delay,asset=a,method="chronos2",orders=len(fills),
                                  exposure_time_pct=100*pos.mean(),**stats(curve)))
            combo=np.mean(portfolio,axis=0)
            trade.append(dict(split=split,delay_h=delay,asset="ALL",method="chronos2",orders=n,
                              exposure_time_pct=100*hours/2/len(combo),**stats(combo)))
    pd.DataFrame(score).to_csv(DEST/"forecast_metrics.csv",index=False)
    pd.DataFrame(trade).to_csv(DEST/"replay.csv",index=False)
    pd.DataFrame(orders).to_csv(DEST/"simulated_orders.csv",index=False)
    assert len(checks)==8 and max(checks)<1e-9
    print(pd.DataFrame(score).round(4).to_string(index=False))
    print(pd.DataFrame(trade).query("asset=='ALL'").round(3).to_string(index=False))
    write(DEST/"verification.json",dict(passed=True,revision=REV,model="autogluon/chronos-2-small",
          model_prediction_length=pipeline.model_prediction_length, cross_learning=False,
          inference="one window per call, median price, no sampling or extrapolation",backtrader_runs=len(checks),
          max_equity_difference=max(checks),plan="Post-hoc supplementary model after checking the original results.",
          source_sha256=sha(Path(__file__)), files={f:sha(DEST/f) for f in
          ["predictions.csv","paths.npz","forecast_metrics.csv","replay.csv","simulated_orders.csv"]}))


if __name__=="__main__":
    main()
