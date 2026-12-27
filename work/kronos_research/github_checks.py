"""Independent arithmetic checks and a post-hoc exposure-matched timing diagnostic."""
from itertools import permutations
import json
from pathlib import Path
import pandas as pd
import numpy as np
from github_study_data import OUT, HERE, OLD, PAPER, ASSETS, DATES, plan, H, sha, load, write, frames

def ntrades(side):
    return int(np.sum(np.diff(np.r_[0,np.asarray(side,int),0])==1))


def holding_return(series,times,side):
    f=(1-plan['fee'])*(1-plan['slippage'])/((1+plan['fee'])*(1+plan['slippage']))
    values=series.loc[times,'open'].to_numpy(float).tolist()+[series.loc[times[-1]+pd.Timedelta(hours=H-1),'close']]
    x=np.array(values)
    return float(np.prod((x[1:]/x[:-1])[np.asarray(side,dtype=bool)])*f**ntrades(side)-1)


def timing(data,sig,perf):
    # Descriptive only. Keep joint BTC/ETH states and both round-trip counts fixed.
    times=DATES['later']
    output=[]
    for model in ["kronos_raw","kronos_calibrated","momentum","chronos_bolt","lightgbm"]:
        paired=sig[sig.split=='later'].pivot(index='issued_at',columns='asset',values=model)[ASSETS]
        assert pd.DatetimeIndex(pd.to_datetime(paired.index,utc=True)).equals(times)
        states=tuple(map(tuple,(paired.to_numpy()>plan["threshold"]).astype(int)))
        trades=tuple(ntrades(s) for s in zip(*states))
        returns=[]
        for p in sorted(set(permutations(states))):
            legs=tuple(zip(*p))
            if tuple(ntrades(s) for s in legs)!=trades: continue
            value=100*np.mean([holding_return(data[a],times,s) for a,s in zip(ASSETS,legs)])
            if p==states:
                recorded=perf[(perf.split=='later')&(perf.asset=='ALL')&(perf.delay_h==0)&(perf.method==model)].net_pct.item()
                assert abs(recorded-value)<1e-8
                actual=value
            returns.append(value)
        output.append(dict(model=model,n_schedules=len(returns),actual_pct=actual,
            median_pct=float(np.median(returns)),min_pct=float(min(returns)),max_pct=float(max(returns)),
            better=int(sum(x>actual+1e-8 for x in returns)),tied=int(sum(abs(x-actual)<=1e-8 for x in returns)),
            joint_states=" ".join("".join(map(str,x)) for x in states),round_trips=str(trades)))
    pd.DataFrame(output).to_csv(OUT/"timing_diagnostic.csv",index=False)
    print(pd.DataFrame(output).round(3).to_string(index=False))


def verify():
    data=frames()
    p=OUT
    sig=pd.read_csv(p/'signals.csv')
    pred=pd.read_csv(p/'predictions.csv')
    perf=pd.read_csv(p/'replay.csv')
    stats=pd.read_csv(p/'forecast_metrics.csv')
    errors={}
    for name in ["forecast_manifest.json","backtrader_verification.json"]:
        m=load(p/name)
        for f,h in (m.get("files") or m["hashes"]).items():
            assert sha(p/f)==h
    assert len(sig)==50 and len(pred)==250 and len(perf)==84 and len(stats)==30
    assert not pred.duplicated(['model','asset','issued_at']).any()
    for split,ts in DATES.items():
        for method,g in pred[pred.split==split].groupby("model"):
            assert len(g)==2*len(ts)
            ref=stats[(stats.split==split)&(stats.asset=='ALL')&(stats.model==method)].iloc[0]
            for h in [24,120]:
                true=np.array([data[r.asset].loc[pd.Timestamp(r.issued_at)+pd.Timedelta(hours=h-1),'close'] for r in g.itertuples()])
                assert np.allclose(true,g[f'y{h}'],atol=1e-9,rtol=0)
                predicted=g[f'p{h}'].to_numpy()
                err=100*np.mean(np.abs((predicted-true)/true))
                assert abs(err-ref[f'ape{h}'])<1e-10
                if method!='flat':
                    hits=int(np.sum(np.sign(predicted-g.anchor)==np.sign(true-g.anchor)))
                    assert hits==ref[f'hit{h}']
                else:
                    assert np.array_equal(predicted,g.anchor)
        s=sig[sig.split==split]
        for a in ASSETS:
            z=s[s.asset==a]
            assert pd.DatetimeIndex(pd.to_datetime(z.issued_at,utc=True)).equals(ts)
            for row in z.itertuples():
                d=data[a]
                t=pd.Timestamp(row.issued_at)
                before=d.loc[t-pd.Timedelta(hours=1),'close']
                mom=before/d.loc[t-pd.Timedelta(hours=121),'close']-1
                assert abs(row.momentum-mom)<1e-12 and abs(before-row.anchor)<1e-8
            for method in ["cash","buy_hold","momentum","kronos_raw","kronos_calibrated","chronos_bolt","lightgbm"]:
                if method in ['buy_hold','cash']: side=[method=='buy_hold']*len(z)
                else: side=z[method].to_numpy()>plan['threshold']
                val=holding_return(data[a],ts,side)*100
                reference=perf[(perf.method==method)&(perf.asset==a)&(perf.split==split)&(perf.delay_h==0)].net_pct.item()
                errors[split+a+method]=abs(val-reference)
    assert max(errors.values())<1e-8
    timing(data,sig,perf)
    saved=pd.read_csv(p/"saved_forecasts.csv")
    assert len(saved)==8
    for row in saved.itertuples():
        t=pd.Timestamp(row.issued_at)
        source=OLD/"forward"/t.strftime("%Y%m%dT%H%MZ")/"summary.json"
        item=load(source)['assets'][row.asset]['points']['120']
        assert abs(row.forecast-item['forecast'])<1e-7
        assert abs(row.actual-data[row.asset].loc[t+pd.Timedelta(hours=119),'close'])<1e-8
        assert row.hit==int(np.sign(row.actual-row.anchor)==np.sign(row.forecast-row.anchor))
    info=dict(verified=True,signal_pairs=len(sig),prediction_checks=len(pred)*2,archive_records=len(saved),
              max_replay_return_difference_pp=max(errors.values()),n_portfolios=len(perf[perf.asset=="ALL"]),
              timing_note="Post-hoc permutations preserving the paired state counts and the exact buy/sell counts per asset. Descriptive only.",
              source=sha(Path(__file__)),files={x:sha(OUT/x) for x in ["timing_diagnostic.csv","saved_forecasts.csv",
              "backtrader_verification.json","forecast_manifest.json","xau/quality.json"]})
    write(p/"verification.json",info)
    print('PASS',info['prediction_checks'],info['max_replay_return_difference_pp'])


if __name__=='__main__':
    verify()
