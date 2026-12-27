"""Review evidence for the research note, independent numeric checks, and compact per-date data."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from github_study_data import HERE, OLD, OUT, PAPER, ASSETS, DATES, PROTOCOL, plan, frames, load, sha, write

SUB=OUT/"supplement_chronos2"


def legacy_models(data):
    jobs=[j for j in PROTOCOL['comparison'] if j['asset'] in ASSETS]
    assert len(jobs)==36
    rows=[]
    for name in ['mini','small','base']:
        res=load(OLD/'comparison'/(name+'.json'))
        saved={x["window"]:x for x in res['cache_manifest']}
        for job in jobs:
            item=saved[job["id"]]
            file=OLD/'cache'/item["file"]
            assert sha(file)==item["sha256"]
            asset=job['asset']
            with np.load(file,allow_pickle=False) as z:
                m=json.loads(str(z['metadata']))
                assert m['asset']==asset and m['engine']['model']=='Kronos-'+name
                assert m['end']==job['end'] and m['data_sha256']==PROTOCOL['data_hashes'][asset]
                assert m['lookback']==400 and m['samples']==8 and m['horizon']==120
                paths=z['paths'][:,:,3].astype(float)
            assert paths.shape==(8,120) and np.isfinite(paths).all()
            i=job['end']
            d=data[asset]
            assert d.index[i]==pd.Timestamp(job['issued_at'])
            actual=d.close.iloc[i:i+120].to_numpy()
            last=d.close.iloc[i-1]
            predicted=paths.mean(0)
            rows.append(dict(model=name,asset=asset,issued_at=job['issued_at'],seed=m['seed'],
                             path_mape=100*np.mean(abs(predicted/actual-1)),
                             flat=100*np.mean(abs(last/actual-1)),
                             endpoint=100*abs(predicted[-1]/actual[-1]-1)))
    tab=pd.DataFrame(rows)
    assert (tab.groupby(['asset','issued_at']).seed.nunique()==1).all()
    tab.to_csv(OUT/'legacy_comparison.csv',index=False)
    print(tab.groupby('model')[['path_mape','endpoint','flat']].mean().round(5))


def main():
    data=frames()
    legacy_models(data)
    for folder,manifest in [(OUT,'verification.json'),(OUT,'forecast_manifest.json'),(OUT,'backtrader_verification.json'),(SUB,'verification.json')]:
        info=load(folder/manifest)
        assert all(sha(folder/n)==h for n,h in (info.get('files') or info.get('hashes')).items())
    for a in ASSETS:
        md=load(OUT/'extension'/(a+'.meta.json'))
        rows=[]
        for page in md['pages']:
            file=OUT/'extension'/page['file']
            assert sha(file)==page['sha256']
            rows.extend(load(file))
        assert len(rows)==1200
        np.testing.assert_allclose(np.asarray(rows)[:,[1,2,3,4,5,7]].astype(float),
           data[a].tail(1200)[['open','high','low','close','volume','amount']].to_numpy(),rtol=1e-12,atol=1e-9)
    pr=pd.read_csv(OUT/'predictions.csv')
    c2=pd.read_csv(SUB/'predictions.csv')
    c2['model']='chronos2'
    table=pd.concat([pr,c2],ignore_index=True)
    methods=['kronos_calibrated','kronos_raw','lightgbm','chronos_bolt','chronos2']
    vis={}
    for split,ts in DATES.items():
        vis[split]={}
        for a in ASSETS:
            results=[]
            for t in ts:
                g=table[(table.split==split)&(table.asset==a)&(table.issued_at==str(t))].set_index('model')
                assert len(g)==6 and g.index.nunique()==6
                d=data[a]; idx=d.index.get_loc(t); anchor=d.close.iloc[idx-1]; true=d.close.iloc[idx+119]
                assert abs(g.loc['flat','p120']-anchor)<1e-8
                np.testing.assert_allclose(g['y120'],true,atol=1e-8,rtol=0)
                np.testing.assert_allclose(g['y24'],d.close.iloc[idx+23],atol=1e-8,rtol=0)
                for h in [24,120]:
                    np.testing.assert_allclose(100*(g[f'p{h}']/g[f'y{h}']-1).abs(),g[f'ape{h}'],atol=1e-8,rtol=0)
                returns=np.array([true,*g.loc[methods,'p120']])/anchor-1
                results.append([t.strftime("%m/%d"),*np.round(100*returns,6).tolist()])
            vis[split][a[:3]]=results
    write(OUT/'comparison_display.json',vis)
    assert len(table)==300
    overall=pd.concat([pd.read_csv(OUT/'forecast_metrics.csv'),pd.read_csv(SUB/'forecast_metrics.csv')])
    for scope in ['old','later']:
        q=table[(table.split==scope)&(table.model=='kronos_calibrated')]
        print(scope,'down',int((q.y120<q.anchor).sum()),'/',len(q))
        for name in [*methods,'flat']:
            sub=table[(table.split==scope)&(table.model==name)]
            result=overall[(overall.split==scope)&(overall.asset=='ALL')&(overall.model==name)].iloc[0]
            assert abs(result.ape120-sub.ape120.mean())<1e-9
            if name!='flat':
                assert result.hit120==int((np.sign(sub.p120-sub.anchor)==np.sign(sub.y120-sub.anchor)).sum())
    xau=OUT/'xau'
    assert sha(xau/'xauusd_h1_review.csv')==load(xau/'quality.json')['hourly_hash']
    audit=pd.read_csv(xau/'audit.csv')
    mismatches=[]
    for n in audit.loc[audit.file.str.startswith('xauusd_bid')].file:
        b=pd.read_csv(xau/'raw'/n,usecols=['timestamp'])
        a=pd.read_csv(xau/'raw'/n.replace('_bid_','_ask_'),usecols=['timestamp'])
        if len(b)!=len(a):
            for ts in set(a.timestamp)^set(b.timestamp):
                mismatches.append([str(pd.Timestamp(ts,unit='ms',tz='UTC')),'ask' if ts in set(a.timestamp) else 'bid'])
    print('unpaired minute',mismatches)
    official=load(OUT/'github_sources.json')
    stars={r['full_name'].lower() for r in load(HERE.parents[1]/'outputs/github-northfish0311-stars.json')}
    n=sum(1 for r in official if r['project'].lower() not in stars)
    assert len(set(j['project'] for j in official))==30 and n==28
    print('Reviewed',len(official),'of which outside old stars',n)
    summary=dict(checked=True,reviewed_github_repositories=len(official),absent_from_previous_star_list=n,
                 tested_model_origin_pairs=300,checked_forecast_endpoints=600,
                 legacy_models_windows_per_model=36,unpaired_xau_minutes=mismatches,
                 files={x:sha(OUT/x) for x in ['legacy_comparison.csv','comparison_display.json','github_sources.json',
                       'verification.json','supplement_chronos2/verification.json','plan.json']})
    write(OUT/'study_audit.json',summary)


if __name__=='__main__':
    main()
