"""New public closed-bar snapshot, then apply the FROZEN validation winner.

The candidate remains explicitly experimental if its held-out test failed.
Uncertainty bands use held-out forecast residuals, not sampled candle lows/highs.
"""
from __future__ import annotations
import argparse, datetime as dt, json
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from fetch_data import get,HOST,sha
from engine_cached import CachedEngine
from kronos_cal120 import aggregates,apply_spec,write_json,LB,HL,SC,T

def fetch_latest(root):
    s=requests.Session();s.trust_env=False
    server=get(s,'/api/v3/time')['serverTime']
    cutoff=pd.Timestamp(server,unit='ms',tz='UTC').floor('h')
    folder=root/'forward'/cutoff.strftime('%Y%m%dT%H%MZ')
    if (folder/'summary.json').exists(): raise FileExistsError('This forecast already exists; select a later hour')
    folder.mkdir(parents=True,exist_ok=True)
    meta=dict(server_time_ms=server,issued_after_utc=str(cutoff),source=HOST,assets={})
    for asset in ['BTCUSDT','ETHUSDT']:
        data=get(s,'/api/v3/klines',dict(symbol=asset,interval='1h',limit=LB,endTime=int(cutoff.timestamp()*1000)-1))
        raw=folder/(asset+'_raw.json');raw.write_text(json.dumps(data),encoding='utf-8')
        d=pd.DataFrame(data)
        f=pd.DataFrame({'timestamp':pd.to_datetime(d[0].astype('int64'),unit='ms',utc=True),
            **{c:d[i].astype(float) for c,i in [('open',1),('high',2),('low',3),('close',4),('volume',5),('amount',7)]}})
        expected=pd.date_range(cutoff-pd.Timedelta(hours=LB),cutoff,freq='h',inclusive='left')
        if not pd.DatetimeIndex(f.timestamp).equals(expected):raise ValueError('Incomplete latest context')
        if not (d[6].astype('int64')<int(cutoff.timestamp()*1000)).all():raise ValueError('Unclosed latest bar')
        if not (d[6].astype('int64')==d[0].astype('int64')+3_600_000-1).all():raise ValueError('Malformed hourly close time')
        if not np.isfinite(f.iloc[:,1:].to_numpy()).all():raise ValueError('Nonfinite latest context')
        if (f[['open','high','low','close']].to_numpy()<=0).any() or (f[['volume','amount']].to_numpy()<0).any():
            raise ValueError('Invalid price/volume sign')
        if ((f.high<f[['open','close','low']].max(axis=1))|(f.low>f[['open','close','high']].min(axis=1))).any():
            raise ValueError('Invalid latest OHLC')
        f.to_csv(folder/(asset+'_context.csv'),index=False)
        meta['assets'][asset]=dict(raw_sha256=sha(raw),context_sha256=sha(folder/(asset+'_context.csv')),last_close=float(f.close.iloc[-1]))
    write_json(folder/'snapshot.json',meta)
    return folder

def forecast(root,folder,device='cuda'):
    if (folder/'summary.json').exists():
        raise FileExistsError('Completed forecast is immutable; use a new hourly snapshot')
    selection=json.loads((root/'selection.json').read_text(encoding='utf-8'))
    test=json.loads((root/'test_results.json').read_text(encoding='utf-8'))
    frozen=selection['spec']
    if test['selection_sha256']!=sha(root/'selection.json'):
        raise ValueError('Selection changed after test')
    # Exact held-out residuals provide descriptive empirical error ranges.
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    if selection['protocol_sha256']!=sha(root/'protocol.json'):
        raise ValueError('Protocol changed after selection')
    jobs=[j for j in protocol['windows'] if j['split']=='test']
    wanted={(j['asset'],j['end']) for j in jobs};cache={}
    for path in (root/'cache').glob('*.npz'):
        with np.load(path,allow_pickle=False) as f:
            m=json.loads(str(f['metadata']));key=(m['asset'],m['end'])
            if m['samples']==SC and m['engine']['model']=='Kronos-mini' and key in wanted:
                if key in cache:raise ValueError('Ambiguous residual cache')
                if m['data_sha256']!=protocol['data_hashes'][m['asset']]:raise ValueError('Wrong residual data')
                cache[key]=f['paths']
    residual=[]
    for j in jobs:
        p=root/'data'/(j['asset']+'.csv')
        if sha(p)!=protocol['data_hashes'][j['asset']]:raise ValueError('Modified historical data')
        d=pd.read_csv(p);end=j['end'];last=float(d.close.iloc[end-1])
        raw={k:v/last-1 for k,v in aggregates(cache[(j['asset'],end)]).items()}
        residual.append(d.close.iloc[end:end+HL].to_numpy(float)/last-1-apply_spec(raw,frozen))
    residual=np.asarray(residual)
    summary=dict(candidate=selection['winner'],spec=frozen,promoted=test['promoted'],
                 status='held-out winner' if test['promoted'] else 'experimental; no verified advantage over the flat baseline',
                 selection_sha256=sha(root/'selection.json'),data_snapshot=json.loads((folder/'snapshot.json').read_text()),
                 generated_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),assets={},
                 interval_note='10th/90th percentiles of same-horizon held-out residuals, 18 date windows per asset; descriptive, not guaranteed 80% coverage',
                 sample_note='Separate raw model sample dispersion; not a calibrated probability of market moves',
                 xauusd='No valid two-year spot-gold H1 feed retrieved. GC futures and PAXG token are not XAU/USD; no substitute spot prediction.')
    engine=CachedEngine('mini',device,threads=2)
    summary['engine']=engine.metadata
    summary['engine_parity']=engine.parity()
    summary['sample_count']=SC
    summary['implementation_sha256']={name:sha(Path(__file__).parent/name) for name in ['engine.py','engine_cached.py','forecast.py']}
    for ai,asset in enumerate(['BTCUSDT','ETHUSDT']):
        d=pd.read_csv(folder/(asset+'_context.csv'));d['timestamp']=pd.to_datetime(d.timestamp,utc=True)
        source_meta=summary['data_snapshot']['assets'][asset]
        if sha(folder/(asset+'_context.csv'))!=source_meta['context_sha256'] or sha(folder/(asset+'_raw.json'))!=source_meta['raw_sha256']:
            raise ValueError('Latest snapshot modified after fetch')
        end=d.timestamp.iloc[-1]+pd.Timedelta(hours=1)
        y=pd.date_range(end,periods=HL,freq='h')
        if pd.Timestamp.now(tz='UTC')-end>pd.Timedelta(hours=1):raise ValueError('Forecast snapshot stale; refresh')
        last=float(d.close.iloc[-1]);paths=engine.samples(d,y,count=SC,seed=20261102+9000+ai,temperature=T)
        agg={k:v/last-1 for k,v in aggregates(paths).items()}
        adjusted=apply_spec(agg,frozen)
        mask=np.array([j['asset']==asset for j in jobs])
        lo,hi=np.quantile(residual[mask],[.1,.9],axis=0)
        if len(residual[mask])!=18:raise ValueError('Wrong residual sample')
        low,high=last*(1+adjusted+lo),last*(1+adjusted+hi)
        sq=np.quantile(paths[:,:,3],[.1,.5,.9],axis=0)
        if not np.isfinite(adjusted).all() or (1+adjusted<=0).any():raise ValueError('Invalid adjusted forecast')
        result=pd.DataFrame(dict(open_time_utc=y,close_time_utc=y+pd.Timedelta(hours=1),
            horizon_hours=np.arange(1,HL+1),forecast_close=last*(1+adjusted),raw_mean64=last*(1+agg['mean64']),
            flat_baseline=last,empirical_error_p10=low,empirical_error_p90=high,
            raw_sample_p10=sq[0],raw_sample_median=sq[1],raw_sample_p90=sq[2]))
        result.to_csv(folder/(asset+'_forecast.csv'),index=False)
        np.savez_compressed(folder/(asset+'_samples.npz'),paths=paths)
        points={}
        for h in [24,48,72,120]:
            r=result.iloc[h-1]
            points[str(h)]=dict(close_time_utc=str(r.close_time_utc),forecast=float(r.forecast_close),
                change_pct=float((r.forecast_close/last-1)*100),raw_mean64=float(r.raw_mean64),
                empirical_error_range=[float(r.empirical_error_p10),float(r.empirical_error_p90)])
        summary['assets'][asset]=dict(last_close=last,anchor_close_time_utc=str(end),points=points)
        print(asset,json.dumps(points['120']),flush=True)
    write_json(folder/'summary.json',summary)
    (root/'LATEST_FORECAST.txt').write_text(str(folder.resolve()),encoding='utf-8')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--fetch',action='store_true')
    p.add_argument('--folder',type=Path);p.add_argument('--device',default='cuda');args=p.parse_args()
    folder=fetch_latest(args.root) if args.fetch else args.folder
    if folder is None:raise ValueError('Use --fetch or --folder')
    forecast(args.root,folder,args.device)
