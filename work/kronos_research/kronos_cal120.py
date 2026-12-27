"""Reproducible mini H1/120h calibration with chronological, date-grouped splits.

The preregistered study compares 32/64 samples. Run --prepare, then --run.
Data fetching is a separate explicit stage. No import side effects or pickle.
"""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from engine import Engine, COLS, file_hash
from protocol import prepare, LB, HL, SC, T

GRID=np.round(np.arange(0,1.201,.05),2)
FRACTION=np.arange(1,HL+1)/HL

def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def losses(pred,true):
    p,t=np.asarray(pred,dtype=float),np.asarray(true,dtype=float)
    if p.shape!=t.shape or p.ndim!=2 or not np.isfinite(p).all() or (1+t<=0).any():
        raise ValueError('Malformed returns for metric')
    return np.mean(np.abs(p-t)/(1+t),axis=1)*100

def aggregates(paths):
    if paths.ndim!=3 or paths.shape!=(64,HL,6):
        raise ValueError('This study compares SC32/SC64 from exactly 64 paths; use a new candidate protocol for other sample counts')
    close=paths[:,:,3]
    return dict(mean32=close[:32].mean(axis=0),mean64=close.mean(axis=0),
                median64=np.median(close,axis=0),trimmed64=np.sort(close,axis=0)[6:-6].mean(axis=0))

def fit_scalar(p,t):
    return float(min(GRID,key=lambda s:float(losses(p*s,t).mean())))

def weighted_median(x,w):
    order=np.argsort(x.ravel()); a=x.ravel()[order]; weights=w.ravel()[order]
    return float(a[np.searchsorted(weights.cumsum(),weights.sum()/2)])

def fit_candidates(base,true):
    specs={
        'flat':dict(aggregate='mean32',scale=0.),
        'raw_mean32':dict(aggregate='mean32',scale=1.),
        'old_mean32_s065':dict(aggregate='mean32',scale=.65),
        'raw_mean64':dict(aggregate='mean64',scale=1.),
        'raw_median64':dict(aggregate='median64',scale=1.),
        'raw_trimmed64':dict(aggregate='trimmed64',scale=1.),
    }
    for agg in ['mean32','mean64','median64']:
        specs['scalar_'+agg]=dict(aggregate=agg,scale=fit_scalar(base[agg],true))
    for agg in ['mean64','median64']:
        scales=[fit_scalar(base[agg][:,i:i+24],true[:,i:i+24]) for i in range(0,HL,24)]
        specs['horizon_'+agg]=dict(aggregate=agg,scale=np.repeat(scales,24).tolist(),bins=scales)
    choices=[]
    for scale in GRID:
        residual=(true-scale*base['mean64'])/FRACTION
        weights=FRACTION/(1+true)
        drift=weighted_median(residual,weights)
        err=float(losses(base['mean64']*scale+drift*FRACTION,true).mean())
        choices.append((err,float(scale),drift))
    _,scale,drift=min(choices)
    specs['affine_mean64']=dict(aggregate='mean64',scale=scale,drift_at_120=drift)
    return specs

def apply_spec(base,spec):
    return base[spec['aggregate']]*np.asarray(spec['scale'])+spec.get('drift_at_120',0.)*FRACTION

def summarize(p,t):
    err=losses(p,t)
    return dict(windows=len(t),path_mape_pct=float(err.mean()),median_window_mape_pct=float(np.median(err)),
                endpoint_mape_pct=float(np.mean(np.abs(p[:,-1]-t[:,-1])/(1+t[:,-1]))*100),
                endpoint_mae_return_pp=float(np.mean(np.abs(p[:,-1]-t[:,-1]))*100),
                endpoint_signed_bias_pp=float(np.mean(p[:,-1]-t[:,-1]))*100,
                direction_hits=int(np.sum(np.sign(p[:,-1])==np.sign(t[:,-1]))),
                direction_accuracy_pct=float(np.mean(np.sign(p[:,-1])==np.sign(t[:,-1]))*100))

def bootstrap_delta(rows,a,b):
    # Resample dates, retaining both assets in each date-block.
    d=pd.DataFrame(rows); delta=d.groupby('issued_at')[[a,b]].mean()
    x=(delta[a]-delta[b]).to_numpy(); rng=np.random.default_rng(314159)
    draws=rng.choice(x,(10000,len(x)),replace=True).mean(axis=1)
    return dict(delta_pp=float(x.mean()),ci95_pp=np.quantile(draws,[.025,.975]).tolist(),
                date_blocks=len(x),interpretation='Negative means first method has lower error; descriptive paired date-block bootstrap')

class Experiment:
    def __init__(self,root,device='cuda',threads=2):
        self.root=Path(root); self.device=device; self.threads=threads
        self.protocol=json.loads((self.root/'protocol.json').read_text(encoding='utf-8'))
        expected=dict(sample_count=SC,lookback=LB,horizon=HL,temperature=T,top_p=.9)
        if any(self.protocol[k]!=v for k,v in expected.items()):
            raise ValueError('Runtime parameters differ from frozen protocol; use a NEW output run')
        if SC!=64:
            raise ValueError('This candidate set requires SC=64; create a new candidate protocol to change it')
        self.data={}
        for asset,digest in self.protocol['data_hashes'].items():
            path=self.root/'data'/(asset+'.csv')
            if file_hash(path)!=digest: raise ValueError(f'Data changed since protocol freeze: {asset}')
            d=pd.read_csv(path); d['timestamp']=pd.to_datetime(d.timestamp,utc=True); self.data[asset]=d
        self.engine=None

    def load(self,tag):
        if self.engine is None or self.engine.tag!=tag:
            if self.engine is not None:
                import torch
                del self.engine
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            self.engine=Engine(tag,self.device,self.threads)
            checks=[self.engine.parity()]
            if tag!='mini': checks.append(self.engine.parity(510,5))
            write_json(self.root/'checks'/(tag+'_engine.json'),dict(metadata=self.engine.metadata,parity=checks,
                implementation_sha256=file_hash(Path(__file__).parent/'engine.py')))
            print(f'{tag}: pinned weights and full-forward parity verified',flush=True)

    def predict(self,job,count=SC,tag='mini'):
        self.load(tag)
        d=self.data[job['asset']]; end=job['end']; x=d.iloc[end-LB:end].reset_index(drop=True)
        true=d.iloc[end:end+HL].reset_index(drop=True)
        if len(x)!=LB or len(true)!=HL: raise ValueError('Missing required window; cannot skip it')
        seed=int(hashlib.sha256((job['asset']+str(x.timestamp.iloc[-1])+str(self.protocol['seed'])).encode()).hexdigest()[:8],16)
        meta=dict(asset=job['asset'],end=end,seed=seed,samples=count,lookback=LB,horizon=HL,
                  temperature=T,top_p=.9,data_sha256=self.protocol['data_hashes'][job['asset']],
                  engine=self.engine.metadata,implementation=file_hash(Path(__file__).parent/'engine.py'))
        key=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:24]
        path=self.root/'cache'/(key+'.npz'); path.parent.mkdir(exist_ok=True)
        if path.exists():
            with np.load(path,allow_pickle=False) as f:
                if json.loads(str(f['metadata']))!=meta: raise ValueError('Cache metadata mismatch')
                paths=f['paths']
        else:
            paths=self.engine.samples(x,true.timestamp,count=count,seed=seed,temperature=T)
            np.savez_compressed(path,paths=paths,metadata=json.dumps(meta,sort_keys=True))
        if paths.shape!=(count,HL,6) or not np.isfinite(paths).all(): raise ValueError('Bad cached samples')
        return paths,float(x.close.iloc[-1]),true.close.to_numpy(float)

    def collect(self,split):
        jobs=[j for j in self.protocol['windows'] if j['split']==split]
        base={k:[] for k in ['mean32','mean64','median64','trimmed64']}; truth=[]; stats=[]
        t0=time.perf_counter()
        for i,j in enumerate(jobs):
            paths,last,y=self.predict(j)
            for name,p in aggregates(paths).items(): base[name].append(p/last-1)
            truth.append(y/last-1)
            invalid=((paths[:,:,1]<paths[:,:,[0,2,3]].max(axis=2))|
                     (paths[:,:,2]>paths[:,:,[0,1,3]].min(axis=2)))
            stats.append(dict(window=j['id'],ohlc_invalid=int(invalid.sum()),sample_bars=int(invalid.size)))
            print(f'{split} {i+1}/{len(jobs)} {j["asset"]} {j["issued_at"]} elapsed={time.perf_counter()-t0:.1f}s',flush=True)
        write_json(self.root/'checks'/(split+'_generated_ohlc.json'),stats)
        return {k:np.asarray(v) for k,v in base.items()},np.asarray(truth),jobs

    def calibrate(self):
        if (self.root/'selection.json').exists():
            print('Frozen selection exists; not re-tuning',flush=True); return
        base,true,jobs=self.collect('calibration'); specs=fit_candidates(base,true)
        if sorted(specs)!=sorted(self.protocol['candidates']): raise ValueError('Candidate set differs from preregistered protocol')
        val,truth,_=self.collect('validation')
        table={name:dict(calibration=summarize(apply_spec(base,spec),true),validation=summarize(apply_spec(val,spec),truth)) for name,spec in specs.items()}
        winner=min(table,key=lambda name:(table[name]['validation']['path_mape_pct'],name))
        selection=dict(winner=winner,spec=specs[winner],specs=specs,metrics=table,
                       frozen_before_test=True,protocol_sha256=file_hash(self.root/'protocol.json'),
                       fitted_on='calibration only; validation used once to select candidate')
        write_json(self.root/'selection.json',selection)
        print('FROZEN SELECTION '+json.dumps(dict(winner=winner,spec=specs[winner],validation_mape=table[winner]['validation']['path_mape_pct'])),flush=True)

    def test(self):
        if (self.root/'test_results.json').exists():
            print('Test already evaluated; retaining result',flush=True); return
        selection=json.loads((self.root/'selection.json').read_text(encoding='utf-8'))
        base,true,jobs=self.collect('test')
        names=['flat','raw_mean32','raw_mean64','old_mean32_s065']
        preds={name:apply_spec(base,selection['specs'][name]) for name in names}
        preds['frozen_candidate']=apply_spec(base,selection['spec'])
        rows=[]
        for i,j in enumerate(jobs):
            rows.append(dict(asset=j['asset'],issued_at=j['issued_at'],window=j['id'],
                             **{name:float(losses(p[i:i+1],true[i:i+1])[0]) for name,p in preds.items()}))
        overall={name:summarize(p,true) for name,p in preds.items()}
        per_asset={}
        for asset in self.protocol['assets']:
            mask=np.array([j['asset']==asset for j in jobs])
            per_asset[asset]={name:summarize(p[mask],true[mask]) for name,p in preds.items()}
        delta={b:bootstrap_delta(rows,'frozen_candidate',b) for b in ['flat','old_mean32_s065','raw_mean32']}
        promote=all(overall['frozen_candidate']['path_mape_pct']<overall[b]['path_mape_pct'] for b in ['flat','old_mean32_s065'])
        result=dict(winner=selection['winner'],selection_sha256=file_hash(self.root/'selection.json'),
                    overall=overall,per_asset=per_asset,paired_date_bootstrap=delta,promoted=promote,
                    improvement_vs_old_pct=100*(1-overall['frozen_candidate']['path_mape_pct']/overall['old_mean32_s065']['path_mape_pct']),
                    rule='No alternate candidate chosen based on test; rejected candidate still reported transparently',
                    generalization_note='Local held-out calibration test, not proof that pretrained model has never seen these historical markets')
        write_json(self.root/'test_results.json',result)
        pd.DataFrame(rows).to_csv(self.root/'test_windows.csv',index=False)
        print('TEST RESULTS '+json.dumps(result),flush=True)

    def compare(self):
        jobs=self.protocol['comparison']; rows=[]
        for tag in ['mini','small','base']:
            t0=time.perf_counter(); pred=[]; true=[]; modelrows=[]
            for i,j in enumerate(jobs):
                paths,last,y=self.predict(j,count=8,tag=tag)
                p=paths[:,:,3].mean(axis=0)/last-1; tr=y/last-1
                pred.append(p); true.append(tr)
                modelrows.append(dict(model=tag,asset=j['asset'],issued_at=j['issued_at'],
                                      mape_pct=float(losses(p[None],tr[None])[0])))
                print(f'comparison {tag} {i+1}/{len(jobs)} elapsed={time.perf_counter()-t0:.1f}s',flush=True)
            p,t=np.asarray(pred),np.asarray(true)
            result=dict(model=tag,metrics=summarize(p,t),per_asset={},seconds=time.perf_counter()-t0,
                        flat_baseline=summarize(np.zeros_like(t),t),sample_count=8)
            for asset in ['BTCUSDT','ETHUSDT','PAXGUSDT']:
                mask=np.array([j['asset']==asset for j in jobs])
                result['per_asset'][asset]=dict(raw=summarize(p[mask],t[mask]),flat=summarize(np.zeros_like(t[mask]),t[mask]))
            write_json(self.root/'comparison'/(tag+'.json'),result)
            rows.extend(modelrows)
        pd.DataFrame(rows).to_csv(self.root/'comparison_windows.csv',index=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true')
    p.add_argument('--compare',action='store_true');p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    if args.prepare: prepare(args.root)
    if args.run or args.compare:
        e=Experiment(args.root,args.device,args.threads)
        if args.run: e.calibrate();e.test()
        if args.compare:e.compare()
if __name__=='__main__': main()
