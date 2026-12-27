"""Explore a regularized return calibrator using existing frozen Kronos samples.

All transformations are fitted on the calibration split. Validation chooses one
candidate. Previously inspected test data are reported as retrospective only.
No foundation weights or published forecasts are modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from kronos_cal120 import apply_spec, losses, summarize


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def features(frame, raw):
    """All features use only the 400 observed bars and generated close returns."""
    c=frame.close.to_numpy(float)
    h=np.arange(1,121,dtype=float)
    horizon=np.sqrt(h/120)
    # 120-hour momentum estimates scaled by sqrt(time), in return units.
    mom=[(c[-1]/c[-1-n]-1)*np.sqrt(120/n) for n in [24,72,168]]
    vol=float(np.std(np.diff(np.log(c[-169:])))*np.sqrt(120))
    return np.column_stack([horizon,raw,*[horizon*v for v in mom],horizon*vol])


def fit_ridge(x,y,penalty,columns):
    a=x[:,columns]
    # RMS scaling learned only from calibration, with a floor for constant columns.
    scale=np.maximum(np.sqrt(np.mean(a*a,axis=0)),1e-8)
    z=a/scale
    coef=np.linalg.solve(z.T@z/len(z)+penalty*np.eye(len(columns)),z.T@y/len(z))
    return dict(columns=columns,scale=scale.tolist(),coef=coef.tolist(),penalty=penalty)


def predict(spec,x):
    return (x[:,spec['columns']]/np.asarray(spec['scale']))@np.asarray(spec['coef'])


def main(root,out,forward):
    root=root.resolve();out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    protocol=read(root/'protocol.json');old=read(root/'selection.json')['spec']
    data={}
    for asset,digest in protocol['data_hashes'].items():
        path=root/'data'/(asset+'.csv')
        if sha(path)!=digest:raise ValueError('Historical data changed')
        data[asset]=pd.read_csv(path)
    cache={}
    for path in (root/'cache').glob('*.npz'):
        with np.load(path,allow_pickle=False) as f:
            m=json.loads(str(f['metadata']))
            if m.get('samples')!=64 or m['engine']['model']!='Kronos-mini':continue
            key=(m['asset'],m['end'])
            if key in cache:raise ValueError('Duplicate cached prediction')
            if m['data_sha256']!=protocol['data_hashes'][m['asset']]:raise ValueError('Cache data mismatch')
            cache[key]=(f['paths'][:,:,3].astype(float),path.name,sha(path))
    sets={}
    for split in ['calibration','validation','test']:
        rows=[]
        for job in (j for j in protocol['windows'] if j['split']==split):
            d=data[job['asset']];i=job['end'];p,name,digest=cache[(job['asset'],i)]
            if p.shape!=(64,120) or not np.isfinite(p).all():raise ValueError('Invalid samples')
            context=d.iloc[i-400:i];last=float(context.close.iloc[-1])
            raw=p.mean(axis=0)/last-1
            true=d.close.iloc[i:i+120].to_numpy(float)/last-1
            if len(true)!=120:raise ValueError('Missing target')
            rows.append(dict(job=job,x=features(context,raw),raw=raw,true=true,cache=name,sha256=digest))
        sets[split]=rows
    # Verify no target overlaps the following split, including across assets.
    for a,b in [('calibration','validation'),('validation','test')]:
        if max(pd.Timestamp(r['job']['target_end_exclusive']) for r in sets[a])>min(pd.Timestamp(r['job']['issued_at']) for r in sets[b]):
            raise ValueError('Split targets overlap')
    x=np.concatenate([r['x'] for r in sets['calibration']]);y=np.concatenate([r['true'] for r in sets['calibration']])
    specs={}
    # Small fixed grid, chosen before validation scoring.
    for name,cols in [('raw_affine',[0,1]),('momentum',[0,1,2,3,4]),('momentum_vol',[0,1,2,3,4,5])]:
        for penalty in [.01,.1,1.,10.]:
            specs[f'{name}_ridge_{penalty}']=fit_ridge(x,y,penalty,cols)
    def predictions(rows,spec):return np.array([predict(spec,r['x']) for r in rows])
    def truth(rows):return np.array([r['true'] for r in rows])
    val=sets['validation'];vt=truth(val)
    val_scores={name:float(losses(predictions(val,spec),vt).mean()) for name,spec in specs.items()}
    winner=min(val_scores,key=lambda name:(val_scores[name],name))
    frozen=dict(winner=winner,spec=specs[winner],validation_scores=val_scores,
                protocol_sha256=sha(root/'protocol.json'),implementation_sha256=sha(Path(__file__)),
                note='Exploratory revision. Original test metrics were previously inspected; test is retrospective.')
    write(out/'selection.json',frozen)
    report={};flat_rows=[]
    for split,rows in sets.items():
        t=truth(rows);raw=np.array([r['raw'] for r in rows])
        preds=dict(flat=np.zeros_like(t),raw=raw,old=np.array([apply_spec({'mean64':r['raw']},old) for r in rows]),
                   optimized=predictions(rows,specs[winner]))
        report[split]={name:summarize(p,t) for name,p in preds.items()}
        for i,r in enumerate(rows):
            flat_rows.append(dict(split=split,asset=r['job']['asset'],issued_at=r['job']['issued_at'],
                cache=r['cache'],cache_sha256=r['sha256'],**{name:float(losses(p[i:i+1],t[i:i+1])[0]) for name,p in preds.items()}))
    pd.DataFrame(flat_rows).to_csv(out/'window_metrics.csv',index=False)
    # Date grouped paired bootstrap, descriptive given the inspected test.
    table=pd.DataFrame(flat_rows);test=table[table.split=='test'];groups=test.groupby('issued_at')[['optimized','flat','old']].mean()
    rng=np.random.default_rng(314159);uncertainty={}
    for baseline in ['flat','old']:
        delta=(groups.optimized-groups[baseline]).to_numpy()
        draws=rng.choice(delta,(10000,len(delta)),replace=True).mean(1)
        uncertainty[baseline]=dict(delta_pp=float(delta.mean()),ci95_pp=np.quantile(draws,[.025,.975]).tolist())
    latest=read(forward/'summary.json');check=read(forward/'verification.json')
    if not check['passed'] or check['summary_sha256']!=sha(forward/'summary.json'):raise ValueError('Forward verification stale')
    projections={}
    for asset in ['BTCUSDT','ETHUSDT']:
        context=forward/(asset+'_context.csv');meta=latest['data_snapshot']['assets'][asset]
        if sha(context)!=meta['context_sha256']:raise ValueError('Forward context changed')
        d=pd.read_csv(context)
        with np.load(forward/(asset+'_samples.npz'),allow_pickle=False) as f:pool=f['paths'][:,:,3].astype(float)
        last=float(d.close.iloc[-1]);raw=pool.mean(0)/last-1
        adjusted=predict(specs[winner],features(d,raw));price=last*(1+adjusted)
        pd.DataFrame(dict(horizon_hours=np.arange(1,121),raw_close=last*(1+raw),optimized_close=price)).to_csv(out/(asset+'_experimental.csv'),index=False)
        projections[asset]=dict(anchor=last,raw120=float(last*(1+raw[-1])),optimized120=float(price[-1]),
                                change_pct=float(adjusted[-1]*100),context_sha256=sha(context))
    result=dict(winner=winner,metrics=report,paired_test_bootstrap=uncertainty,
                forward_anchor=latest['data_snapshot']['issued_after_utc'],projections=projections,
                limitations=['Previously inspected test is retrospective','Frozen pretrained weights; calibration only',
                             'No independent future validation or profit claim','Forward uses 400 H1 bars and 64 samples'],
                selection_sha256=sha(out/'selection.json'))
    write(out/'results.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--forward',type=Path,required=True);a=p.parse_args();main(a.root,a.out,a.forward.resolve())
