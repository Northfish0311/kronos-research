"""54 dated windows with correct model/tokenizer pairings and extra KV caching.

Reads earlier compatible SC8 caches by full metadata, never just their length.
Every new cache records BOTH inference implementation hashes and parity checks.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from engine import PINS,file_hash
from engine_cached import CachedEngine
from kronos_cal120 import write_json,summarize,losses,LB,HL,T

def main(root,device='cuda'):
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'));jobs=protocol['comparison']
    data={}
    for asset,digest in protocol['data_hashes'].items():
        path=root/'data'/(asset+'.csv')
        if file_hash(path)!=digest:raise ValueError('Changed data')
        d=pd.read_csv(path);d['timestamp']=pd.to_datetime(d.timestamp,utc=True);data[asset]=d
    cache={}
    for path in (root/'cache').glob('*.npz'):
        try:
            with np.load(path,allow_pickle=False) as f:
                meta=json.loads(str(f['metadata']))
                if meta['samples']==8:
                    assert f['paths'].shape==(8,HL,6)
                    key=(meta['asset'],meta['end'],meta['engine']['model'])
                    if key in cache:raise ValueError('Ambiguous cache')
                    cache[key]=(path,meta)
        except (EOFError,OSError,ValueError):
            # An interrupted write must not masquerade as a valid forecast.
            raise RuntimeError(f'Invalid or ambiguous cache needs inspection: {path}')
    allrows=[]
    for tag in ['mini','small','base']:
        e=CachedEngine(tag,device,threads=2)
        parity=[e.parity()]
        if tag!='mini':parity.append(e.parity(510,5))
        variant=dict(core_sha256=file_hash(Path(__file__).parent/'engine.py'),
                     cross_cache_sha256=file_hash(Path(__file__).parent/'engine_cached.py'))
        write_json(root/'checks'/(tag+'_comparison_engine.json'),dict(metadata=e.metadata,parity=parity,implementation=variant))
        ps,ts,used=[],[],[];t0=time.perf_counter()
        for i,j in enumerate(jobs):
            d=data[j['asset']];end=j['end'];x=d.iloc[end-LB:end].reset_index(drop=True);y=d.iloc[end:end+HL]
            if len(x)!=LB or len(y)!=HL:raise ValueError('Window unavailable; cannot skip')
            seed=int(hashlib.sha256((j['asset']+str(x.timestamp.iloc[-1])+str(protocol['seed'])).encode()).hexdigest()[:8],16)
            key=(j['asset'],end,'Kronos-'+tag)
            if key in cache:
                path,meta=cache[key]
                expected=dict(seed=seed,lookback=LB,horizon=HL,temperature=T,top_p=.9,data_sha256=protocol['data_hashes'][j['asset']])
                if any(meta[k]!=v for k,v in expected.items()):raise ValueError('Stale cache parameters')
                if any(meta['engine'][k]!=e.metadata[k] for k in ['model','revision','tokenizer','tokenizer_revision','max_context','device']):raise ValueError('Wrong checkpoint pairing in cache')
                if meta['implementation']!=variant['core_sha256']:raise ValueError('Unrecognized core implementation')
                with np.load(path,allow_pickle=False) as f:paths=f['paths']
            else:
                meta=dict(asset=j['asset'],end=end,seed=seed,samples=8,lookback=LB,horizon=HL,temperature=T,top_p=.9,
                          data_sha256=protocol['data_hashes'][j['asset']],engine=e.metadata,implementation=variant['core_sha256'],
                          cross_cache_implementation=variant['cross_cache_sha256'])
                code=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:24]
                path=root/'cache'/(code+'.npz')
                paths=e.samples(x,y.timestamp,count=8,seed=seed,temperature=T,decode_batch=2)
                np.savez_compressed(path,paths=paths,metadata=json.dumps(meta,sort_keys=True))
            last=float(x.close.iloc[-1]);p=paths[:,:,3].mean(0)/last-1;t=y.close.to_numpy(float)/last-1
            ps.append(p);ts.append(t);used.append(dict(window=j['id'],file=path.name,sha256=file_hash(path)))
            allrows.append(dict(model=tag,asset=j['asset'],issued_at=j['issued_at'],mape_pct=float(losses(p[None],t[None])[0])))
            print(f'{tag} {i+1}/54 elapsed={time.perf_counter()-t0:.1f}s',flush=True)
        p,t=np.asarray(ps),np.asarray(ts)
        result=dict(model=tag,metrics=summarize(p,t),flat_baseline=summarize(np.zeros_like(t),t),
                    sample_count=8,seconds=time.perf_counter()-t0,per_asset={},cache_manifest=used)
        for asset in ['BTCUSDT','ETHUSDT','PAXGUSDT']:
            mask=np.array([j['asset']==asset for j in jobs])
            result['per_asset'][asset]=dict(raw=summarize(p[mask],t[mask]),flat=summarize(np.zeros_like(t[mask]),t[mask]))
        write_json(root/'comparison'/(tag+'.json'),result)
        print('COMPLETED '+tag+' '+json.dumps(result['metrics']),flush=True)
        del e;torch.cuda.empty_cache()
    pd.DataFrame(allrows).to_csv(root/'comparison_windows.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--device',default='cuda')
    a=p.parse_args();main(a.root,a.device)
