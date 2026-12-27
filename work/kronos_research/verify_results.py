"""Independent arithmetic/checkpoint audit; does not import inference or scorer."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(root):
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    selection=json.loads((root/'selection.json').read_text(encoding='utf-8'))
    result=json.loads((root/'test_results.json').read_text(encoding='utf-8'))
    assert selection['protocol_sha256']==digest(root/'protocol.json')
    assert result['selection_sha256']==digest(root/'selection.json')
    assert selection['winner']==min(selection['metrics'],key=lambda n:(selection['metrics'][n]['validation']['path_mape_pct'],n))
    data={}
    for asset,sha in protocol['data_hashes'].items():
        path=root/'data'/(asset+'.csv');assert digest(path)==sha
        d=pd.read_csv(path)
        expected_rows=int((pd.Timestamp(protocol['data_end_exclusive'])-pd.Timestamp(protocol['data_start']))/pd.Timedelta(hours=1))
        assert len(d)==expected_rows
        t=pd.to_datetime(d.timestamp,utc=True)
        assert (t.diff().dropna()==pd.Timedelta(hours=1)).all()
        assert str(t.iloc[0])==protocol['data_start']
        assert str(t.iloc[-1]+pd.Timedelta(hours=1))==protocol['data_end_exclusive']
        data[asset]=d
    cache={}
    for path in (root/'cache').glob('*.npz'):
        with np.load(path,allow_pickle=False) as f:
            m=json.loads(str(f['metadata']));z=f['paths']
            assert z.shape==(m['samples'],120,6) and np.isfinite(z).all()
            key=(m['asset'],m['end'],m['engine']['model'],m['samples'])
            assert key not in cache,'Ambiguous duplicate cache entries'
            cache[key]=(z,path)
    rows=[];max_diff=0.; specs=selection['spec']
    for j in protocol['windows']:
        if j['split']!='test':continue
        d=data[j['asset']];i=j['end'];last=float(d.close.iloc[i-1]);true=d.close.iloc[i:i+120].to_numpy(float)
        z,path=cache[(j['asset'],i,'Kronos-mini',64)]
        assert path.stat().st_mtime>=(root/'selection.json').stat().st_mtime,'Test sampled before selection freeze'
        c=z[:,:,3].astype(float)
        candidates=dict(mean32=c[:32].mean(0),mean64=c.mean(0),median64=np.median(c,axis=0),trimmed64=np.sort(c,axis=0)[6:-6].mean(0))
        selected=last+(candidates[specs['aggregate']]-last)*np.array(specs['scale'])+last*specs.get('drift_at_120',0)*np.arange(1,121)/120
        predictions=dict(flat=np.full(120,last),raw_mean32=candidates['mean32'],raw_mean64=candidates['mean64'],
                         old_mean32_s065=last+.65*(candidates['mean32']-last),frozen_candidate=selected)
        row=dict(asset=j['asset'],issued_at=j['issued_at'])
        for name,p in predictions.items():row[name]=float((np.abs(p-true)/true).mean()*100)
        rows.append(row)
    df=pd.DataFrame(rows)
    assert len(df)==36 and df.issued_at.nunique()==18
    for name in predictions:
        reported=result['overall'][name]['path_mape_pct'];actual=float(df[name].mean())
        diff=abs(reported-actual);max_diff=max(max_diff,diff)
        assert diff<2e-5,(name,reported,actual)
    compare={}
    for tag in ['mini','small','base']:
        path=root/'comparison'/(tag+'.json')
        if not path.exists():continue
        table=json.loads(path.read_text());errors=[];flat=[]
        for j in protocol['comparison']:
            d=data[j['asset']];i=j['end'];last=float(d.close.iloc[i-1]);truth=d.close.iloc[i:i+120].to_numpy(float)
            z,_=cache[(j['asset'],i,'Kronos-'+tag,8)]
            pred=z[:,:,3].astype(float).mean(0)
            errors.append(float((np.abs(pred-truth)/truth).mean()*100))
            flat.append(float((np.abs(last-truth)/truth).mean()*100))
        assert abs(np.mean(errors)-table['metrics']['path_mape_pct'])<2e-5
        assert abs(np.mean(flat)-table['flat_baseline']['path_mape_pct'])<2e-5
        compare[tag]=dict(windows=len(errors),raw_mape_pct=float(np.mean(errors)),flat_mape_pct=float(np.mean(flat)))
    out=dict(passed=True,data_rows_per_asset=expected_rows,test_windows=36,test_date_groups=18,
             max_independent_mape_difference_pp=max_diff,comparison=compare,
             checks=['immutable data hashes','continuous exact two-year grid','valid cache shapes','selection based on validation only',
                     'test cache timestamps after selection freeze','independent price-space test MAPE','raw model comparison MAPE'])
    (root/'verification.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
