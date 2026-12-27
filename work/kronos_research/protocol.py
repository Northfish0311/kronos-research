"""Freeze windows BEFORE evaluating candidate forecasts; no silent exclusions."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from fetch_data import validate, sha

LB, HL, SC, T = 400, 120, 64, .7
SYMBOLS=['BTCUSDT','ETHUSDT']
def prepare(root):
    data=root/'data'; snap=json.loads((data/'snapshot.json').read_text())
    start,end=pd.Timestamp(snap['start_inclusive']),pd.Timestamp(snap['end_exclusive'])
    datasets={}
    for sym in snap['symbols']:
        d=pd.read_csv(data/(sym+'.csv')); d['timestamp']=pd.to_datetime(d.timestamp,utc=True)
        validate(d,start,end); datasets[sym]=d
    n=len(datasets['ETHUSDT'])
    # Last 90 days are untouched test; preceding 90 days select candidates.
    # All three assets use exactly the same dated test blocks.
    test_start=n-18*HL; val_start=test_start-18*HL
    cal=np.unique(np.linspace(LB,val_start-HL,24,dtype=int)).tolist()
    val=np.unique(np.linspace(val_start,test_start-HL,6,dtype=int)).tolist()
    test=list(range(test_start,n,HL))
    windows=[]
    for split,indices in [('calibration',cal),('validation',val),('test',test)]:
        for end_idx in indices:
            for sym in SYMBOLS:
                d=datasets[sym]
                windows.append(dict(id=f'{split}_{end_idx}_{sym}',asset=sym,split=split,end=end_idx,
                    context_start=str(d.timestamp.iloc[end_idx-LB]),anchor_open=str(d.timestamp.iloc[end_idx-1]),
                    issued_at=str(d.timestamp.iloc[end_idx]),target_end_exclusive=str(d.timestamp.iloc[end_idx+HL-1]+pd.Timedelta(hours=1))))
    comparison=[]
    for end_idx in test:
        for sym in ['BTCUSDT','ETHUSDT','PAXGUSDT']:
            comparison.append(dict(id=f'compare_{end_idx}_{sym}',asset=sym,end=end_idx,
                              issued_at=str(datasets[sym].timestamp.iloc[end_idx])))
    protocol=dict(version=1,lookback=LB,horizon=HL,sample_count=SC,temperature=T,top_p=.9,
        seed=20261102,window_counts_per_asset=dict(calibration=len(cal),validation=len(val),test=len(test)),
        data_start=str(start),data_end_exclusive=str(end),assets=SYMBOLS,
        data_hashes={sym:sha(data/(sym+'.csv')) for sym in snap['symbols']},
        amount='actual_quote_volume',windows=windows,comparison=comparison,
        objective='Mean per-window mean absolute percentage CLOSE error across 120 steps; percent units',
        selection='Fit on calibration; choose lowest mean validation MAPE with deterministic alphabetical tie break; freeze before test',
        candidates=['flat','raw_mean32','old_mean32_s065','raw_mean64','raw_median64','raw_trimmed64',
                    'scalar_mean32','scalar_mean64','scalar_median64','horizon_mean64','horizon_median64','affine_mean64'],
        calibration='shrink grid 0..1.2 by .05; 5 nonoverlapping 24-hour horizon bins; affine candidate adds one linear-in-time drift via weighted median. All fitted ONLY on calibration data',
        decision='Promote only if frozen winner beats old_mean32_s065 AND flat on test; otherwise report no verified edge. No second selection on test.',
        uncertainty='Paired date-block bootstrap (all assets grouped), descriptive 95% interval, not trading profitability',
        weights='Pretrained frozen; this is local calibration, not neural-network retraining',
        contamination='Historical data may overlap foundation-model pretraining; calibration/test split does not establish pretraining independence',
        comparison_note='54 recent windows; correct tokenizer per model, native max_context, SC=8, same per-window seeds and actual quote volume. PAXG is NOT XAU/USD.')
    dest=root/'protocol.json'
    text=json.dumps(protocol,indent=2,ensure_ascii=False)
    if dest.exists() and dest.read_text(encoding='utf-8')!=text:
        raise RuntimeError('Immutable protocol already exists with different content')
    dest.write_text(text,encoding='utf-8')
    print(json.dumps(dict(protocol_sha256=sha(dest),counts=protocol['window_counts_per_asset'],windows=len(windows),comparison=len(comparison))),flush=True)
    return protocol
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    prepare(p.parse_args().root)
