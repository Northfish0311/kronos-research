"""Raw base/mini comparison on one immutable snapshot; equal batched sampling.

This is a new, timestamped model comparison, not a revision of published
forecasts. Mini's fitted shrinkage is not applied to either model here.
"""
from __future__ import annotations
import argparse
import datetime as dt
import gc
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from engine import file_hash
from engine_cached import CachedEngine


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def main(folder):
    folder = folder.resolve()
    source = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    verified = json.loads((folder/'verification.json').read_text(encoding='utf-8'))
    if not verified['passed'] or verified['summary_sha256'] != file_hash(folder/'summary.json'):
        raise ValueError('Source snapshot verification is missing or stale')
    out = folder/'base_vs_mini_sc64'
    out.mkdir(exist_ok=False)
    assets = ['BTCUSDT','ETHUSDT']
    total, batch, horizon = 64, 8, 120
    plan = dict(created_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                snapshot=str(folder), snapshot_summary_sha256=file_hash(folder/'summary.json'),
                context_hashes={a:source['data_snapshot']['assets'][a]['context_sha256'] for a in assets},
                models=['base','mini'], lookback=400, horizon=horizon, samples=total,
                sampling_batch=batch, decoder_batch=2, temperature=.7, top_p=.9,
                seeds={a:[20261111+ai*1000+i for i in range(total//batch)] for ai,a in enumerate(assets)},
                shrink=1.0, device='cuda',
                implementation_sha256={n:file_hash(Path(__file__).parent/n) for n in ['engine.py','engine_cached.py','compare_forward_models.py']},
                note='Same closed input and paired batch seeds, native tokenizer/context per model. New mini sampling differs from earlier unbatched SC64. No retraining or calibrated base claim.')
    write(out/'plan.json', plan)
    frames = {}
    anchor = pd.Timestamp(source['data_snapshot']['issued_after_utc'])
    for asset in assets:
        path = folder/(asset+'_context.csv')
        if file_hash(path) != plan['context_hashes'][asset]:
            raise ValueError('Source context changed')
        frame = pd.read_csv(path)
        frame['timestamp'] = pd.to_datetime(frame.timestamp, utc=True)
        if not pd.DatetimeIndex(frame.timestamp).equals(pd.date_range(anchor-pd.Timedelta(hours=400),anchor,freq='h',inclusive='left')):
            raise ValueError('Context is not exactly 400 closed hourly bars')
        frames[asset] = frame
    y = pd.date_range(anchor, periods=horizon, freq='h')
    result = dict(plan=plan, anchor_utc=str(anchor), anchor_beijing=str(anchor.tz_convert('Asia/Shanghai')),
                  end_beijing=str((anchor+pd.Timedelta(hours=horizon)).tz_convert('Asia/Shanghai')),
                  inference_started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(), pid=os.getpid(),
                  gpu=torch.cuda.get_device_name(0), torch=torch.__version__, models={})
    started = time.perf_counter()
    for tag in plan['models']:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        engine = CachedEngine(tag, 'cuda', threads=2)
        entry = dict(engine=engine.metadata, actual_parameter_device=str(next(engine.model.parameters()).device),
                     parity=[engine.parity()], assets={})
        if tag == 'base':
            entry['parity'].append(engine.parity(510,5))
        print(tag, 'loaded', json.dumps(entry['parity']), flush=True)
        for asset in assets:
            chunks = []
            for bi, seed in enumerate(plan['seeds'][asset]):
                t0 = time.perf_counter()
                paths = engine.samples(frames[asset], y, count=batch, seed=seed, temperature=.7, top_p=.9, decode_batch=2)
                if (paths[:,:,3] <= 0).any():
                    raise ValueError('Nonpositive generated close')
                metadata = dict(model=tag,asset=asset,seed=seed,batch_index=bi,engine=engine.metadata,
                                plan_sha256=file_hash(out/'plan.json'))
                np.savez_compressed(out/f'{tag}_{asset}_batch{bi}.npz', paths=paths,
                                    metadata=json.dumps(metadata, sort_keys=True))
                chunks.append(paths)
                print(f'{tag} {asset} {bi+1}/8 batches complete, {time.perf_counter()-t0:.1f}s, total {time.perf_counter()-started:.1f}s', flush=True)
            paths = np.concatenate(chunks)
            if paths.shape != (total,horizon,6) or not np.isfinite(paths).all():
                raise ValueError('Incomplete sampling')
            close = paths[:,:,3].astype(float)
            last = float(frames[asset].close.iloc[-1])
            raw = close.mean(axis=0)
            q10,median,q90 = np.quantile(close,[.1,.5,.9],axis=0)
            pd.DataFrame(dict(close_time_utc=y+pd.Timedelta(hours=1), horizon_hours=np.arange(1,121),
                              raw_mean_close=raw, flat_baseline=last, raw_sample_p10=q10,
                              raw_sample_median=median, raw_sample_p90=q90)).to_csv(out/f'{tag}_{asset}_forecast.csv',index=False)
            invalid=(paths[:,:,1] < paths[:,:,[0,2,3]].max(axis=2)) | (paths[:,:,2] > paths[:,:,[0,1,3]].min(axis=2))
            entry['assets'][asset] = dict(anchor_price=last, samples=total,
                generated_ohlc_invalid_bars=int(invalid.sum()), generated_bars=int(invalid.size),
                points={str(h):dict(raw_mean=float(raw[h-1]),change_pct=float((raw[h-1]/last-1)*100),
                    median=float(median[h-1]),positive_samples=int((close[:,h-1]>last).sum())) for h in [24,72,120]},
                note='Raw close sample statistics; positive sample counts are not calibrated market probabilities.')
            print(tag,asset,json.dumps(entry['assets'][asset]['points']['120']),flush=True)
        torch.cuda.synchronize()
        entry['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        result['models'][tag] = entry
        write(out/(tag+'_summary.json'),entry)
        del engine
        gc.collect()
        torch.cuda.empty_cache()
    result['completed_at_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    result['elapsed_seconds'] = time.perf_counter()-started
    write(out/'summary.json',result)
    print('COMPLETED',out,'elapsed',result['elapsed_seconds'],flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    main(p.parse_args().folder)
