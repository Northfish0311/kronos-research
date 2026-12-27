"""Run the existing forecast with actual CUDA and nvidia-smi runtime evidence."""
from __future__ import annotations
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import threading
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--replay-folder', type=Path,
                        help='Repeat the saved BTC samples to verify GPU telemetry without changing the forecast')
    args = parser.parse_args()
    root = args.root.resolve()
    started = dt.datetime.now(dt.timezone.utc)
    evidence = root / 'runtime' / started.strftime('%Y%m%dT%H%M%SZ')
    evidence.mkdir(parents=True, exist_ok=False)
    record = dict(started_at_utc=started.isoformat(), pid=os.getpid(),
                  python=sys.executable, command='replay saved BTC samples' if args.replay_folder else 'forecast.py --fetch --device cuda',
                  success=False, observations=[])
    stop = threading.Event()

    def monitor():
        with (evidence / 'gpu_samples.jsonl').open('w', encoding='utf-8') as log:
            while not stop.is_set():
                sample = dict(at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
                for key, query in [('gpu', '--query-gpu=name,memory.used,utilization.gpu'),
                                   ('compute_apps', '--query-compute-apps=pid,process_name,used_gpu_memory')]:
                    try:
                        result = subprocess.run(['nvidia-smi', query, '--format=csv,noheader,nounits'],
                                                capture_output=True, text=True, timeout=5,
                                                encoding='mbcs' if os.name == 'nt' else 'utf-8', errors='replace')
                        sample[key] = result.stdout.strip().splitlines()
                        if result.returncode:
                            sample[key + '_error'] = result.stderr.strip()
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        sample[key + '_error'] = str(exc)
                record['observations'].append(sample)
                log.write(json.dumps(sample, ensure_ascii=False) + '\n')
                log.flush()
                stop.wait(.5)

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    began = time.perf_counter()
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; GPU run requested')
        torch.cuda.reset_peak_memory_stats()
        record.update(torch=torch.__version__, cuda_version=torch.version.cuda,
                      gpu_name=torch.cuda.get_device_name(0))
        if args.replay_folder:
            import numpy as np
            import pandas as pd
            from engine_cached import CachedEngine
            from fetch_data import sha
            from protocol import SC, HL, T
            folder = args.replay_folder.resolve()
            previous = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
            context = folder / 'BTCUSDT_context.csv'
            if sha(context) != previous['data_snapshot']['assets']['BTCUSDT']['context_sha256']:
                raise ValueError('Saved context changed')
            for name, digest in previous['implementation_sha256'].items():
                if sha(Path(__file__).parent / name) != digest:
                    raise ValueError('Forecast implementation changed: ' + name)
            d = pd.read_csv(context)
            d['timestamp'] = pd.to_datetime(d.timestamp, utc=True)
            y = pd.date_range(d.timestamp.iloc[-1] + pd.Timedelta(hours=1), periods=HL, freq='h')
            engine = CachedEngine('mini', 'cuda', threads=2)
            record['actual_model_parameter_device'] = str(next(engine.model.parameters()).device)
            record['actual_tokenizer_parameter_device'] = str(next(engine.tokenizer.parameters()).device)
            record['engine_parity'] = engine.parity()
            paths = engine.samples(d, y, count=SC, seed=20261102+9000, temperature=T)
            with np.load(folder / 'BTCUSDT_samples.npz', allow_pickle=False) as saved:
                equal = np.array_equal(paths, saved['paths'])
                record['replay_max_abs_difference'] = float(np.max(np.abs(paths - saved['paths'])))
            record['replay_matches_saved_forecast_exactly'] = bool(equal)
            if not equal:
                raise ValueError('GPU replay differs from the saved forecast')
            record['replay_asset'] = 'BTCUSDT'
            record['replay_sample_count'] = SC
            record['replay_forecast_folder'] = str(folder)
        else:
            sys.argv = ['forecast.py', '--root', str(root), '--fetch', '--device', 'cuda']
            runpy.run_path(str(Path(__file__).with_name('forecast.py')), run_name='__main__')
        torch.cuda.synchronize()
        record['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        record['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        if record['cuda_peak_allocated_bytes'] <= 0:
            raise RuntimeError('Forecast finished without any recorded CUDA allocation')
        if not args.replay_folder:
            record['forecast_folder'] = (root / 'LATEST_FORECAST.txt').read_text(encoding='utf-8')
        record['success'] = True
    except BaseException as exc:
        record['error'] = type(exc).__name__ + ': ' + str(exc)
        raise
    finally:
        stop.set()
        worker.join(timeout=12)
        record['finished_at_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
        record['elapsed_seconds'] = time.perf_counter() - began
        observations = record.pop('observations')
        record['nvidia_samples'] = len(observations)
        record['own_pid_observed_on_gpu'] = any(
            line.split(',')[0].strip() == str(record['pid'])
            for sample in observations for line in sample.get('compute_apps', []))
        record['nvidia_max_memory_used_mib'] = max(
            (int(line.rsplit(',', 2)[1].strip()) for sample in observations
             for line in sample.get('gpu', []) if line.rsplit(',', 2)[1].strip().isdigit()), default=0)
        record['nvidia_max_utilization_pct'] = max(
            (int(line.rsplit(',', 1)[1].strip()) for sample in observations
             for line in sample.get('gpu', []) if line.rsplit(',', 1)[1].strip().isdigit()), default=0)
        (evidence / 'summary.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        print('GPU_RUNTIME_EVIDENCE', str(evidence), json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
