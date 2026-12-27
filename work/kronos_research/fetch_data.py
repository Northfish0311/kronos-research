"""Immutable, two-calendar-year, CLOSED Binance spot H1 snapshots."""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

HOST = 'https://data-api.binance.vision'
HOUR = 3_600_000
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def get(session, path, params=None):
    for attempt in range(3):
        try:
            r = session.get(HOST + path, params=params, timeout=(10, 35))
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == 2: raise
            time.sleep(attempt + 1)

def validate(df, start, cutoff):
    expected = pd.date_range(start, cutoff, freq='h', inclusive='left')
    stamps = pd.DatetimeIndex(pd.to_datetime(df.timestamp, utc=True))
    if not stamps.equals(expected):
        raise ValueError(f'Not an exact continuous two-year grid: {len(stamps)} vs {len(expected)}')
    cols = ['open','high','low','close','volume','amount']
    a = df[cols].to_numpy(float)
    if not np.isfinite(a).all(): raise ValueError('Nonfinite data')
    if (a[:,:4] <= 0).any() or (a[:,4:] < 0).any(): raise ValueError('Invalid price/volume')
    if ((df.high < df[['open','close','low']].max(axis=1)) |
        (df.low > df[['open','close','high']].min(axis=1))).any():
        raise ValueError('Invalid OHLC order')
    if not ((df.close_time_ms < int(cutoff.timestamp()*1000)) &
            (df.close_time_ms == stamps.asi8 // 1_000_000 + HOUR - 1)).all():
        raise ValueError('Unclosed or malformed bar')

def fetch_asset(symbol, out, start, cutoff):
    s = requests.Session(); s.trust_env = False
    rawdir = out / 'raw' / symbol; rawdir.mkdir(parents=True, exist_ok=True)
    cursor, end = int(start.timestamp()*1000), int(cutoff.timestamp()*1000)
    rows, sources = [], []
    while cursor < end:
        params = dict(symbol=symbol, interval='1h', startTime=cursor, endTime=end-1, limit=1000)
        page = rawdir / f'{cursor}.json'
        if page.exists():
            data = json.loads(page.read_text())
        else:
            data = get(s, '/api/v3/klines', params)
            if not isinstance(data, list) or not data: raise ValueError(f'Empty page {symbol} {cursor}')
            page.write_text(json.dumps(data), encoding='utf-8')
        if int(data[0][0]) != cursor: raise ValueError(f'First bar mismatch {symbol}')
        sources.append(dict(file=str(page.relative_to(out)), sha256=sha(page), params=params))
        rows.extend(data)
        next_cursor = int(data[-1][0]) + HOUR
        if next_cursor <= cursor: raise ValueError('Pagination did not advance')
        cursor = next_cursor
        print(f'{symbol}: {len(rows)} closed bars fetched', flush=True)
    d = pd.DataFrame(rows)
    df = pd.DataFrame({'timestamp':pd.to_datetime(d[0].astype('int64'),unit='ms',utc=True),
                       **{c:d[i].astype(float) for c,i in [('open',1),('high',2),('low',3),('close',4),('volume',5),('amount',7)]},
                       'close_time_ms':d[6].astype('int64')})
    validate(df,start,cutoff)
    path = out / (symbol + '.csv'); df.to_csv(path,index=False)
    meta = dict(symbol=symbol, source=HOST+'/api/v3/klines', start_inclusive=str(start),
                end_exclusive=str(cutoff), last_open=str(df.timestamp.iloc[-1]),
                rows=len(df), file=path.name, sha256=sha(path), pages=sources,
                amount='Actual quote-asset traded volume from Binance field 7; USDT',
                instrument='Gold-backed crypto token; NOT XAU/USD' if symbol=='PAXGUSDT' else 'Binance spot crypto/USDT')
    (out/(symbol+'.meta.json')).write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return {k:v for k,v in meta.items() if k!='pages'}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--symbols',nargs='+',default=['BTCUSDT','ETHUSDT'])
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    s=requests.Session(); s.trust_env=False
    stamp=a.output/'snapshot.json'
    if stamp.exists():
        snapshot=json.loads(stamp.read_text()); cutoff=pd.Timestamp(snapshot['end_exclusive'])
    else:
        server=get(s,'/api/v3/time')['serverTime']
        cutoff=pd.Timestamp(server,unit='ms',tz='UTC').floor('h')
        snapshot=dict(server_time_ms=server,end_exclusive=str(cutoff),symbols=a.symbols,
                      protocol='2 calendar years, UTC hourly open times, closed bars only')
        stamp.write_text(json.dumps(snapshot,indent=2),encoding='utf-8')
    start=cutoff-pd.DateOffset(years=2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(lambda sym:fetch_asset(sym,a.output,start,cutoff),a.symbols))
    snapshot.update(start_inclusive=str(start),assets=results)
    stamp.write_text(json.dumps(snapshot,indent=2),encoding='utf-8')
    print(json.dumps(snapshot,indent=2),flush=True)
if __name__=='__main__': main()
