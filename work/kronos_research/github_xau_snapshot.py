"""Validate public XAU/USD bid/ask minute files from a pinned community mirror."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
import requests
from github_study_data import OUT, write, sha, load

REV = "9d19afba6e1a1c2f9c4fbe85cb2fcf2778584dc7"
ROOT = OUT / "xau"
BASE = f"https://raw.githubusercontent.com/kevingtlin/Market-Data-Lab/{REV}/xauusd"
MONTHS = pd.date_range("2024-10-01", "2026-10-01", freq="MS", inclusive="left", tz="UTC")
AUDITS = {"bid": "be8ea11e5ffb4ff012afc860b781ce3b323b2f8b"}
SIDES = ("bid", "ask")


def get(task):
    side, name = task
    path = ROOT / "raw" / name
    url = f"{BASE}/{side}/m1/{name}"
    if not path.exists():
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=(10, 40))
                if r.status_code == 429:
                    raise RuntimeError("rate limited")
                r.raise_for_status()
                raw = r.content
                if not (1000 < len(raw) < 3500000):
                    raise ValueError(f"unexpected bytes {name}")
                if not (raw.startswith(b'timestamp,open,high,low,close') or raw.startswith(b'"Name","Bytes"')):
                    raise ValueError(f"unexpected columns {name}")
                path.write_bytes(raw)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2 + attempt)
    raw = path.read_bytes()
    blob = hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if "audit" in name and side in AUDITS:
        assert blob == AUDITS[side]
    if name == 'xauusd_ask_m1_2026_09.csv':
        assert blob == "25af18907731147c1d8696e88b98332aba5c3cf0"
    return dict(file=name, url=url, bytes=len(raw), sha256=sha(path), git_blob=blob)


def download():
    (ROOT/"raw").mkdir(parents=True,exist_ok=True)
    tasks = [(s, f"{s}_m1_file_audit.csv") for s in SIDES]
    tasks += [(s, f"xauusd_{s}_m1_{m:%Y_%m}.csv") for m in MONTHS for s in SIDES]
    with ThreadPoolExecutor(3) as pool:
        entries=[]
        for n,item in enumerate(pool.map(get,tasks),1):
            entries.append(item)
            if n % 5 == 0 or n < 3: print(n, item["file"],flush=True)
    write(ROOT/"manifest.json",dict(revision=REV,files=entries))


def check():
    manifest=load(ROOT/"manifest.json")
    assert manifest["revision"]==REV and len(manifest["files"])==50
    for row in manifest["files"]:
        assert sha(ROOT/"raw"/row["file"])==row["sha256"]
    sides, log = {}, []
    for side in SIDES:
        audit = pd.read_csv(ROOT/"raw"/f"{side}_m1_file_audit.csv").set_index("Name")
        values=[]
        for m in MONTHS:
            name=f"xauusd_{side}_m1_{m:%Y_%m}.csv"
            d=pd.read_csv(ROOT/"raw"/name)
            assert list(d.columns)==["timestamp","open","high","low","close"]
            d.index=pd.to_datetime(d.pop("timestamp"),unit="ms",utc=True)
            assert d.index.is_unique and d.index.is_monotonic_increasing
            assert d.index.min()>=m and d.index.max()<m+pd.offsets.MonthBegin(1)
            assert d.index.floor('min').equals(d.index)
            assert (d>0).all().all() and np.isfinite(d).all().all()
            bad=((d.high < d.max(axis=1)) | (d.low>d.min(axis=1)))
            log.append(dict(file=name, rows=len(d), audit_rows=int(audit.loc[name,"Lines"])-1,
                            status=str(audit.loc[name,"Status"]), invalid_ohlc=int(bad.sum())))
            values.append(d)
        sides[side]=pd.concat(values)
    pd.DataFrame(log).to_csv(ROOT/"audit.csv",index=False)
    b,a=sides['bid'],sides['ask']
    merged=b.join(a,how='inner',lsuffix='_bid',rsuffix='_ask')
    crossed=(merged.close_ask < merged.close_bid) | (merged.open_ask < merged.open_bid)
    hourly=merged.resample('h').agg(bid_open=('open_bid','first'),bid_high=('high_bid','max'),
                   bid_low=('low_bid','min'),bid_close=('close_bid','last'),
                   ask_open=('open_ask','first'),ask_high=('high_ask','max'),
                   ask_low=('low_ask','min'),ask_close=('close_ask','last'), minutes=('close_bid','size'))
    hourly['flat_both']=(hourly.bid_high==hourly.bid_low)&(hourly.ask_high==hourly.ask_low)
    hourly['crossed_min']=crossed.resample('h').sum()
    hourly['weekend_utc']=hourly.index.dayofweek>=5
    hourly=hourly.loc[hourly.minutes>0].copy()
    hourly.to_csv(ROOT/'xauusd_h1_review.csv',index_label='time_utc')
    summary=dict(revision=REV, months=len(MONTHS), sides={s:len(v) for s,v in sides.items()},
                 first=str(merged.index[0]),last=str(merged.index[-1]), matched=len(merged),
                 unpaired=len(a)+len(b)-2*len(merged), invalid_ohlc=sum(q["invalid_ohlc"] for q in log),
                 audit_count_mismatches=sum(q['rows']!=q['audit_rows'] for q in log),
                 crossed_open_or_close=int(crossed.sum()), hours_with_rows=len(hourly),
                 hours_with_fewer_than_60_pairs=int((hourly.minutes<60).sum()),
                 both_sides_constant_hours=int(hourly.flat_both.sum()),
                 saturday_constant_hours=int(((hourly.index.dayofweek==5)&hourly.flat_both).sum()),
                 hourly_hash=sha(ROOT/'xauusd_h1_review.csv'),
                 note="Community snapshot only. Missing or static sessions not filled or interpreted as trades. No XAU forecast.")
    write(ROOT/"quality.json",summary)
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--fetch",action="store_true")
    if p.parse_args().fetch: download()
    check()
