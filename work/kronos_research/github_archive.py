"""Check selected Binance spot REST candles against the exchange's separately distributed ZIPs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from zipfile import ZipFile
import numpy as np
import pandas as pd
import requests
from github_study_data import OUT, ASSETS, sha, write, frames

FOLDER=OUT/"binance_archives"
DATES=["2026-11","2026-12-02","2026-12-07","2026-12-22"]


def check(args):
    symbol,period,fetch,data=args
    interval="daily" if len(period)>7 else "monthly"
    name=f"{symbol}-1h-{period}"
    uri=f"https://data.binance.vision/data/spot/{interval}/klines/{symbol}/1h/{name}.zip"
    archive=FOLDER/(name+".zip")
    checkfile=FOLDER/(name+".zip.CHECKSUM")
    if fetch and (not archive.exists() or not checkfile.exists()):
        c=requests.get(uri+'.CHECKSUM',timeout=(7,18));c.raise_for_status()
        assert 64<len(c.content)<500
        target=c.content.decode("ascii").split()[0]
        r=requests.get(uri,timeout=(7,20));r.raise_for_status()
        assert 0<len(r.content)<500000 and hashlib.sha256(r.content).hexdigest()==target
        archive.write_bytes(r.content);checkfile.write_bytes(c.content)
    assert sha(archive)==checkfile.read_text().split()[0]
    with ZipFile(archive) as z:
        assert z.namelist()==[name+'.csv'] and z.infolist()[0].file_size<1500000
        raw=pd.read_csv(io.BytesIO(z.read(name+'.csv')),header=None)
    raw.index=pd.to_datetime(raw[0],unit="us",utc=True)
    assert len(raw)==(24 if interval=='daily' else 720)
    assert raw.index.equals(pd.date_range(period,periods=len(raw),freq='h',tz='UTC'))
    common=raw.index.intersection(data.index)
    assert len(common)>0
    left=raw.loc[common,[1,2,3,4,5,7]].to_numpy(float)
    right=data.loc[common,["open","high","low","close","volume","amount"]].to_numpy(float)
    np.testing.assert_allclose(left,right,rtol=1e-12,atol=1e-9)
    return dict(symbol=symbol,period=period,matched_hours=len(common),max_close_difference=float(abs(left[:,3]-right[:,3]).max()),source=uri,sha256=sha(archive))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    args=parser.parse_args()
    FOLDER.mkdir(exist_ok=True)
    data=frames()
    jobs=[(a,period,args.fetch,data[a]) for a in ASSETS for period in DATES]
    with ThreadPoolExecutor(3) as pool:
        checks=list(pool.map(check,jobs))
    print(pd.DataFrame(checks).iloc[:,:4].to_string(index=False))
    write(FOLDER/"crosscheck.json",dict(verified=True,n_hours=sum(c["matched_hours"] for c in checks),files=checks))
