"""Acquire only the missing Binance H1 history, with a closed bar overlap at the join."""
import concurrent.futures
from pathlib import Path
from io import StringIO
import time
import pandas as pd
import requests

from fetch_data import validate
from series_common import ASSETS, DIR, frames, load, sha, write
from series_03_history import SOURCE, table

BASE = DIR/"20_history"
START = pd.Timestamp("2021-12-01T00Z")
JOIN = pd.Timestamp("2024-11-02T12Z")
END = pd.Timestamp("2026-12-22T12Z")
H = pd.Timedelta(hours=1)


def pages():
    t = START
    while t < JOIN+12*H:
        stop = min(JOIN+12*H,t+1000*H)
        yield t,stop
        t = stop


def download(a):
    folder = BASE/"raw"/a
    folder.mkdir(parents=True,exist_ok=True)
    with requests.Session() as session:
        for i,(t,stop) in enumerate(pages()):
            f = folder/t.strftime("%Y%m%d%H.json")
            if not f.exists():
                params = dict(symbol=a,interval="1h",startTime=t.value//1000000,
                              endTime=stop.value//1000000-1,limit=1000)
                for attempt in range(4):
                    try:
                        r = session.get(SOURCE,params=params,timeout=(8,22))
                        r.raise_for_status()
                        data = r.json()
                        assert isinstance(data,list) and 0<len(data)<=1000
                        tmp = f.with_suffix(".tmp")
                        tmp.write_bytes(r.content)
                        tmp.replace(f)
                        break
                    except requests.RequestException as e:
                        if e.response is not None and e.response.status_code in (403,418,429):
                            raise
                        if attempt==3:
                            raise
                        time.sleep(attempt+1)
            if i%5==0:
                print(a,i+1,t,flush=True)


def build(a):
    stats, parts = [], []
    for t,stop in pages():
        f = BASE/"raw"/a/t.strftime("%Y%m%d%H.json")
        x = table(load(f))
        grid = pd.date_range(t,stop,freq="h",inclusive="left")
        assert x.timestamp.is_monotonic_increasing and x.timestamp.is_unique and x.timestamp.isin(grid).all()
        missing = grid.difference(x.timestamp)
        stats.append(dict(start=str(t),end=str(stop),rows=len(x),missing=list(map(str,missing)),sha256=sha(f)))
        parts.append(x)
    full = pd.concat(parts,ignore_index=True)
    ref = frames()[a]
    joined = pd.read_csv(StringIO(full.tail(12).to_csv(index=False)),parse_dates=["timestamp"])
    pd.testing.assert_frame_equal(joined,ref.iloc[:12].reset_index(drop=True),
                                  check_exact=True)
    data = full.iloc[:-12].copy()
    saved = DIR/"03_history/windows_h1.csv"
    assert sha(saved)==load(saved.parent/"verification.json")["input_sha256"]
    history = pd.read_csv(saved,parse_dates=["timestamp"],float_precision="round_trip")
    history = history[(history.asset==a)&(history.timestamp>=START)&(history.timestamp<JOIN)]
    use = history[data.columns].set_index("timestamp")
    pd.testing.assert_frame_equal(use,data.set_index("timestamp").loc[use.index],check_exact=True)
    dest = BASE/(a+".csv")
    data.to_csv(dest,index=False,lineterminator="\n")
    bad = data[data.close_time_ms != data.timestamp.astype("int64")//1000000+3599999]
    return dict(pages=stats,sha256=sha(dest),rows=len(data),join_overlap=12,history_overlap=len(use),
                irregular_close=list(map(str,bad.timestamp)))


def read():
    s = load(BASE/"sources.json")
    assert s["script"]==sha(Path(__file__)) and s["endpoint"]==SOURCE
    data = frames()
    for a in ASSETS:
        p = BASE/(a+".csv")
        assert sha(p)==s["assets"][a]["sha256"]
        x = pd.read_csv(p,parse_dates=["timestamp"],float_precision="round_trip")
        x = pd.concat([x,data[a].reset_index(drop=True)],ignore_index=True)
        gaps = [pd.Timestamp(m) for page in s["assets"][a]["pages"] for m in page["missing"]]
        assert pd.DatetimeIndex(x.timestamp).equals(pd.date_range(START,END,freq="h",inclusive="left").difference(gaps))
        bad = x.close_time_ms != x.timestamp.astype("int64")//1000000+3599999
        assert list(map(str,x.timestamp[bad]))==s["assets"][a]["irregular_close"]
        x = x.loc[~bad].copy()
        boundaries = x.timestamp.diff().ne(H).cumsum()
        for _,g in x.groupby(boundaries):
            validate(g,g.timestamp.iloc[0],g.timestamp.iloc[-1]+H)
        data[a] = x.set_index("timestamp",drop=False)
    return data


if __name__=="__main__":
    assert not (BASE/"sources.json").exists() and not (BASE/"verification.json").exists()
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(download,ASSETS))
    sources = {a:build(a) for a in ASSETS}
    write(BASE/"sources.json",dict(script=sha(Path(__file__)),endpoint=SOURCE,interval="1h",
          start=str(START),end=str(END),join=str(JOIN),assets=sources))
    print([(a,len(x),sum(len(p["missing"]) for p in sources[a]["pages"])) for a,x in read().items()])
