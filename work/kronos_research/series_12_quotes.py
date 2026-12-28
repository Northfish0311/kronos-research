"""Read only first-hour BBO updates from the free first-of-month Binance spot archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
from pathlib import Path
import time
import zlib

import numpy as np
import pandas as pd
import requests

from series_common import ASSETS, load, sha, write
from series_12_paths import BASE, TIMES, PLAN, key

CACHE = BASE / "raw"
HEADER = b"exchange,symbol,timestamp,local_timestamp,ask_amount,ask_price,bid_price,bid_amount"
ROOT = "https://datasets.tardis.dev/v1/binance/book_ticker/"
HOUR = 3600_000_000


def url(asset, t):
    return ROOT + t.strftime("%Y/%m/01/") + asset + ".csv.gz"


def contributions(bid, bid_qty, ask, ask_qty):
    b, a = np.diff(bid), np.diff(ask)
    return ((b >= 0) * bid_qty[1:] - (b <= 0) * bid_qty[:-1]
            - (a <= 0) * ask_qty[1:] + (a >= 0) * ask_qty[:-1])


def summarize(asset, t, data):
    stop = t.value // 1000
    assert data.startswith(HEADER + b"\n") or data.startswith(HEADER + b"\r\n")
    frame = pd.read_csv(io.BytesIO(data), dtype={"local_timestamp": np.int64})
    assert frame.exchange.eq("binance").all() and frame.symbol.eq(asset).all()
    ts = frame.local_timestamp.to_numpy()
    assert ts[-1] >= stop
    ix = np.flatnonzero(ts >= stop)[0]
    assert np.all(ts[ix:] >= stop)
    assert ix >= 2
    stamps = ts[:ix]
    assert stamps.min() >= stop - HOUR
    gap = np.diff(np.r_[stop-HOUR, stamps, stop])
    bid, bq, ask, aq = frame[["bid_price","bid_amount","ask_price","ask_amount"]].iloc[:ix].to_numpy(float).T
    issues = []
    if gap.min() < 0: issues.append("clock_reversal")
    if gap.max() > 60_000_000: issues.append("gap_over_60s")
    if not all((np.isfinite(x) & (x > 0)).all() for x in (bid, bq, ask, aq)):
        issues.append("invalid_quote")
    if not (bid < ask).all(): issues.append("locked_or_crossed")
    record = dict(asset=asset, issued_at=str(t), source=url(asset, t), events=int(ix),
                  first_us=int(stamps[0]), last_us=int(stamps[-1]), boundary_us=int(ts[ix]),
                  max_gap_us=int(gap.max()), reason=",".join(issues) or "ok",
                  prefix_sha256=hashlib.sha256(data.split(b"\n",1)[1].rsplit(b"\n",len(ts)-ix+1)[0] + b"\n").hexdigest())
    if not issues:
        e = contributions(bid, bq, ask, aq)
        total = np.abs(e).sum()
        record["ofi"] = float(e.sum()/total) if total else 0.
        assert abs(record["ofi"]) <= 1 + 1e-12
    return record


def read_prefix(file, cutoff):
    dec = zlib.decompressobj(31)
    buf = bytearray()
    with file.open("rb") as stream:
        while chunk := stream.read(65536):
            while chunk:
                buf.extend(dec.decompress(chunk, 16_777_216))
                if len(buf) > 360_000_000: raise ValueError("Over limit")
                if dec.eof and dec.unused_data:
                    chunk = dec.unused_data
                    dec = zlib.decompressobj(31)
                else:
                    chunk = dec.unconsumed_tail
            end = buf.rfind(b"\n")
            start = buf.rfind(b"\n", 0, end)
            if start >= 0 and int(buf[start+1:end].split(b",")[3]) >= cutoff:
                return bytes(buf[:end+1])


def fetch(asset, t, force):
    cache = CACHE / (key(asset, t) + ".json")
    if cache.exists() and not force:
        saved = load(cache)
        assert saved["protocol"] == PLAN and saved["code"] in (sha(Path(__file__)),
            "aa890376109507f81d1e04f877cdecf690a3ca5f96e9a3d33f7007b3b89516e2")
        return saved["record"]
    cutoff = t.value // 1000
    path = cache.with_suffix(".part")
    if force or not path.exists():
        path.write_bytes(b"")
    target = url(asset, t)
    def finish(data):
        result = summarize(asset, t, data)
        write(cache, dict(protocol=PLAN, code=sha(Path(__file__)), record=result))
        return result
    data = read_prefix(path, cutoff)
    if data: return finish(data)
    with requests.Session() as s:
        s.trust_env = False
        for attempt in range(8):
            offset = path.stat().st_size
            if offset >= 33554432: break
            try:
                # Local partial downloads are kept under Git-ignored raw/ for safe resume.
                with s.get(target, stream=True, timeout=(7, 8),
                           headers={"Accept-Encoding":"identity","Range":f"bytes={offset}-33554431"}) as r:
                    r.raise_for_status()
                    assert r.status_code == 206 and r.headers["Content-Range"].startswith(f"bytes {offset}-")
                    target = r.url
                    next_check = offset + 1048576
                    with path.open("ab") as out:
                        for chunk in r.iter_content(16384):
                            out.write(chunk)
                            if out.tell() >= next_check:
                                out.flush()
                                data = read_prefix(path, cutoff)
                                if data: return finish(data)
                                next_check += 1048576
            except requests.RequestException as exc:
                if isinstance(exc, requests.HTTPError) and exc.response.status_code in (401,403,429):
                    raise
                if attempt == 3: target = url(asset, t)
                time.sleep(.5)
            data = read_prefix(path, cutoff)
            if data: return finish(data)
    return dict(asset=asset, issued_at=str(t), source=url(asset,t), reason="incomplete")


def acquire(force=False):
    assert not (BASE / "verification.json").exists()
    CACHE.mkdir(exist_ok=True)
    jobs = [(a,t,force) for pair in zip(TIMES[:12], TIMES[12:]) for t in pair for a in ASSETS]
    rows = []
    with ThreadPoolExecutor(6) as pool:
        for future in as_completed([pool.submit(fetch,*j) for j in jobs]):
            row = future.result()
            rows.append(row)
            print(len(rows), row["asset"], row["issued_at"][:10], row["reason"], row.get("events"), flush=True)
    rows.sort(key=lambda item:(item["issued_at"], item["asset"]))
    write(BASE / "quotes.json", dict(source=sha(Path(__file__)), protocol=PLAN, records=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    acquire(parser.parse_args().refresh)
