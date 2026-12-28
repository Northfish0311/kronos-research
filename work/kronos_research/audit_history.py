"""Audit the dated five-year panel without pandas, numpy, torch or model downloads."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from statistics import mean
import json
import math
import re
import zipfile

from .audit_excursions import rows
from .audit_monthly_scores import check_monthly_scores


H = timedelta(hours=1)
UTC = timezone.utc
START = datetime(2021,12,1,tzinfo=UTC)
JOIN = datetime(2024,11,2,12,tzinfo=UTC)
END = datetime(2026,12,22,12,tzinfo=UTC)
COINS = ("BTCUSDT","ETHUSDT")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(path, digest):
    assert sha256(path.read_bytes()).hexdigest()==digest, path.name


def rates(folder, asset, info, prices):
    path = folder/(asset+".csv")
    check(path,info["sha256"])
    assert info["rows"]==25619 and info["history_overlap"]==18148 and info["join_overlap"]==12
    assert len(info["pages"])==26
    gaps = set()
    t = START
    for page in info["pages"]:
        stop = min(t+1000*H,JOIN+12*H)
        assert (page["start"],page["end"])==(str(t),str(stop))
        missing = {datetime.fromisoformat(x) for x in page["missing"]}
        assert all(t<=u<stop for u in missing) and len(missing)+page["rows"]==(stop-t)//H
        assert re.fullmatch("[a-f0-9]{64}",page["sha256"])
        gaps.update(missing)
        t = stop
    assert t==JOIN+12*H and gaps=={datetime(2023,3,24,13,tzinfo=UTC)}
    grid = iter(START+i*H for i in range((JOIN-START)//H) if START+i*H not in gaps)
    irregular = []
    for row,t in zip(rows(path),grid,strict=True):
        assert datetime.fromisoformat(row["timestamp"])==t and (asset,t+H) not in prices
        if int(row["close_time_ms"])!=int(t.timestamp())*1000+3599999:
            irregular.append(str(t))
            continue
        op,hi,lo,close = [float(row[k]) for k in ("open","high","low","close")]
        assert 0<lo<=min(op,close)<=max(op,close)<=hi and math.isfinite(hi)
        prices[asset,t+H] = close
    assert irregular==info["irregular_close"]==["2021-12-24 04:00:00+00:00","2023-03-24 12:00:00+00:00"]
    assert sum(a==asset for a,_ in prices)==44337


def calendar(folder,prices):
    valid = []
    for i,r in zip(range(60),rows(folder/"calendar.csv"),strict=True):
        t = datetime(2022+i//12,i%12+1,15,12,tzinfo=UTC)
        assert str(t)==r["issued_at"]
        for a in COINS:
            holes = [str(t+j*H) for j in range(-1024,120) if (a,t+(j+1)*H) not in prices]
            assert r[a]=="|".join(holes)
        good = not any(r[a] for a in COINS)
        assert int(r["eligible"])==int(good)
        if good:
            valid.append(t)
    assert len(valid)==58 and all(v-u>=120*H for u,v in zip(valid,valid[1:]))
    return valid


def check_history(root,existing,read_closes):
    output = root/"outputs"
    series = output/"kronos-series-20261227"
    folder = series/"20_history"
    src = root/"work/kronos_research"
    v = load(folder/"verification.json")
    for f,k in [("series_20_history.py","source_sha256"),("series_common.py","common_sha256"),
                ("series_21_barriers.py","cost_script")]:
        check(src/f,v[k])
    check(folder/"sources.json",v["sources_sha256"])
    check(folder/"inference.json",v["inference_sha256"])
    check(series/"03_history/manifest.json",v["reference_sha256"])
    for key in ("16_context","18_replication"):
        normalized = (series/key/"windows.csv").read_bytes().replace(b"\r\n",b"\n")
        assert sha256(normalized).hexdigest()==v["origins_lf"][key]
    s = load(folder/"sources.json")
    assert s["interval"]=="1h" and (s["start"],s["join"],s["end"])==tuple(map(str,(START,JOIN,END)))
    check(src/"series_20_data.py",s["script"])
    info = load(folder/"inference.json")
    check(src/"series_20_paths.py",info["source"])
    assert set(info["engine"])=={"engine_static.py","engine_cached.py"}
    for f,digest in info["engine"].items():
        check(src/f,digest)
    assert info["sources"]==v["sources_sha256"] and info["protocol"]==v["protocol_sha256"]
    assert info["protocol"]=="f7d2ccd3be4386430039036f069db0f9ebee25109f95d5ee4f814511a98f55fd"
    assert [p["start_length"] for p in info["parity"] if p["passed"]]==[400,1024]
    assert info["model"]==load(series/"18_replication/inference.json")["model"]
    assert info["files"]==load(folder/"samples.json") and len(info["files"])==232
    assert (v["dates"],v["matched"],v["no_16_18"],v["no_03_16_18"],v["no_03_09_16_18"])==(58,116,46,14,12)
    prices = existing.copy()
    for a in COINS:
        rates(folder,a,s["assets"][a],prices)
    valid = calendar(folder,prices)
    windows = list(rows(folder/"windows.csv"))
    assert len(windows)==116
    files = iter(info["files"])
    seed = load(output/"kronos-two-year-2026-11-02/protocol.json")["seed"]
    seen = set()
    for r in windows:
        t,a = datetime.fromisoformat(r["issued_at"]),r["asset"]
        assert t in valid and a in COINS and (a,t) not in seen
        seen.add((a,t))
        for field,delta in (("anchor",0),("entry",1),("actual",120)):
            assert math.isclose(prices[a,t+delta*H],float(r[field]),rel_tol=1e-14)
        for n in (400,1024):
            name = a+t.strftime("_%Y%m%d_")+str(n)+".npz"
            assert next(files)["file"]==name
            sample = folder/"samples"/name
            with zipfile.ZipFile(sample) as z:
                header,raw = z.read("metadata.npy").split(b"\n",1)
            assert b"'<U" in header and b"'shape': ()" in header
            meta = json.loads(raw.decode("utf-32-le"))
            assert re.fullmatch("[0-9a-f]{64}",meta.pop("context"))
            rand = int(sha256((a+str(t-H)+str(seed)).encode()).hexdigest()[:8],16)
            assert meta==dict(asset=a,issued_at=str(t),seed=rand,lookback=n,protocol=info["protocol"],
                              model=info["model"]["Kronos-mini_sha256"],count=64,T=.7,top_p=.9,
                              tokenizer=info["model"]["Kronos-Tokenizer-2k_sha256"])
            values = read_closes(sample)
            assert mean(values[119::120])==float(r["raw"+str(n)])
            if n==400 and r["seen_03"]=="1":
                old = read_closes(series/"03_history/samples"/(a+t.strftime("_%Y%m%d.npz")))
                assert sum(x!=y for x,y in zip(values,old,strict=True))==int(r["changed_03"])
    assert next(files,None) is None
    check_monthly_scores(root)
    print("20 verified 232 batches on 58 paired dates, including masks, calendar and prices")
