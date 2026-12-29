"""Study 23: reconstitute the ETH panel and endpoint means without NumPy or torch."""
from datetime import datetime, timedelta
from hashlib import sha256
import json
from math import isfinite
from statistics import mean, median
from struct import unpack_from
from zipfile import ZipFile

from .audit_excursions import check, rows
from .audit_history import check as check_hash, load


ASSET = "ETHUSDT"
MASKS = (0, 0x9e3779b9, 0x243f6a88, 0xb7e15162, 0x85ebca6b)
PROTOCOL = "bb5eac45ac63e72a34e507b3e947aad75b5b2b11b9a93f1ecc2e5d2427a6df97"
H = timedelta(hours=1)


def metadata(path):
    with ZipFile(path) as z:
        header, raw = z.read("metadata.npy").split(b"\n", 1)
    assert header.startswith(b"\x93NUMPY\x01\x00") and len(raw) % 4 == 0
    assert int.from_bytes(header[8:10], "little") == len(header)+1-10
    assert f"'<U{len(raw)//4}'".encode() in header and b"'shape': ()" in header
    return json.loads(raw.decode("utf-32-le"))


def original_400(path, digest, seed, model):
    check_hash(path, digest)
    meta = metadata(path)
    assert (meta["asset"], meta["engine"], meta["seed"]) == (ASSET, model, seed)
    assert (meta["samples"], meta["horizon"], meta["lookback"], meta["temperature"], meta["top_p"]) == (
        64, 120, 400, .7, .9)
    with ZipFile(path) as z:
        header, data = z.read("paths.npy").split(b"\n", 1)
    assert b"'<f4'" in header and b"(64, 120, 6)" in header and b"'fortran_order': False" in header
    assert len(data) == 64*120*6*4
    return mean(unpack_from("<f", data, 4*((i*120+119)*6+3))[0] for i in range(64))


def originals(out, model, read_closes):
    base = out/"kronos-series-20261227"
    old = out/"kronos-two-year-2026-11-02"
    ext = out/"github-kronos-study-20261225"
    seed0 = load(old/"protocol.json")["seed"]
    short = {r["issued_at"]: (old/"cache"/r["cache"], r["cache_sha256"]) for r in
             rows(old/"experiments/ridge_20261111/window_metrics.csv") if r["asset"] == ASSET}
    short.update({r["issued_at"]: (ext/"new_samples"/r["file"], r["sha256"]) for r in
                  load(ext/"new_samples/manifest.json") if r["asset"] == ASSET})
    # Preserve the archived CSV float representation and the CRLF context digest.
    head, *data = (old/"data/ETHUSDT.csv").read_bytes().splitlines()
    data.extend((ext/"extension/ETHUSDT.csv").read_bytes().splitlines()[1:])
    position = {line.split(b",", 1)[0].decode(): i for i, line in enumerate(data)}
    assert len(data) == len(position) == 18720
    for phase, source, size in (("early", "18_replication", 28), ("recent", "16_context", 25)):
        panel = base/source
        hashes = {v["file"]:v["sha256"] for v in load(panel/"samples.json")}
        protocol = sha256((panel/"protocol.json").read_bytes()).hexdigest()
        records = [r for r in rows(panel/"windows.csv") if r["asset"] == ASSET]
        assert len(records) == size
        for r in records:
            stamp = r["issued_at"]
            t = datetime.fromisoformat(stamp)
            assert datetime.fromisoformat(r["due"]) == t+120*H
            i = position[stamp]
            assert i >= 1024 and position[str(t-1024*H)] == i-1024 and position[str(t+119*H)] == i+119
            context = sha256(b"\r\n".join([head, *data[i-1024:i], b""])).hexdigest()
            anchor, entry, actual = (float(data[j].split(b",")[4]) for j in (i-1,i,i+119))
            assert (anchor, actual) == (float(r.get("flat",r.get("anchor"))), float(r["actual"]))
            seed = int(sha256((ASSET+str(t-H)+str(seed0)).encode()).hexdigest()[:8], 16)
            cache, digest = short[stamp]
            p400 = original_400(cache, digest, seed, model)
            stem = ASSET+t.strftime("_%Y%m%d")
            path = panel/"samples"/(stem+".npz")
            check_hash(path, hashes[path.name])
            fixed = dict(asset=ASSET, issued_at=stamp, context=context, lookback=1024, count=64,
                         T=.7, top_p=.9, model=model["Kronos-mini_sha256"],
                         tokenizer=model["Kronos-Tokenizer-2k_sha256"])
            assert metadata(path) == dict(**fixed, seed=seed, original=digest, protocol=protocol)
            p1024 = mean(read_closes(path)[119::120])
            assert (p400, p1024) == (float(r["raw400"]), float(r["raw1024"]))
            net = 100*(.9995*.999-actual/entry*1.0005*1.001)
            record = dict(phase=phase, due=r["due"], anchor=anchor, entry=entry, actual=actual,
                          net_pct=net, raw400=p400, s0=p1024)
            yield stamp, record, fixed, seed, stem, hashes[path.name]


def score_phase(data, phase, scores, pairs):
    errors, hits = {}, {}
    for method in ("flat", "raw400", "s0", "s1", "s2", "pooled3"):
        col = "anchor" if method == "flat" else method
        down = [r for r in data if r[col] < r["anchor"]]
        net = [r["net_pct"] for r in down]
        errors[method] = [100*abs(r[col]/r["actual"]-1) for r in data]
        hits[method] = [(r[col]-r["anchor"])*(r["actual"]-r["anchor"])>0 for r in data]
        scores[phase, method] = dict(dates=len(data), mape=mean(errors[method]),
            hits=sum(hits[method]) if method != "flat" else "", down_signals=len(down),
            down_hits=sum(r["actual"] < r["anchor"] for r in down), short_wins=sum(v>0 for v in net),
            mean_short_pct=mean(net) if net else "", per_date_pct=sum(net)/len(data))
    for left, right in (("s0", "flat"), ("pooled3", "flat"), ("pooled3", "raw400"), ("pooled3", "s0")):
        delta = [x-y for x,y in zip(errors[left], errors[right])]
        changes = [x-y for x,y in zip(hits[left], hits[right])]
        pairs[phase, left, right] = dict(dates=len(data), mape_diff_pp=mean(delta),
            smaller_error=sum(x<0 for x in delta), larger_error=sum(x>0 for x in delta),
            gained_hits=changes.count(1) if right!="flat" else "",
            lost_hits=changes.count(-1) if right!="flat" else "")


def stability(data, phase, table):
    groups = {"all": data, "prior_down": [r for r in data if r["s0"] < r["anchor"]],
              "prior_up": [r for r in data if r["s0"] > r["anchor"]],
              "near": [r for r in data if r["s3"] != ""], "far": [r for r in data if r["s3"] == ""]}
    if phase == "combined":
        assert [len(g) for g in groups.values()] == [53, 20, 33, 5, 48]
    for group, items in groups.items():
        if not items:
            continue
        for n in ((3, 5) if group == "near" else (3,)):
            def sign(r, k):
                return (r[k] > r["anchor"]) - (r[k] < r["anchor"])
            prior = [sign(r, "s0") for r in items]
            pooled = [sign(r, f"pooled{n}") for r in items]
            batches = [[r[f"s{i}"] for i in range(n)] for r in items]
            spans = [100*(max(x)-min(x))/r["anchor"] for x,r in zip(batches,items)]
            table[phase, group, str(n)] = dict(dates=len(items), disagreement=sum(r[f"flipped{n}"] for r in items),
                all_down=sum(max(x)<r["anchor"] for x,r in zip(batches,items)),
                all_up=sum(min(x)>r["anchor"] for x,r in zip(batches,items)),
                changed=sum(x!=y for x,y in zip(prior,pooled)),
                retained_down=sum(x==y==-1 for x,y in zip(prior,pooled)),
                added_down=sum(x>=0 and y<0 for x,y in zip(prior,pooled)),
                median_range_pp=median(spans), max_range_pp=max(spans))


def check_seeds(root, read_closes):
    out = root/"outputs"
    base = out/"kronos-series-20261227"
    folder = base/"23_seeds"
    check_hash(folder/"protocol.json", PROTOCOL)
    check_hash(base/"22_strength/verification.json", load(folder/"protocol.json")["source"])
    info = load(folder/"inference.json")
    check_hash(root/"work/kronos_research/series_23_paths.py", info["source"])
    benchmark = base/"16_context/cache_benchmark.json"
    check_hash(benchmark, info["benchmark"])
    assert info["gpu"] == load(benchmark)["gpu"] and info["protocol"] == PROTOCOL
    assert info["model"] == load(base/"18_replication/inference.json")["model"]
    parity = info["parity"]
    assert parity["passed"] and (parity["start_length"], parity["steps"]) == (1024, 5)
    files = {r["file"]:r["sha256"] for r in info["files"]}
    assert info["files"] == load(folder/"samples.json") and len(files) == len(info["files"]) == 116
    assert set(files) == {p.name for p in (folder/"samples").glob("*.npz")}
    sources = {(r["issued_at"], r["signal"]): r for r in rows(base/"22_strength/windows.csv")}
    assert len(sources) == 106
    windows, scores, used = {}, {}, set()
    for stamp, r, fixed, seed, stem, old_hash in originals(out, info["model"], read_closes):
        assert (stamp,) not in windows
        for signal, col in (("raw1024", "s0"), ("raw400", "raw400")):
            ref = sources.pop((stamp, signal))
            assert (r["phase"], r["due"]) == (ref["phase"], ref["due"])
            assert all(abs(r[k]-float(ref[k])) < 1e-9 for k in ("anchor", "entry", "actual", "net_pct"))
            assert abs(r[col]-float(ref["prediction"])) < 1e-9
        n = 5 if 1000*abs(r["s0"]-r["anchor"]) <= 3*r["anchor"] else 3
        for i, mask in enumerate(MASKS[:n]):
            rand = seed ^ mask
            assert rand not in used
            used.add(rand)
            if i:
                path = folder/"samples"/f"{stem}_s{i}.npz"
                check_hash(path, files.pop(path.name))
                assert metadata(path) == dict(**fixed, seed=rand, original=old_hash, batch=i, protocol=PROTOCOL)
                r[f"s{i}"] = mean(read_closes(path)[119::120])
        if n == 3:
            r.update(s3="", s4="", pooled5="", flipped5="", down5="")
        for k in range(3, n+1, 2):
            batch = [r[f"s{i}"] for i in range(k)]
            signs = [(p > r["anchor"])-(p < r["anchor"]) for p in batch]
            r[f"pooled{k}"] = mean(batch)
            r[f"flipped{k}"] = int(len(set(signs)) > 1)
            r[f"down{k}"] = signs.count(-1)
        windows[stamp,] = r
    assert not files and not sources and len(used) == 169 and len(windows) == 53
    stamps = sorted(datetime.fromisoformat(t) for t, in windows)
    assert all(b-a >= 120*H for a,b in zip(stamps, stamps[1:]))
    pairs, groups = {}, {}
    for phase in ("early", "recent", "combined"):
        subset = [r for r in windows.values() if phase in ("combined", r["phase"])]
        score_phase(subset, phase, scores, pairs)
        stability(subset, phase, groups)
    # Random draws are reproduced by the full replay, only validate the bounds here.
    for r in rows(folder/"paired.csv"):
        lo, hi = float(r["lower_pp"]), float(r["upper_pp"])
        assert isfinite(lo) and isfinite(hi) and lo <= hi
        pairs[r["phase"],r["method"],r["reference"]].update(lower_pp=lo,upper_pp=hi)
    check(folder/"windows.csv", "issued_at", windows)
    check(folder/"scores.csv", "phase method", scores)
    check(folder/"paired.csv", "phase method reference", pairs)
    check(folder/"stability.csv", "phase group batches", groups)
    print("23 verified 53 original ETH batches, 116 fresh batches, 18 scores and paired stability")
