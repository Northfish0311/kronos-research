"""Fixed time ranges and off-line Kronos sampling for the GitHub follow-up."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OUT = PROJECT / "outputs/github-kronos-study-20261225"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


plan = load(OUT / "plan.json")
OLD = PROJECT / plan["old_root"]
PAPER = OLD / plan["old_paper"]
PROTOCOL = load(OLD / "protocol.json")
ASSETS = plan["assets"]
H = plan["horizon"]
LB = plan["history"]
DATES = {split: pd.date_range(pd.Timestamp(plan[a]), pd.Timestamp(plan[b]),
                              freq=f"{H}h", inclusive="left")
         for split, a, b in [("old", "start", "old_end"), ("later", "later_start", "end")]}
assert [len(v) for v in DATES.values()] == [18, 7]


def frames():
    from fetch_data import validate
    ext = OUT / "extension"
    snap = load(ext / "snapshot.json")
    assert snap["plan_sha256"] == sha(OUT / "plan.json")
    assert pd.Timestamp(snap["cutoff"]) <= pd.Timestamp(snap["server_time_ms"], unit="ms", tz="UTC")
    assert sha(OLD / "selection.json") == load(OLD / "test_results.json")["selection_sha256"]
    assert sha(OLD / "protocol.json") == load(OLD / "selection.json")["protocol_sha256"]
    results = {}
    for a in ASSETS:
        p, q = OLD / "data" / (a + ".csv"), ext / (a + ".csv")
        assert sha(p) == PROTOCOL["data_hashes"][a]
        assert sha(q) == snap["assets"][a]["sha256"]
        d = pd.concat([pd.read_csv(p), pd.read_csv(q)], ignore_index=True)
        d["timestamp"] = pd.to_datetime(d.timestamp, utc=True)
        validate(d, pd.Timestamp(PROTOCOL["data_start"]), pd.Timestamp(plan["end"]))
        results[a] = d.set_index("timestamp", drop=False)
    return results


def new_samples():
    from engine_cached import CachedEngine
    data = frames()
    target = OUT / "new_samples"
    target.mkdir(exist_ok=True)
    model = CachedEngine("mini", "cuda", threads=2)
    parity = model.parity()
    assert parity["passed"]
    write(target / "engine.json", dict(metadata=model.metadata, parity=parity,
          engine_sha256=sha(HERE / "engine.py"), cached_sha256=sha(HERE / "engine_cached.py"),
          source_sha256=sha(Path(__file__)), plan_sha256=sha(OUT / "plan.json")))
    manifest = []
    for t in DATES["later"]:
        for asset in ASSETS:
            stamp = t.strftime("%Y%m%dT%H")
            name = f"{stamp}_{asset}.npz"
            path = target / name
            d = data[asset]
            end = d.index.get_loc(t)
            x = d.iloc[end-LB:end].reset_index(drop=True)
            assert len(x) == LB and x.timestamp.iloc[-1] + pd.Timedelta(hours=1) == t
            future = pd.date_range(t, periods=H, freq="h")
            seed = int(hashlib.sha256((asset+str(x.timestamp.iloc[-1])+str(PROTOCOL["seed"])).encode()).hexdigest()[:8], 16)
            meta = dict(asset=asset, issued_at=str(t), seed=seed, horizon=H, lookback=LB,
                        samples=64, temperature=.7, top_p=.9, engine=model.metadata,
                        context_sha256=hashlib.sha256(x.to_csv(index=False).encode()).hexdigest(),
                        plan_sha256=sha(OUT / "plan.json"))
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    assert json.loads(str(z["metadata"])) == meta
                    paths = z["paths"]
            else:
                paths = model.samples(x, future, count=64, seed=seed, temperature=.7, top_p=.9, decode_batch=8)
                np.savez_compressed(path, paths=paths, metadata=json.dumps(meta, sort_keys=True))
            assert paths.shape == (64, H, 6) and np.isfinite(paths).all() and (paths[:,:,3] > 0).all()
            invalid = ((paths[:,:,1] < paths[:,:,[0,2,3]].max(axis=2)) |
                       (paths[:,:,2] > paths[:,:,[0,1,3]].min(axis=2)))
            manifest.append(dict(file=name, sha256=sha(path), bad_ohlc=int(invalid.sum()), bars=invalid.size,
                                 asset=asset, issued_at=str(t)))
            print(f"{len(manifest)}/14 {name} saved", flush=True)
    write(target / "manifest.json", manifest)


if __name__ == "__main__":
    new_samples()
