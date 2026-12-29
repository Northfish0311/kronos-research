"""Resumable matched reseeding of study 20. No scoring or network access."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from series_common import DIR, load, sha, write
from series_20_paths import BASE as ORIGINAL, LOOKBACKS, inputs, read, read_sample

BASE = DIR / "25_monthly_seeds"
PLAN = sha(BASE / "protocol.json")
assert PLAN == "d4a8e5315d439e5c1791b1e83ffec441a816c74ebf947d7701c1564ede739de0"
SPEC = load(BASE / "protocol.json")


def jobs():
    assert sha(ORIGINAL/"inference.json") == SPEC["archive"]
    archive = load(ORIGINAL/"inference.json")
    assert archive["source"] == sha(Path(__file__).with_name("series_20_paths.py"))
    assert archive["sources"] == sha(ORIGINAL/"sources.json")
    hashes = {x["file"]:x["sha256"] for x in archive["files"]}
    original = list(inputs(read()))
    assert len(original) == len(hashes) == 232
    seeds = {}
    for asset in SPEC["assets"]:
        for old, meta, ctx in original:
            if meta["asset"] != asset:
                continue
            digest = hashes.pop(old.name)
            assert sha(old) == digest
            read_sample(old,meta)
            for batch, mask in enumerate(SPEC["xor"]):
                seed = meta["seed"] ^ mask
                key = (asset, meta["issued_at"], batch)
                assert seeds.setdefault(key, seed) == seed
                if not batch:
                    yield batch, old, meta, ctx
                    continue
                path = BASE/"samples"/f"{old.stem}_s{batch}.npz"
                extra = dict(meta, seed=seed, protocol=PLAN, original=digest, batch=batch)
                yield batch, path, extra, ctx
    assert not hashes and len(seeds) == len(set(seeds.values())) == 348


def generate():
    from engine_static import StaticEngine
    import torch
    assert not (BASE/"verification.json").exists() and not (BASE/"inference.json").exists()
    assert sha(ORIGINAL/"verification.json") == SPEC["source"]
    archive = load(ORIGINAL/"inference.json")
    for name, digest in archive["engine"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    (BASE/"samples").mkdir(exist_ok=True)
    todo = list(jobs())
    assert len(todo) == 696
    print("Checked all 232 original files. New batches: 464.", flush=True)
    engine = StaticEngine()
    assert engine.metadata == archive["model"]
    gpu = torch.cuda.get_device_name(0)
    parity = [engine.parity(n, 5) for n in LOOKBACKS]
    assert all(p["passed"] for p in parity)
    print(gpu, parity, flush=True)
    start, files, added = time.monotonic(), [], 0
    for batch, path, meta, ctx in todo:
        if not batch:
            continue
        if not path.exists():
            grid = pd.date_range(meta["issued_at"], periods=120, freq="h")
            out = engine.samples(ctx, grid, count=64, seed=meta["seed"], temperature=.7,
                                 top_p=.9, decode_batch=8)
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, metadata=json.dumps(meta), closes=np.ascontiguousarray(out[:,:,3]))
            read_sample(temp,meta)
            temp.replace(path)
            added += 1
        read_sample(path,meta)
        files.append(dict(file=path.name,sha256=sha(path)))
        if added in (1,2,3,4) or len(files)%8 == 0:
            print(len(files), path.name, "new", added, round(time.monotonic()-start, 2), "s", flush=True)
    assert len(files) == len(list((BASE/"samples").glob("*.npz"))) == 464
    tmp = BASE/"inference.tmp.json"
    write(tmp, dict(files=files, model=engine.metadata, gpu=gpu, parity=parity, protocol=PLAN,
                    source=sha(Path(__file__)), archive=SPEC["archive"], engine=archive["engine"]))
    tmp.replace(BASE/"inference.json")


if __name__ == "__main__":
    generate()
