"""Local GPU regression and timing for the optional mini inference cache."""
from pathlib import Path
import argparse
import gc
import time

import numpy as np
import pandas as pd
import torch

from engine_cached import CachedEngine
from engine_static import StaticEngine
from series_16_paths import BASE, PLAN, inputs, read
from series_common import load, sha, write

HERE = Path(__file__).resolve().parent


def benchmark(dest, limit):
    if not __debug__:
        raise RuntimeError("Run without -O")
    if dest.exists():
        raise FileExistsError(dest)
    checks = load(BASE/"verification.json")
    assert sha(BASE/"inference.json") == checks["inference_sha256"]
    digests = {x["file"]:x["sha256"] for x in load(BASE/"inference.json")["files"]}
    manifest = dict(protocol=PLAN, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    sources={p:sha(HERE/p) for p in ("engine.py","engine_cached.py","engine_static.py",
                                                    "series_16_paths.py","benchmark_static.py")},
                    inference=checks["inference_sha256"], rows=[])
    engines = {"static":StaticEngine(), "cached":CachedEngine("mini","cuda")}
    manifest["parity"] = {key:[e.parity(n) for n in (400,1024)] for key,e in engines.items()}
    archived = load(BASE/"inference.json")["model"]
    for engine in engines.values():
        for key in ("Kronos-mini_sha256", "Kronos-Tokenizer-2k_sha256", "max_context"):
            assert engine.metadata[key] == archived[key]
    # Both implementations stay loaded. Drop completed attention state to avoid cross-run pressure.
    def clear(engine):
        engine.cache = []
        engine.hidden = engine.cross_k = engine.cross_v = None
        gc.collect()
        torch.cuda.empty_cache()

    for engine in engines.values():
        clear(engine)
    for j,(path,meta,split,ctx,anchor,short,_) in enumerate(inputs()):
        if j >= limit:
            break
        assert digests[path.name] == sha(path)
        grid = pd.date_range(meta["issued_at"], periods=120, freq="h")
        for n, reference in [(400,short),(1024,read(path,meta))]:
            df = ctx.tail(n).reset_index(drop=True)
            # First paired date only for timings against the slow reference. Reverse order on ETH.
            names = (["cached","static"] if j==0 else ["static","cached"]) if j<2 else ["static"]
            prior = None
            for name in names:
                engine = engines[name]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                result = engine.samples(df, grid, count=64, seed=meta["seed"], temperature=.7, top_p=.9, decode_batch=8)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                peak = torch.cuda.max_memory_allocated()/2**20
                assert result.shape == (64,120,6) and np.isfinite(result).all()
                if prior is not None:
                    np.testing.assert_array_equal(result,prior)
                np.testing.assert_array_equal(result[:,:,3],reference)
                prior = result
                row = dict(file=path.name, method=name, context=n, seconds=elapsed,
                           peak_allocated_mib=peak, equal_closes=reference.size,
                           full_pair_checked=len(names)==2 and name==names[-1])
                manifest["rows"].append(row)
                print(j+1, path.name, name, n, round(elapsed,3), round(peak,1), flush=True)
                clear(engine)
    assert len(manifest["rows"]) == 2*limit+4
    write(dest,manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--limit",type=int,choices=range(2,51,2),default=50)
    args = p.parse_args()
    benchmark(args.dest,args.limit)
