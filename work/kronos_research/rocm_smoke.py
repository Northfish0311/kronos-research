"""Offline MI300X smoke test or explicit CUDA control, using study 20 as read-only input."""
import argparse
from datetime import datetime, timezone
from itertools import islice
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from engine_static import StaticEngine
from series_20_paths import ASSETS, BASE, LOOKBACKS, PLAN, inputs, read, read_sample
from series_common import PROJECT, load, sha


HERE = Path(__file__).resolve().parent
ISSUE = "2022-02-15 12:00:00+00:00"
ARCHIVE = "7cb8e2fd50d717ff091a70d372f8efb1bbc31bcb917aa521d5a9caff0f9e60ea"


def device_info(backend):
    # PyTorch exposes HIP devices through the torch.cuda API as well.
    hip, cuda = getattr(torch.version, "hip", None), torch.version.cuda
    if backend == "rocm" and not hip:
        raise RuntimeError("ROCm requested. Install a ROCm build of PyTorch or explicitly use --backend cuda.")
    if backend == "cuda" and (hip or not cuda):
        raise RuntimeError("The CUDA control requires a CUDA build of PyTorch.")
    if not torch.cuda.is_available():
        raise RuntimeError("No visible GPU. CPU fallback is disabled.")
    prop = torch.cuda.get_device_properties(0)
    if backend == "rocm" and "MI300X" not in prop.name.upper():
        raise RuntimeError(f"Expected an MI300X on logical device 0, found {prop.name}")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    return dict(backend=backend, gpu=prop.name, total_bytes=prop.total_memory, hip=hip, cuda=cuda,
                torch=str(torch.__version__), device="cuda:0", matmul=torch.get_float32_matmul_precision())


def references():
    assert sha(BASE/"inference.json") == ARCHIVE
    manifest = load(BASE/"inference.json")
    assert manifest["protocol"] == PLAN and manifest["sources"] == sha(BASE/"sources.json")
    sources = {**manifest["engine"], "series_20_paths.py": manifest["source"]}
    assert all(sha(HERE/file) == digest for file, digest in sources.items())
    hashes = {item["file"]:item["sha256"] for item in manifest["files"]}
    jobs = []
    for path, meta, ctx in islice(inputs(read()), 4):
        assert meta["issued_at"] == ISSUE and sha(path) == hashes[path.name]
        jobs.append((path.name, meta, ctx, read_sample(path, meta), hashes[path.name]))
    assert {(m["asset"], m["lookback"]) for _, m, *_ in jobs} == {
        (asset, n) for asset in ASSETS for n in LOOKBACKS}
    return manifest["model"], jobs


def distribution(x, anchor):
    p = x[:, -1]
    q10, median, q90 = np.percentile(p, [10, 50, 90])
    return dict(mean=float(p.mean()), std=float(p.std()), p10=float(q10), median=float(median),
                p90=float(q90), fraction_above_anchor=float((p > anchor).mean()))


def timed_sample(engine, ctx, meta):
    grid = pd.date_range(meta["issued_at"], periods=120, freq="h")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = engine.samples(ctx, grid, count=meta["count"], seed=meta["seed"], temperature=meta["T"],
                            top_p=meta["top_p"], decode_batch=8)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    assert result.shape == (64, 120, 6) and result.dtype == np.float32
    assert np.isfinite(result).all() and (result[:, :, 3] > 0).all()
    timing = dict(seconds=seconds, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    assert timing["peak_allocated_bytes"] > 0
    return np.ascontiguousarray(result[:, :, 3]), timing


def run(backend, dest):
    dest = dest.expanduser().resolve()
    if dest.is_relative_to((PROJECT/"outputs").resolve()):
        raise ValueError("Choose a new path outside the repository's outputs archive.")
    if dest.exists():
        raise FileExistsError(dest)
    info = device_info(backend)
    print(backend, info["gpu"], info["torch"], flush=True)
    original, jobs = references()
    engine = StaticEngine("mini", "cuda:0", threads=2)
    for key in ("model", "revision", "tokenizer", "tokenizer_revision", "max_context",
                "Kronos-mini_sha256", "Kronos-Tokenizer-2k_sha256"):
        assert engine.metadata[key] == original[key]
    for name in ("model", "tokenizer"):
        params = list(getattr(engine, name).parameters())
        assert params and all(str(p.device) == "cuda:0" and p.dtype == torch.float32 for p in params)
        info[name+"_device"] = str(params[0].device)
        info[name+"_dtype"] = str(params[0].dtype)
    parity = [engine.parity(n, 5) for n in LOOKBACKS]
    assert all(p["passed"] for p in parity)
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), hardware=info, model=engine.metadata,
                  protocol_sha256=PLAN, reference_sha256=ARCHIVE, issued_at=ISSUE, parity=parity,
                  scripts={p.name: sha(p) for p in (Path(__file__), HERE/"engine.py", HERE/"engine_cached.py",
                                                   HERE/"engine_static.py", HERE/"series_20_paths.py")},
                  warmups=[], rows=[])
    dest.mkdir(parents=True, exist_ok=False)
    (dest/"samples").mkdir()
    for filename, meta, ctx, reference, digest in jobs:
        n, asset = meta["lookback"], meta["asset"]
        if asset == ASSETS[0]:
            _, warm = timed_sample(engine, ctx, meta)
            report["warmups"].append(dict(asset=asset, lookback=n, **warm))
        closes, timing = timed_sample(engine, ctx, meta)
        target = dest/"samples"/filename
        with target.open("xb") as stream:
            np.savez_compressed(stream, closes=closes, metadata=json.dumps(meta))
        saved = read_sample(target, meta)
        np.testing.assert_array_equal(saved, closes)
        anchor = float(ctx.close.iloc[-1])
        diff = np.abs(saved-reference)
        stats = dict(asset=asset, lookback=n, seed=meta["seed"], context_sha256=meta["context"],
                     file="samples/"+filename, sha256=sha(target), reference_sha256=digest,
                     anchor=anchor, endpoint=distribution(saved, anchor),
                     reference_endpoint=distribution(reference, anchor),
                     changed_closes=int(np.count_nonzero(diff)), max_abs_diff=float(diff.max()),
                     endpoint_mean_delta=float((saved[:, -1]-reference[:, -1]).mean()), **timing)
        report["rows"].append(stats)
        print(asset, n, round(timing["seconds"], 3), "s", stats["changed_closes"], "changed closes", flush=True)
    # Different GPU kernels or random number streams may diverge even after same-device parity.
    report["passed"] = True
    report["exact_archive_match"] = all(r["changed_closes"] == 0 for r in report["rows"])
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    with (dest/"report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print("Smoke passed. Exact archive match:", report["exact_archive_match"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("rocm", "cuda"), default="rocm")
    parser.add_argument("--out", type=Path, required=True, help="New directory outside the outputs archive")
    args = parser.parse_args()
    run(args.backend, args.out)
