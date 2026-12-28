"""Compare matched unscaled and fixed-scale H120 endpoints. No GPU needed."""
from pathlib import Path
import numpy as np
import pandas as pd
from series_common import ASSETS, DIR, load, save, sha
from series_16_paths import BASE, PLAN, inputs, read

METHODS = ("flat", "raw400", "raw1024", "fixed400", "fixed1024", "blend")


def collect():
    run = load(BASE/"inference.json")
    assert run["source"] == sha(Path(__file__).with_name("series_16_paths.py"))
    assert run["protocol"] == PLAN and run["parity"]["passed"]
    assert run["parity"]["start_length"] == 1024
    files = {f["file"]:f["sha256"] for f in run["files"]}
    assert len(files) == len(run["files"]) == 50
    rows = []
    for path, meta, split, ctx, anchor, short, y in inputs():
        assert sha(path) == files[path.name]
        long = read(path, meta)
        assert not np.array_equal(short, long)
        t = pd.Timestamp(meta["issued_at"])
        assert anchor == ctx.close.iloc[-1] and y[-1] != anchor
        s, l = short[:, -1].mean(), long[:, -1].mean()
        rows.append(dict(issued_at=t, split=split, asset=meta["asset"], first_open=ctx.timestamp.iloc[0],
                         due=t+pd.Timedelta(hours=120), actual=y[-1], flat=anchor, raw400=s, raw1024=l,
                         fixed400=(anchor+s)/2, fixed1024=(anchor+l)/2, blend=anchor*.5+(s+l)*.25,
                         seed=meta["seed"], original=meta["original"]))
    windows = pd.DataFrame(rows)
    assert len(windows)==50 and windows.groupby("issued_at").asset.apply(set).map(lambda x:x==set(ASSETS)).all()
    previous = pd.read_csv(DIR/"09_probability/windows.csv",parse_dates=["issued_at","due"])
    x = windows.merge(previous.query("phase=='recent'"),on=["asset","issued_at","due","split"],validate="one_to_one")
    assert len(x)==50 and x["flat"].equals(x.anchor) and x.actual.equals(x.exit)
    return windows, run["files"]


def summarize(table):
    scores = []
    for split, subset in [("combined", table), *table.groupby("split")]:
        for asset in ["ALL", *ASSETS]:
            d = subset if asset=="ALL" else subset[subset.asset==asset]
            assert d.groupby("issued_at").size().eq(2 if asset=="ALL" else 1).all()
            losses = 100*d[list(METHODS)].div(d.actual,axis=0).sub(1).abs()
            daily = losses.groupby(d.issued_at).mean()
            idx = np.random.default_rng(20261228).integers(len(daily),size=(10000,len(daily)))
            for name in METHODS:
                ref = "fixed400" if name.startswith("fixed") or name=="blend" else "raw400"
                delta = (daily[name]-daily[ref]).to_numpy()
                lo,hi = np.percentile(delta[idx].mean(axis=1),[2.5,97.5])
                omit = (delta.sum()-delta)/(len(delta)-1)
                change = d[name]-d["flat"]
                scores.append(dict(split=split, asset=asset, n=len(d), dates=len(daily), method=name,
                    mape=daily[name].mean(), vs_flat_pp=(daily[name]-daily["flat"]).mean(),
                    reference=ref, delta_pp=delta.mean(),lo=lo,hi=hi,omit_min=omit.min(),omit_max=omit.max(),
                    better=int((delta< -1e-12).sum()),worse=int((delta>1e-12).sum()),
                    hits=int((change*(d.actual-d["flat"])>0).sum()),abstain=int((change==0).sum()),
                    mean_abs_move_pct=100*(change/d["flat"]).abs().mean()))
    return pd.DataFrame(scores)


def run():
    windows, samples = collect()
    scores = summarize(windows)
    assert len(scores)==54
    save("16_context",__file__,{"windows.csv":windows,"scores.csv":scores},{"samples.json":samples},
         dict(protocol_sha256=PLAN, derived_from=load(BASE/"protocol.json")["source"], matched=len(samples),
              inference_sha256=sha(BASE/"inference.json"), paths=64, dates=25, contexts=[400,1024]))
    print(scores.query("asset=='ALL' or split=='combined' and method in ['raw400','raw1024']").round(6).to_string(index=False))


if __name__ == "__main__":
    run()
