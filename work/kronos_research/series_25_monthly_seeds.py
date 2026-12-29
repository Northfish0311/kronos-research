"""Study 25. Compare three seeds and their pooled mean at fixed monthly dates."""
from pathlib import Path
from math import sqrt

import numpy as np
import pandas as pd

from series_common import load, save, sha
from series_20_history import subsets
from series_25_paths import BASE, ORIGINAL, PLAN, SPEC, LOOKBACKS, jobs, read_sample

METHODS = ("s0", "s1", "s2", "pooled3")
PAIRS = (("pool400", "flat"), ("pool1024", "flat"), ("pool1024", "pool400"),
         ("pool400", "orig400"), ("pool1024", "orig1024"),
         ("orig400", "flat"), ("orig1024", "flat"))
REPS, SEED = 10000, 20261229


def source_panel():
    path = ORIGINAL/"windows.csv"
    original = load(ORIGINAL/"verification.json")
    assert original["passed"] and sha(path) == original["files"][path.name]
    p = pd.read_csv(path, parse_dates=["issued_at","due"], float_precision="round_trip")
    assert len(p) == 116 and p.issued_at.nunique() == 58
    assert p.groupby("issued_at").asset.nunique().eq(2).all()
    assert (p.due-p.issued_at).eq(pd.Timedelta(hours=120)).all()
    assert p[["anchor","entry","actual"]].gt(0).all().all()
    np.testing.assert_allclose(p.short_pct, 100*(.9995*.999-p.actual/p.entry*1.0005*1.001),
                               rtol=0, atol=1e-10)
    return p.set_index(["asset","issued_at"], verify_integrity=True)


def recover(info):
    old = load(ORIGINAL/"inference.json")
    assert info["archive"] == SPEC["archive"] and info["protocol"] == PLAN
    assert info["source"] == sha(Path(__file__).with_name("series_25_paths.py"))
    assert info["model"] == old["model"] and info["engine"] == old["engine"]
    for name, digest in info["engine"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    assert [(p["start_length"],p["steps"],p["passed"]) for p in info["parity"]] == [
        (400,5,True), (1024,5,True)]
    src = source_panel()
    records, files = {}, []
    for batch, path, meta, ctx in jobs():
        a, t, n = meta["asset"], pd.Timestamp(meta["issued_at"]), meta["lookback"]
        key = (a,t,n)
        price = float(read_sample(path,meta)[:,-1].mean())
        if batch == 0:
            r = src.loc[a,t]
            assert key not in records and ctx.close.iloc[-1] == r.anchor
            assert abs(r["raw"+str(n)] - price) < 1e-8
            records[key] = dict(asset=a, issued_at=t, due=r.due, lookback=n,
                                overlap_16_18=r.overlap_16_18, overlap_09=r.overlap_09,
                                seen_03=r.seen_03, anchor=r.anchor, entry=r.entry, actual=r.actual,
                                short_pct=r.short_pct)
        else:
            files.append(dict(file=path.name, sha256=sha(path)))
        assert f"s{batch}" not in records[key]
        records[key][f"s{batch}"] = price
    assert files == info["files"] and len(files) == 464
    assert {p.name for p in (BASE/"samples").glob("*.npz")} == {f["file"] for f in files}
    w = pd.DataFrame(records.values()).sort_values(["issued_at","asset","lookback"]).reset_index(drop=True)
    assert len(w) == 232 and w.notna().all().all()
    return combine(w)


def combine(w):
    p = w[["s0","s1","s2"]]
    assert np.isfinite(p).all().all() and p.gt(0).all().all()
    signs = np.sign(p.sub(w.anchor,axis=0))
    w["pooled3"] = p.mean(axis=1)
    w["disagreement"] = signs.nunique(axis=1).gt(1).astype(int)
    w["changed"] = np.sign(w.pooled3-w.anchor).ne(signs.s0).astype(int)
    w["down_votes"] = signs.lt(0).sum(axis=1)
    assert w.changed.le(w.disagreement).all()
    return w


def ape(price, actual):
    return 100*(price-actual).abs()/actual


def correct(d, price):
    return (price-d.anchor)*(d.actual-d.anchor) > 0


def score(d, method):
    price = d[method]
    flat, err = ape(d.anchor,d.actual), ape(price,d.actual)
    down, hit = price < d.anchor, correct(d, price)
    net = d.short_pct[down]
    return dict(method=method, dates=len(d), flat_mape=flat.mean(), mape=err.mean(),
                delta_pp=(err-flat).mean(), wins_vs_flat=(err<flat).sum(), hits=hit.sum(),
                actual_down=(d.actual<d.anchor).sum(), down_signals=down.sum(),
                down_hits=hit[down].sum(), wins=(net>0).sum(), mean_net_pct=net.mean(),
                per_date_pct=net.sum()/len(d), always_short_pct=d.short_pct.mean())


def stability(d):
    p = d[["s0","s1","s2"]]
    span = 100*(p.max(axis=1)-p.min(axis=1))/d.anchor
    old, new = d.s0<d.anchor, d.pooled3<d.anchor
    a, b = correct(d,d.s0), correct(d,d.pooled3)
    return dict(dates=len(d), disagreement=d.disagreement.sum(), changed=d.changed.sum(),
                all_down=(d.down_votes==3).sum(), all_up=p.gt(d.anchor,axis=0).all(axis=1).sum(),
                retained_down=(old&new).sum(), added_down=(~old&new).sum(), removed_down=(old&~new).sum(),
                gained_hits=(b&~a).sum(), lost_hits=(a&~b).sum(),
                median_range_pp=span.median(), max_range_pp=span.max())


def stress(d, method):
    # Restricted to all 58 and the non-overlap 46. The smaller slices may have few trades.
    net = d.short_pct[d[method]<d.anchor].sort_values(ascending=False).to_numpy()
    n = len(net)
    assert n>5 and net.min()<0 and net.std(ddof=1)>0
    extra = 2*net.min()
    return dict(method=method, trades=n, net_pct=net.mean(), worst_pct=net.min(),
                drop1_pct=net[1:].mean(), drop5_pct=net[5:].mean(),
                add_loss_pct=(net.sum()+extra)/(n+1), both_pct=(net[5:].sum()+extra)/(n-4),
                t_naive=net.mean()*sqrt(n)/net.std(ddof=1))


def paired(d):
    short, long = [d[d.lookback==n].set_index("issued_at").sort_index() for n in LOOKBACKS]
    common = ["due","anchor","entry","actual","short_pct"]
    pd.testing.assert_frame_equal(short[common], long[common], check_exact=True)
    assert short.index.is_unique
    prices = dict(flat=short.anchor, pool400=short.pooled3, pool1024=long.pooled3,
                  orig400=short.s0, orig1024=long.s0)
    errors = {key:ape(price, short.actual) for key,price in prices.items()}
    hits = {key:correct(short,price) for key,price in prices.items()}
    # Use the same month indices on both sides, across comparisons and across assets.
    idx = np.random.default_rng(SEED).integers(0,len(short),size=(REPS,len(short)))
    for left,right in PAIRS:
        delta = (errors[left]-errors[right]).to_numpy()
        lo, hi = np.quantile(delta[idx].mean(axis=1), [.025,.975])
        yield dict(left=left, right=right, dates=len(delta), delta_pp=delta.mean(),
                   low_pp=lo, high_pp=hi, smaller_error=(delta<0).sum(), larger_error=(delta>0).sum(),
                   gained_hits=None if right=="flat" else (hits[left]&~hits[right]).sum(),
                   lost_hits=None if right=="flat" else (~hits[left]&hits[right]).sum())


def evaluate(w):
    scores, flips, pairs, costs = [], [], [], []
    for i,(name,x) in enumerate(subsets(w)):
        assert len(x)==4*x.issued_at.nunique()
        if i<4:
            assert x.issued_at.nunique()==(58,46,14,12)[i]
        for asset,z in x.groupby("asset"):
            if i<4:
                pairs.extend(dict(group=name,asset=asset,**row) for row in paired(z))
            for n,d in z.groupby("lookback"):
                key = dict(group=name,asset=asset,lookback=n)
                assert d.issued_at.nunique()==len(d)==x.issued_at.nunique()
                flips.append(dict(**key,**stability(d)))
                for method in METHODS:
                    scores.append(dict(**key,**score(d,method)))
                    if i<2:
                        costs.append(dict(**key,**stress(d,method)))
    assert tuple(map(len,(scores,flips,pairs,costs))) == (144,36,56,32)
    p = pd.DataFrame(pairs).astype({"gained_hits":"Int64","lost_hits":"Int64"})
    return {"windows.csv":w, "scores.csv":pd.DataFrame(scores), "stability.csv":pd.DataFrame(flips),
            "paired.csv":p, "stress.csv":pd.DataFrame(costs)}


def main():
    info = load(BASE/"inference.json")
    tables = evaluate(recover(info))
    save(BASE.name, __file__, tables, {"samples.json":info["files"]},
         dict(protocol_sha256=PLAN, inference_sha256=sha(BASE/"inference.json"),
              derived_from={"20_history":SPEC["source"]}, matched=232,
              additional_batches=464, total_batches=696, paths_per_batch=64,
              dates=58, no_16_18=46, bootstrap_draws=REPS, bootstrap_seed=SEED))
    s = tables["scores.csv"]
    print(s[(s.group=="no_16_18")&s.method.isin(["s0","pooled3"])].to_string(index=False))


if __name__ == "__main__":
    main()
