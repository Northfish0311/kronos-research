"""Study 23. Replay three matched ETH forecasts per date, plus five near-zero diagnostics."""
from pathlib import Path

import numpy as np
import pandas as pd

from series_common import DIR, load, save, sha
from series_23_paths import BASE, PLAN, jobs, read

METHODS = ("flat", "raw400", "s0", "s1", "s2", "pooled3")
PAIRS = (("s0", "flat"), ("pooled3", "flat"), ("pooled3", "raw400"), ("pooled3", "s0"))
BOOT_SEED, REPS = 20261229, 10000


def recover(info):
    assert info["protocol"] == PLAN and info["source"] == sha(Path(__file__).with_name("series_23_paths.py"))
    bench = DIR/"16_context/cache_benchmark.json"
    assert info["benchmark"] == sha(bench) and info["gpu"] == load(bench)["gpu"]
    assert info["model"] == load(DIR/"18_replication/inference.json")["model"]
    parity = info["parity"]
    assert parity["passed"] and (parity["start_length"], parity["steps"]) == (1024, 5)
    short = pd.read_csv(DIR/"22_strength/windows.csv", parse_dates=["issued_at", "due"],
                        float_precision="round_trip")
    short = short[short.signal == "raw400"].set_index("issued_at", verify_integrity=True)
    assert len(short) == 53
    records, files = {}, []
    for row, batch, path, meta, _ in jobs():
        t = row.issued_at
        prediction = float(read(path, meta)[:, -1].mean())
        if batch == 0:
            assert t not in records and abs(row.prediction - prediction) < 1e-8
            previous = short.loc[t]
            fields = ("phase", "due", "anchor", "entry", "actual", "net_pct")
            assert all(previous[k] == getattr(row, k) for k in fields)
            records[t] = dict(phase=row.phase, issued_at=t, due=row.due, anchor=row.anchor,
                              entry=row.entry, actual=row.actual, net_pct=row.net_pct,
                              raw400=previous.prediction)
        else:
            files.append(dict(file=path.name, sha256=sha(path)))
        key = f"s{batch}"
        assert key not in records[t]
        records[t][key] = prediction
    assert len(files) == 116 and files == info["files"]
    assert {p.name for p in (BASE/"samples").glob("*.npz")} == {f["file"] for f in files}
    w = pd.DataFrame(records.values()).sort_values("issued_at").reset_index(drop=True)
    assert w.groupby("phase").size().to_dict() == {"early":28, "recent":25}
    assert w[["s0", "s1", "s2"]].notna().all().all()
    near = (100*(w.s0/w.anchor-1)).abs() <= .30
    assert near.sum() == 5 and all(w[k].notna().equals(near) for k in ("s3", "s4"))
    np.testing.assert_allclose(w.net_pct, 100*(.9995*.999 - w.actual/w.entry*1.0005*1.001),
                               rtol=0, atol=1e-10)
    for n in (3, 5):
        prices = w[[f"s{i}" for i in range(n)]].dropna()
        signs = np.sign(prices.sub(w.anchor.loc[prices.index], axis=0))
        w[f"pooled{n}"] = prices.mean(axis=1)
        w[f"flipped{n}"] = signs.nunique(axis=1).gt(1).astype("Int64")
        w[f"down{n}"] = signs.lt(0).sum(axis=1).astype("Int64")
    return w


def score(d, phase):
    errors, hits, summaries = {}, {}, []
    for name in METHODS:
        pred = d.anchor if name == "flat" else d[name]
        errors[name] = 100*(pred/d.actual-1).abs()
        hits[name] = ((pred-d.anchor)*(d.actual-d.anchor) > 0).astype(int)
        down = pred < d.anchor
        net = d.net_pct[down]
        summaries.append(dict(phase=phase, method=name, dates=len(d), mape=errors[name].mean(),
                              hits=None if name=="flat" else hits[name].sum(), down_signals=len(net),
                              down_hits=hits[name][down].sum(), short_wins=(net>0).sum(),
                              mean_short_pct=net.mean(), per_date_pct=net.sum()/len(d)))
    return summaries, errors, hits


def paired(d, phase, errors, hits, rng):
    # Resample entire dates, never individual paths. Intervals are descriptive.
    draws = rng.integers(len(d), size=(REPS, len(d)))
    for method, reference in PAIRS:
        delta = errors[method] - errors[reference]
        lo, hi = np.quantile(delta.to_numpy()[draws].mean(axis=1), [.025, .975])
        decision = hits[method] - hits[reference] if reference != "flat" else None
        yield dict(phase=phase, method=method, reference=reference, dates=len(d),
                   mape_diff_pp=delta.mean(), lower_pp=lo, upper_pp=hi,
                   smaller_error=(delta<0).sum(), larger_error=(delta>0).sum(),
                   gained_hits=None if decision is None else (decision>0).sum(),
                   lost_hits=None if decision is None else (decision<0).sum())


def stability(d, phase):
    near = d.s3.notna()
    prior = d.s0 < d.anchor
    for group, subset, n in (("all", d, 3), ("prior_down", d[prior], 3),
                             ("prior_up", d[d.s0>d.anchor], 3), ("far", d[~near], 3),
                             ("near", d[near], 3), ("near", d[near], 5)):
        if not len(subset):
            continue
        g = subset
        prices = g[[f"s{i}" for i in range(n)]]
        assert prices.notna().all().all()
        span = 100*(prices.max(axis=1)-prices.min(axis=1))/g.anchor
        signs = np.sign(prices.sub(g.anchor, axis=0))
        old = np.sign(g.s0-g.anchor)
        pool = np.sign(g[f"pooled{n}"]-g.anchor)
        yield dict(phase=phase, group=group, batches=n, dates=len(g),
                   disagreement=g[f"flipped{n}"].sum(), all_down=(signs==-1).all(axis=1).sum(),
                   all_up=(signs==1).all(axis=1).sum(), changed=(old!=pool).sum(),
                   retained_down=((old<0)&(pool<0)).sum(), added_down=((old>=0)&(pool<0)).sum(),
                   median_range_pp=span.median(), max_range_pp=span.max())


def evaluate(w):
    scores, pairs, flips = [], [], []
    rng = np.random.default_rng(BOOT_SEED)
    for phase in ("early", "recent", "combined"):
        d = w if phase == "combined" else w[w.phase == phase]
        rows, errors, hits = score(d, phase)
        scores.extend(rows)
        pairs.extend(paired(d, phase, errors, hits, rng))
        flips.extend(stability(d, phase))
    s = pd.DataFrame(scores).astype({"hits":"Int64"})
    p = pd.DataFrame(pairs).astype({"gained_hits":"Int64", "lost_hits":"Int64"})
    assert len(s)==18 and len(p)==12
    return {"windows.csv":w, "scores.csv":s, "paired.csv":p, "stability.csv":pd.DataFrame(flips)}


def main():
    info = load(BASE/"inference.json")
    w = recover(info)
    tables = evaluate(w)
    save(BASE.name, __file__, tables, {"samples.json":info["files"]},
         dict(protocol_sha256=PLAN, derived_from={"22_strength":load(BASE/"protocol.json")["source"]},
              inference_sha256=sha(BASE/"inference.json"), asset="ETHUSDT", horizon_h=120,
              matched=53, additional_batches=116, total_batches=169, paths_per_batch=64,
              bootstrap_draws=REPS, bootstrap_seed=BOOT_SEED))
    for name in ("scores.csv", "paired.csv", "stability.csv"):
        print(tables[name].query("phase=='combined'").to_string(index=False))


if __name__ == "__main__":
    main()
