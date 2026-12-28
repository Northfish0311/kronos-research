"""Retrospective, symmetric hourly excursions after the frozen H120 forecasts."""
import hashlib
import numpy as np
import pandas as pd

from series_common import ASSETS, DIR, frames, load, save, sha

DEST = "19_excursions"
PLAN = DIR / DEST / "protocol.json"
H = pd.Timedelta(hours=1)
LEVELS = (1, 2, 3, 5)
# An isolated replay may regenerate its source tables with native line endings.
PANELS = (
    ("early", "18_replication", 28, "052ae111310a29a173ff91bd828ec69fc598b6e68a19084e673f77027759d33f"),
    ("recent", "16_context", 25, "c6a31eda9198debe1af445f9ada90d616c08ab6f500382a247016c8d0919129b"),
)


def signals():
    parts = []
    for phase, source, dates, expected in PANELS:
        path = DIR / source / "windows.csv"
        manifest = load(path.with_name("verification.json"))
        assert manifest["passed"] and sha(path) == manifest["files"][path.name]
        assert hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected
        x = pd.read_csv(path, parse_dates=["issued_at", "due"], float_precision="round_trip")
        x = x.rename(columns={"flat": "anchor"})
        assert len(x) == 2*dates and x.issued_at.nunique() == dates
        assert x.groupby("issued_at").asset.apply(set).map(lambda a: a == set(ASSETS)).all()
        assert x.due.eq(x.issued_at + 120*H).all()
        assert x.raw1024.gt(0).all() and np.isfinite(x.raw1024).all() and x.raw1024.ne(x.anchor).all()
        x["phase"], x["source"] = phase, source
        x["direction"] = np.where(x.raw1024 < x.anchor, "down", "up")
        parts.append(x[["phase", "source", "asset", "issued_at", "due", "direction",
                        "anchor", "raw1024", "actual"]])
    w = pd.concat(parts, ignore_index=True)
    assert not w.duplicated(["issued_at", "asset"]).any()
    assert w.issued_at.drop_duplicates().diff().dropna().ge(120*H).all()
    return w


def first(mask):
    hits = np.flatnonzero(mask)
    return 1 + int(hits[0]) if len(hits) else 0


def order(a, f):
    if a == f:
        return "same_bar" if a else "neither"
    return "adverse_first" if a and (not f or a < f) else "favorable_first"


def excursion(direction, reference, highs, lows):
    """Compare levels by integer cross products. Keep both touched times even on ties."""
    assert direction in ("down", "up") and len(highs) == len(lows) == 119
    prices = np.r_[reference, highs, lows]
    assert np.isfinite(prices).all() and (prices > 0).all() and (highs >= lows).all()
    cents = np.rint(100*prices).astype(np.int64)
    np.testing.assert_allclose(prices, cents/100, atol=1e-9, rtol=0)
    ref = cents[0]
    rise = cents[1:120] - ref
    fall = ref - cents[120:]
    adverse, favorable = (rise, fall) if direction == "down" else (fall, rise)
    result = {}
    for key, values in (("mae", adverse), ("mfe", favorable)):
        peak = max(0, int(values.max()))
        result[key+"_pct"] = 100*peak / ref
        result[key+"_h"] = first(values == peak) if peak else 0
    for k in LEVELS:
        a, f = first(100*adverse >= k*ref), first(100*favorable >= k*ref)
        result[f"adverse_{k}pct_h"] = a
        result[f"favorable_{k}pct_h"] = f
        result[f"order_{k}pct"] = order(a, f)
    return result


def observe(row, data):
    t = row.issued_at
    grid = pd.date_range(start=t+H, periods=119, freq="h")
    path = data.loc[grid]
    assert path.index.equals(grid) and grid[-1]+H == row.due
    assert data.loc[t-H, "close"] == row.anchor and path.close.iloc[-1] == row.actual
    ref = float(data.loc[t, "close"])
    sign = -1 if row.direction == "down" else 1
    result = dict(phase=row.phase, source=row.source, asset=row.asset, issued_at=t, due=row.due,
                  direction=row.direction, anchor=row.anchor, raw1024=row.raw1024, reference=ref,
                  actual=row.actual, high=path.high.max(), low=path.low.min(),
                  anchor_pct=100*(row.actual/row.anchor-1), reference_pct=100*(row.actual/ref-1),
                  anchor_hit=int(sign*(row.actual-row.anchor) > 0),
                  reference_hit=int(sign*(row.actual-ref) > 0))
    result.update(excursion(row.direction, ref, path.high.to_numpy(), path.low.to_numpy()))
    assert -result["mae_pct"]-1e-10 <= sign*result["reference_pct"] <= result["mfe_pct"]+1e-10
    return result


def summarize(windows):
    scores, touches = [], []
    for phase, part in [("combined", windows), *windows.groupby("phase")]:
        for asset, group in [("ALL", part), *part.groupby("asset")]:
            for direction, d in [("ALL", group), *group.groupby("direction")]:
                meta = dict(phase=phase, asset=asset, direction=direction, n=len(d),
                            dates=d.issued_at.nunique(), anchor_hits=int(d.anchor_hit.sum()),
                            reference_hits=int(d.reference_hit.sum()))
                report = meta.copy()
                for col in ("mae_pct", "mfe_pct"):
                    x = d[col]
                    report.update({"mean_"+col:x.mean(), "median_"+col:x.median(),
                                   "p90_"+col:x.quantile(.90), "max_"+col:x.max()})
                scores.append(report)
                for k in LEVELS:
                    a, f = d[f"adverse_{k}pct_h"] > 0, d[f"favorable_{k}pct_h"] > 0
                    seq = d[f"order_{k}pct"]
                    counts = {key:int((seq == key).sum()) for key in
                              ("adverse_first", "favorable_first", "same_bar", "neither")}
                    assert sum(counts.values()) == len(d) and counts["neither"] == (~a & ~f).sum()
                    assert a.equals(d.mae_pct >= k) and f.equals(d.mfe_pct >= k)
                    touches.append(dict(**meta, threshold_pct=k, adverse=int(a.sum()),
                                        favorable=int(f.sum()), both=int((a & f).sum()),
                                        adverse_only=int((a & ~f).sum()), favorable_only=int((f & ~a).sum()),
                                        **counts, adverse_on_anchor_hit=int((a & d.anchor_hit.eq(1)).sum())))
    return pd.DataFrame(scores), pd.DataFrame(touches)


def run():
    assert sha(PLAN) == "89c5d8297dceee00ccad8cb3788c21e7db42d5ecd30cc170d8c5769c9a2105bb"
    data = frames()
    windows = pd.DataFrame([observe(r, data[r.asset]) for r in signals().itertuples(index=False)])
    scores, touches = summarize(windows)
    assert (len(windows), len(scores), len(touches)) == (106, 27, 108)
    save(DEST, __file__, {"windows.csv": windows, "scores.csv": scores, "first_touch.csv": touches},
         {}, dict(protocol_sha256=sha(PLAN), sources=load(PLAN)["sources"], matched=106, dates=53,
                  levels_pct=list(LEVELS), reference_h=1, horizon_h=120, bars_per_window=119))
    print(scores.query("phase=='combined'").round(5).to_string(index=False))
    print(touches.query("asset=='ETHUSDT' and direction=='down'").to_string(index=False))


if __name__ == "__main__":
    run()
