"""Diagnostic of ETH directional and magnitude ranks on the frozen H120 panel."""
from decimal import Decimal
from hashlib import sha256

import numpy as np
import pandas as pd

from series_common import DIR, load, save, sha


DEST = "22_strength"
PLAN = DIR / DEST / "protocol.json"
SOURCE = DIR / "21_barriers"
CONTEXTS = ("raw400", "raw1024")
SCREENS = (0, 10, 30)
OMIT = pd.Timestamp("2026-01-29", tz="UTC")


def hold_panel(plan):
    manifest = load(SOURCE/"verification.json")
    path = SOURCE/"windows.csv"
    assert manifest["passed"] and sha(path) == manifest["files"][path.name]
    # Replaying 21 on a different platform can change CSV line endings and its manifest.
    assert sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == plan["hold_source_sha256_lf"]
    source = pd.read_csv(path, parse_dates=["issued_at", "due"], float_precision="round_trip")
    hold = source[source.rule == "hold"].drop(columns="rule")
    assert len(hold) == 106 and hold.hour.eq(120).all() and hold.event.eq("expiry").all()
    low, high = [hold[hold.bound == b].drop(columns="bound").reset_index(drop=True)
                 for b in ("conservative", "favorable")]
    pd.testing.assert_frame_equal(low, high, check_exact=True)
    assert low.groupby("phase").size().to_dict() == {"early":28, "recent":25}
    assert low.issued_at.diff().dropna().ge(pd.Timedelta(hours=120)).all()
    assert low.due.eq(low.issued_at + pd.Timedelta(hours=120)).all()
    assert low.exit.eq(low.actual).all() and low.issued_at.dt.normalize().eq(OMIT).sum() == 1
    net = 100*(.9995*.999 - low.actual/low.entry*1.0005*1.001)
    np.testing.assert_allclose(net, low.net_pct, atol=1e-10, rtol=0)
    return low


def short(anchor, price, bp):
    p, q = Decimal(str(anchor)), Decimal(str(price))
    return 10000*(p-q) > bp*p


def decisions(panel):
    rows = []
    for r in panel.itertuples(index=False):
        for signal in CONTEXTS:
            p = getattr(r, signal)
            selected = {f"short_{bp}bp":short(r.anchor, p, bp) for bp in SCREENS}
            rows.append(dict(phase=r.phase, issued_at=r.issued_at, due=r.due, signal=signal,
                             anchor=r.anchor, prediction=p, entry=r.entry, actual=r.actual,
                             predicted_pct=100*(p/r.anchor-1), actual_pct=100*(r.actual/r.anchor-1),
                             hit=int((p-r.anchor)*(r.actual-r.anchor)>0), net_pct=r.net_pct, **selected))
    w = pd.DataFrame(rows)
    assert len(w) == 106 and w.groupby("issued_at").signal.nunique().eq(2).all()
    assert (w.short_30bp <= w.short_10bp).all() and (w.short_10bp <= w.short_0bp).all()
    assert w.short_0bp.eq(w.prediction < w.anchor).all()
    return w


def spearman(x, y):
    # Rank ties, including binary outcomes, receive their mean ranks.
    if x.nunique() < 2 or y.nunique() < 2:
        return None
    return x.rank(method="average").corr(y.rank(method="average"))


def correlations(d, group):
    p, y = d.predicted_pct, d.actual_pct
    return dict(group=group, n=len(d), hits=int(d.hit.sum()),
                signed_vs_signed=spearman(p, y), signed_vs_up=spearman(p, y > 0),
                size_vs_size=spearman(p.abs(), y.abs()), size_vs_hit=spearman(p.abs(), d.hit),
                decline_vs_net=spearman(-p, d.net_pct) if group=="down" else None)


def score(d, bp):
    take = d[f"short_{bp}bp"]
    active = d[take]
    assert len(active) >= 2
    x = active.net_pct
    best = x.idxmax()
    dropped = x.drop(index=best)
    keep = d.issued_at.dt.normalize().ne(OMIT)
    scheduled = d.net_pct.where(take, 0.)
    return dict(threshold_bp=bp, dates=len(d), trades=len(x), coverage_pct=100*take.mean(),
                down_hits=int(active.hit.sum()), hit_pct=100*active.hit.mean(),
                wins=int((x>0).sum()), win_pct=100*(x>0).mean(), mean_net_pct=x.mean(),
                per_date_pct=scheduled.mean(), best_at=d.loc[best, "issued_at"], best_pct=x.loc[best],
                drop_best_pct=dropped.mean(), drop_best_per_date_pct=dropped.sum()/(len(d)-1),
                without_jan29_pct=scheduled[keep].mean())


def summarize(windows):
    rows, ranks = [], []
    for phase, part in [*windows.groupby("phase"), ("combined", windows)]:
        for signal, d in part.groupby("signal", sort=False):
            meta = dict(phase=phase, signal=signal)
            for bp in SCREENS:
                rows.append(dict(**meta, **score(d, bp)))
            for group, x in (("all", d), ("down", d[d.short_0bp])):
                ranks.append(dict(**meta, **correlations(x, group)))
    scores = pd.DataFrame(rows)
    base = scores[scores.threshold_bp.eq(0)].reset_index(drop=True)
    previous = pd.read_csv(SOURCE/"scores.csv")
    ref = previous[(previous.rule=="hold") & (previous.bound=="conservative")
                   & previous.signal.isin(CONTEXTS)].set_index(["phase", "signal"])
    keys = ["dates", "trades", "coverage_pct", "down_hits", "wins",
            "mean_net_pct", "per_date_pct", "drop_best_pct"]
    pd.testing.assert_frame_equal(base.set_index(["phase", "signal"])[keys].sort_index(),
                                  ref[keys].sort_index(), rtol=0, atol=1e-10)
    assert len(scores)==18 and len(ranks)==12
    return scores, pd.DataFrame(ranks)


def run():
    assert sha(PLAN) == "0f684f7f825736df9b26e465dfc93c7759a6f6a73647c6435425ba6a21093d9b"
    for bp in SCREENS:
        assert not short(10000, 10000-bp, bp) and short(10000, 10000-bp-.001, bp)
    plan = load(PLAN)
    windows = decisions(hold_panel(plan))
    scores, ranks = summarize(windows)
    save(DEST, __file__, {"windows.csv":windows, "scores.csv":scores, "ranks.csv":ranks}, {},
         dict(protocol_sha256=sha(PLAN), derived_from=plan["source"], dates=53, matched=53,
              forecasts=len(windows), threshold_bp=list(SCREENS), asset="ETHUSDT", delay_h=1, horizon_h=120))
    print(scores.round(5).to_string(index=False))
    print(ranks.round(5).to_string(index=False))


if __name__ == "__main__":
    run()
