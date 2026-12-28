"""Spot-only, maturity-gated expected-value screens on the original study 09 paths."""
import numpy as np
import pandas as pd

from series_common import ASSETS, DIR, load, save, sha
from series_09_probability import read_windows, SLIP, FEE

DEST = "13_ev"
PLAN = DIR / DEST / "protocol.json"
RULES = ("cash", "all", "high", "fixed_bin", "live_all", "live_gross", "live_net")
HISTORY_WEIGHT = 10


def net(ratio, multiple):
    fee, slip = multiple * FEE, multiple * SLIP
    return 100 * (ratio * (1-slip) * (1-fee) / ((1+slip) * (1+fee)) - 1)


def predict(history, signal):
    assert len(history) and history.groupby("issued_at").size().eq(2).all()
    subset = history[history.signal == signal]
    fixed = subset[subset.split == "train"]
    prior = history.net_pct.mean()
    total = len(subset) + HISTORY_WEIGHT
    estimate = (subset.net_pct.sum() + HISTORY_WEIGHT * prior) / total
    estimate_gross = (subset.gross.sum() + HISTORY_WEIGHT * history.gross.mean()) / total
    assert np.isclose(net(1 + estimate_gross / 100, 1), estimate, atol=1e-10, rtol=0)
    return dict(dates=history.issued_at.nunique(), last_due=history.due.max(), group_n=len(subset),
                group_positive=int((subset.net_pct > 0).sum()), unconditional=prior, expected=estimate,
                expected_gross=estimate_gross, cash=False, all=True, high=signal == "high",
                fixed_bin=bool(len(fixed) and fixed.net_pct.mean() > 0), live_all=prior > 0,
                live_gross=estimate_gross > 0, live_net=estimate > 0)


def walk(source):
    source = source.copy()
    source["gross"] = net(source.exit/source.entry, 0)
    source["double_cost"] = net(source.exit/source.entry, 2)
    np.testing.assert_allclose(net(source.exit/source.entry, 1), source.net_pct, atol=1e-10, rtol=0)
    result = []
    for phase, block in source.groupby("phase"):
        for t, pair in block[block.split != "train"].groupby("issued_at"):
            assert len(pair) == 2 and pair.asset.nunique() == 2
            hist = block[block.due <= t]
            assert hist.due.max() <= t and hist.issued_at.max() < t
            for row in pair.itertuples(index=False):
                pred = predict(hist, row.signal)
                result.append(dict(issued_at=t, phase=phase, split=row.split, asset=row.asset, signal=row.signal,
                                   **pred, entry=row.entry, exit=row.exit, gross=row.gross, net_pct=row.net_pct,
                                   double_cost=row.double_cost))
    return pd.DataFrame(result)


def summarize(windows):
    scores, pairs = [], []
    for phase, block in windows.groupby("phase"):
        groups = [("combined", block)]
        if phase == "recent":
            groups.extend(block.groupby("split"))
        for split, subset in groups:
            for asset in ["ALL", *ASSETS]:
                d = subset if asset == "ALL" else subset[subset.asset == asset]
                assert d.groupby("issued_at").size().eq(2 if asset == "ALL" else 1).all()
                pnl = d[list(RULES)].mul(d.net_pct, axis=0).groupby(d.issued_at).mean()
                meta = dict(phase=phase, split=split, asset=asset, n=len(d), dates=len(pnl))
                for rule in RULES:
                    take = d[rule]
                    equity = np.r_[100., 100 + pnl[rule].cumsum().to_numpy()]
                    peak = np.maximum.accumulate(equity)
                    scores.append(dict(**meta, rule=rule, accepted=int(take.sum()), wins=int((d.net_pct[take]>0).sum()),
                        allocation_pct=100*take.mean(), net_per_trade_pct=d.net_pct[take].mean(),
                        net_per_window_pct=pnl[rule].mean(), gross_per_window_pct=(take*d.gross).mean(),
                        double_per_window_pct=(take*d.double_cost).mean(), cumulative_pct=equity[-1]-100,
                        drawdown_pct=100*np.min(equity/peak-1)))
                draws = np.random.default_rng(20261228).integers(len(pnl), size=(10000,len(pnl)))
                for ref in ("live_all","high","cash","live_gross"):
                    delta = (pnl.live_net - pnl[ref]).to_numpy()
                    lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5,97.5])
                    pairs.append(dict(**meta, rule="live_net", reference=ref, difference_pp=delta.mean(),
                        lo=lo,hi=hi,better=int((delta>1e-12).sum()),worse=int((delta< -1e-12).sum())))
    return pd.DataFrame(scores), pd.DataFrame(pairs)


def run():
    assert sha(PLAN) == "d7abaf66498beceaced98533a3bbd4ddde2a50743d00ef94947c119c9d030f2c"
    source = read_windows()
    table = walk(source)
    assert len(table) == 108 and table.last_due.le(table.issued_at).all()
    old = pd.read_csv(DIR/"09_probability/windows.csv", parse_dates=["issued_at"])
    p = table.merge(old[["issued_at","asset","bin_mean","net_pct","high"]],
                    on=["issued_at","asset"], validate="one_to_one", suffixes=("", "_09"))
    assert len(p) == 108 and p.fixed_bin.eq(p.bin_mean).all() and p.high.eq(p.high_09).all()
    np.testing.assert_allclose(p.net_pct, p.net_pct_09, atol=1e-10, rtol=0)
    scores, pairs = summarize(table)
    assert len(scores)==84 and len(pairs)==48
    save(DEST, __file__, {"windows.csv":table,"scores.csv":scores,"paired.csv":pairs}, {},
         dict(protocol_sha256=sha(PLAN), derived_from=load(PLAN)["source"], dates=54, matched=108,
              history_weight=HISTORY_WEIGHT, fee=FEE, slippage=SLIP, delay_h=1))
    print(scores.query("split=='combined' and asset=='ALL'").round(5).to_string(index=False))
    print(scores.query("rule=='live_net' and asset!='ALL'").round(5).to_string(index=False))
    print(pairs.query("split=='combined' and asset=='ALL'").round(5).to_string(index=False))


if __name__ == "__main__":
    run()
