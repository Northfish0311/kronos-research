"""Stress-test sizing on the frozen study 09 spot signal, including hourly drawdown."""
import numpy as np
import pandas as pd

from series_common import ASSETS, DIR, frames, load, save, sha
from series_09_probability import FEE, SLIP, read_windows


DEST = "15_risk"
PLAN = DIR / DEST / "protocol.json"
RULES = ["cash", "fixed50", "fixed25", "vol_cap"]
SCALE = .03
HOUR = pd.Timedelta(hours=1)


def decide(fraction, past):
    """Only the frozen signal and the 121 closes available at issue enter here."""
    assert len(past) == 121 and np.isfinite(past).all() and (past > 0).all()
    rv = float(np.linalg.norm(np.diff(np.log(past))))
    high = fraction >= .6
    return dict(high=high, rv120=rv, cash=0., fixed50=.5*high, fixed25=.25*high,
                vol_cap=.5*high*SCALE/max(SCALE, rv))


def unit_returns(closes):
    """Mark one invested dollar net of entry, deduct the exit cost on liquidation."""
    assert len(closes) == 120 and np.isfinite(closes).all() and (closes > 0).all()
    values = closes / (closes[0] * (1 + SLIP) * (1 + FEE))
    values[-1] *= (1 - SLIP) * (1 - FEE)
    return values - 1


def inputs():
    source = read_windows()
    test = source[source.split != "train"].reset_index(drop=True)
    previous = pd.read_csv(DIR/"09_probability/windows.csv", parse_dates=["issued_at", "due"])
    pd.testing.assert_frame_equal(test, previous[list(test)], atol=1e-10, rtol=0)
    recent = frames()
    early = pd.read_csv(DIR/"03_history/windows_h1.csv", parse_dates=["timestamp","issued_at"])
    weights, returns = [], []
    for row in test.itertuples(index=False):
        a, t = row.asset, row.issued_at
        if row.phase == "recent":
            table = recent[a]
        else:
            table = early[(early.asset == a) & (early.issued_at == t)].set_index("timestamp")
        # The series index is candle OPEN time. Its close is available one hour later.
        history = pd.date_range(end=t-HOUR, periods=121, freq="h")
        x = table.loc[history, "close"]
        assert x.index.equals(history) and x.iloc[-1] == row.anchor
        weights.append(decide(row.fraction, x.to_numpy(float)))
        future = pd.date_range(start=t, periods=120, freq="h")
        y = table.loc[future, "close"]
        assert y.index.equals(future) and y.index[-1] + HOUR == row.due
        assert y.iloc[0] == row.entry and y.iloc[-1] == row.exit
        returns.append(unit_returns(y.to_numpy(float)))
    table = test.join(pd.DataFrame(weights))
    assert len(table) == 108 and table.high.equals(previous.high)
    assert table.groupby("issued_at").asset.nunique().eq(2).all()
    assert table.issued_at.drop_duplicates().diff().dropna().ge(120*HOUR).all()
    assert (table.vol_cap <= table.fixed50).all()
    paths = np.stack(returns)
    np.testing.assert_allclose(100*paths[:, -1], table.net_pct, rtol=0, atol=1e-10)
    return table, paths


def portfolio(d, paths, weights, meta):
    """For each date combine positions using starting equity. Reinvest only on new dates."""
    held = weights > 0
    assert not held.any() if meta["rule"] == "cash" else held.equals(d.high)
    assert weights.between(0, .5).all()
    ledger = []
    balance = peak = 1.
    for t, pair in d.groupby("issued_at"):
        idx = pair.index
        w = weights.loc[idx].to_numpy(float)
        assert 0 <= w.sum() <= 1
        net = w @ paths[idx]
        assert np.isclose(net[-1]*100, w @ pair.net_pct.to_numpy(), rtol=0, atol=1e-10)
        marks = balance * (1 + net)
        assert (marks > 0).all()
        peaks = np.maximum.accumulate(np.r_[peak, marks])[1:]
        drawdowns = marks/peaks - 1
        ledger.append(dict(**meta, issued_at=t, active=int((w > 0).sum()), weight=w.sum(),
                           start_equity=balance, end_equity=marks[-1], return_pct=100*net[-1],
                           peak_to_date=peaks[-1], worst_drawdown_pct=100*drawdowns.min()))
        balance, peak = marks[-1], peaks[-1]
    log = pd.DataFrame(ledger)
    endpoints = np.r_[1., log.end_equity]
    endpoint_dd = 100*np.min(endpoints/np.maximum.accumulate(endpoints) - 1)
    dd = min(0., log.worst_drawdown_pct.min())
    assert dd <= endpoint_dd + 1e-10
    score = dict(**meta, dates=len(log), n=len(d), accepted=int(held.sum()),
                 wins=int((d.net_pct[held] > 0).sum()), mean_weight=log.weight.mean(),
                 max_weight=log.weight.max(), cumulative_pct=100*(balance-1),
                 drawdown_pct=dd, endpoint_drawdown_pct=endpoint_dd)
    return score, log


def evaluate(table, paths):
    scores, logs, pairs = [], [], []
    for phase, block in table.groupby("phase"):
        groups = [("combined", block)]
        if phase == "recent":
            groups.extend(block.groupby("split"))
        for split, part in groups:
            for asset in ["ALL", *ASSETS]:
                d = part if asset == "ALL" else part[part.asset == asset]
                assert d.groupby("issued_at").size().eq(2 if asset == "ALL" else 1).all()
                meta = dict(phase=phase, split=split, asset=asset)
                pnl = {}
                strategies = {rule:d[rule] for rule in RULES}
                # This control sees the full period. Never use it for live decisions.
                avg = d.vol_cap.sum() / max(int(d.high.sum()), 1)
                strategies["matched_ex_post"] = d.high*avg
                for rule, weights in strategies.items():
                    report, ledger = portfolio(d, paths, weights, dict(**meta, rule=rule))
                    scores.append(report)
                    logs.append(ledger)
                    pnl[rule] = ledger.return_pct.to_numpy()
                assert np.isclose(scores[-1]["mean_weight"], scores[-2]["mean_weight"])
                n = len(pnl["vol_cap"])
                samples = np.random.default_rng(20261228).integers(n, size=(10000, n))
                for ref in ("cash", "fixed50", "fixed25"):
                    delta = pnl["vol_cap"] - pnl[ref]
                    low, high = np.percentile(delta[samples].mean(axis=1), [2.5, 97.5])
                    pairs.append(dict(**meta, dates=n, rule="vol_cap", reference=ref,
                                      difference_pp=delta.mean(), lo=low, hi=high,
                                      better=int((delta>1e-12).sum()), worse=int((delta< -1e-12).sum())))
    return pd.DataFrame(scores), pd.concat(logs, ignore_index=True), pd.DataFrame(pairs)


def run():
    assert sha(PLAN) == "dac5577220b81ce80530e6a3bf38a2e3f63b92b60faae046a4613a2c257606e9"
    assert (FEE, SLIP) == (.001, .0005)
    windows, paths = inputs()
    scores, ledger, paired = evaluate(windows, paths)
    assert (len(scores), len(ledger), len(paired)) == (60, 1185, 36)
    save(DEST, __file__, {"windows.csv":windows, "scores.csv":scores, "ledger.csv":ledger,
         "paired.csv":paired}, {}, dict(protocol_sha256=sha(PLAN), derived_from=load(PLAN)["source"],
         matched=len(windows), dates=54, scale=SCALE, rv_hours=120, marks_per_date=120,
         fee=FEE, slippage=SLIP, delay_h=1, diagnostic_only=["matched_ex_post"]))
    print(scores.query("asset=='ALL'").round(6).to_string(index=False))
    print(paired.query("asset=='ALL' and split=='combined'").round(6).to_string(index=False))


if __name__ == "__main__":
    run()
