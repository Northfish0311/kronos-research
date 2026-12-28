"""Offline ETH short proxy on the 53 paired dates already scored in studies 16 and 18."""
from decimal import Decimal
from hashlib import sha256

import numpy as np
import pandas as pd

from series_common import DIR, OLD, OUT, frames, load, save, sha


DEST = "21_barriers"
PLAN = DIR / DEST / "protocol.json"
ASSET = "ETHUSDT"
H = pd.Timedelta(hours=1)
RULES = {"hold": None, "stop2": None, "stop2_take2": "0.98", "stop2_take3": "0.97"}
BOUNDS = ("conservative", "favorable")
FEE, SLIP = .001, .0005


def observations(plan):
    # Replayed tables may have LF rather than CRLF on a different platform.
    parts = []
    for phase, source, n in (("early", "18_replication", 28), ("recent", "16_context", 25)):
        path = DIR / source / "windows.csv"
        digest = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert digest == plan["windows_sha256_lf"][source]
        part = pd.read_csv(path, parse_dates=["issued_at", "due"]).rename(columns={"flat": "anchor"})
        part = part.loc[part.asset == ASSET, ["issued_at", "due", "anchor", "actual", "raw400", "raw1024"]]
        assert len(part) == n and part.issued_at.nunique() == n
        parts.append(part.assign(phase=phase))
    signals = pd.concat(parts, ignore_index=True)
    assert signals.issued_at.diff().dropna().ge(120*H).all()
    assert signals.due.eq(signals.issued_at + 120*H).all()
    short = signals.raw1024 < signals.anchor
    assert short.sum() == 20 and (short & (signals.actual < signals.anchor)).sum() == 17
    assert sha(OLD / "data" / "ETHUSDT.csv") == plan["ohlc_sha256"]["original"]
    assert sha(OUT / "extension" / "ETHUSDT.csv") == plan["ohlc_sha256"]["extension"]
    prices = frames()[ASSET]
    for row in signals.itertuples(index=False):
        t = row.issued_at
        entry = float(prices.loc[t, "close"])
        assert prices.loc[t-H, "close"] == row.anchor
        bars = prices.loc[pd.date_range(t+H, periods=119, freq="h"), ["open", "high", "low", "close"]]
        assert bars.index[-1] + H == row.due and bars.close.iloc[-1] == row.actual
        yield dict(**row._asdict(), entry=entry), bars.to_numpy(float)


def first_touch(entry, bars, rule, bound):
    """Return hour of the exit candle (2 to 120), event, open fill, ambiguity and price."""
    if rule != "hold":
        p = Decimal(str(entry))
        stop = float(p * Decimal("1.02"))
        target = float(p * Decimal(RULES[rule])) if RULES[rule] else 0.
        for hour, (op, high, low, _) in enumerate(bars, start=2):
            if op >= stop:
                return hour, "stop", True, False, op
            if op <= target:
                return hour, "target", True, False, op
            both = high >= stop and low <= target
            if high >= stop and (not both or bound == "conservative"):
                return hour, "stop", False, both, stop
            if low <= target:
                return hour, "target", False, both, target
    return len(bars)+1, "expiry", False, False, bars[-1][3]


def short_pct(entry, exit_price, multiple):
    fee, slip = multiple*FEE, multiple*SLIP
    return 100 * ((1-slip)*(1-fee) - exit_price/entry*(1+slip)*(1+fee))


def evaluate(plan):
    rows = []
    for obs, bars in observations(plan):
        entry = obs["entry"]
        for rule in RULES:
            for bound in BOUNDS:
                h, event, at_open, ambiguous, price = first_touch(entry, bars, rule, bound)
                rows.append(dict(**obs, rule=rule, bound=bound, hour=h, event=event,
                                 at_open=at_open, ambiguous=ambiguous, exit=price,
                                 gross_pct=short_pct(entry, price, 0), net_pct=short_pct(entry, price, 1),
                                 double_pct=short_pct(entry, price, 2)))
    table = pd.DataFrame(rows)
    assert len(table) == 424 and table.hour.between(2, 120).all()
    assert ((table.gross_pct > table.net_pct) & (table.net_pct > table.double_pct)).all()
    paired = table.pivot(index=["issued_at", "rule"], columns="bound", values="net_pct")
    assert paired.conservative.le(paired.favorable).all()
    assert 2*(paired.conservative < paired.favorable).sum() == table.ambiguous.sum()
    return table


def drop_best(x):
    return (x.sum() - x.max()) / (len(x) - 1)


def summarize(table):
    rows = []
    for phase, subset in [*table.groupby("phase"), ("combined", table)]:
        for (rule, bound), d in subset.groupby(["rule", "bound"]):
            assert len(d) == d.issued_at.nunique()
            for signal in ("all", "raw400", "raw1024"):
                x = d if signal == "all" else d[d[signal] < d.anchor]
                assert len(x) > 1
                rows.append(dict(phase=phase, signal=signal, rule=rule, bound=bound, dates=len(d),
                    trades=len(x), coverage_pct=100*len(x)/len(d), down_hits=(x.actual < x.anchor).sum(),
                    stops=x.event.eq("stop").sum(), targets=x.event.eq("target").sum(),
                    expiries=x.event.eq("expiry").sum(), opening_exits=x.at_open.sum(), ambiguous=x.ambiguous.sum(),
                    wins=(x.net_pct > 0).sum(), losses=(x.net_pct < 0).sum(), double_wins=(x.double_pct > 0).sum(),
                    mean_gross_pct=x.gross_pct.mean(), mean_net_pct=x.net_pct.mean(),
                    mean_double_pct=x.double_pct.mean(), per_date_pct=x.net_pct.sum()/len(d),
                    drop_best_pct=drop_best(x.net_pct), drop_best_double_pct=drop_best(x.double_pct)))
    scores = pd.DataFrame(rows)
    assert len(scores) == 72 and (scores.stops + scores.targets + scores.expiries == scores.trades).all()
    return scores


def check_examples():
    # Synthetic gap fills, same-bar ties, strict first contact and expiry.
    bars = [(100, 101, 99, 100), (100, 102, 98, 101), (95, 97, 94, 96)]
    test = first_touch
    assert test(100, bars, "hold", "conservative") == (4, "expiry", False, False, 96)
    assert test(100, bars, "stop2", "favorable") == (3, "stop", False, False, 102)
    assert test(100, bars, "stop2_take2", "conservative") == (3, "stop", False, True, 102)
    assert test(100, bars, "stop2_take2", "favorable") == (3, "target", False, True, 98)
    for op, event in ((103, "stop"), (96, "target")):
        for bound in BOUNDS:
            assert test(100, [(op, 104, 95, 100)], "stop2_take3", bound) == (2, event, True, False, op)
    assert np.isclose(short_pct(100, 100, 1), -.3)


def run():
    assert sha(PLAN) == "d604512e60b48cf72ceefece2100c1228b39ef5edcf7fd17d41305c80dc3ee8d"
    check_examples()
    plan = load(PLAN)
    table = evaluate(plan)
    scores = summarize(table)
    save(DEST, __file__, {"windows.csv": table, "scores.csv": scores}, {},
         dict(protocol_sha256=sha(PLAN), derived_from=plan["source"], ohlc_sha256=plan["ohlc_sha256"],
              dates=53, matched=53, asset=ASSET, delay_h=1, bars=119, fee=FEE, slippage=SLIP))
    print(scores.query("bound=='conservative' and (signal=='raw1024' or phase=='combined')").round(5).to_string(index=False))


if __name__ == "__main__":
    run()
