"""Offline, exploratory BTC / ETH study using saved mini paths and public-star ideas."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from github_study_data import ASSETS, DATES, H, LB, OLD, OUT, PROJECT, PROTOCOL, frames, load, plan, sha, write
from github_replay import accounting, run_bt, stats, bt

LAB = PROJECT / "outputs/kronos-stars-20261227"
HOURS = (24, 120)
LEVELS = np.arange(21) / 20


def preflight():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert sha(LAB / "plan.json") == "87d6f7eddc28d02e20b8e4551ea40115363b50cff0f881df6abbc8d6e34fd62b"
    config = load(LAB / "plan.json")
    for folder, key in [(OLD, "old_sources"), (OUT, "followup_sources")]:
        for file, digest in config[key].items():
            assert sha(folder / file) == digest, file
    assert ASSETS == ["BTCUSDT", "ETHUSDT"] and H == 120 and LB == 400
    assert plan["threshold"] == .005 and plan["fee"] == .001 and plan["slippage"] == .0005
    assert bt.__version__ == "1.9.78.123"
    scale = load(OLD / "selection.json")["spec"]["scale"]
    assert all(scale[h - 1] == .5 for h in HOURS)


def load_sample(data):
    old = pd.read_csv(OLD / "experiments/ridge_20261111/window_metrics.csv").set_index(["asset","issued_at"])
    assert old.index.is_unique and len(old) == 96
    tasks = []
    for w in PROTOCOL["windows"]:
        x = old.loc[(w["asset"], w["issued_at"])]
        assert x.split == w["split"]
        split = "old" if w["split"] == "test" else w["split"]
        tasks.append((w["asset"], pd.Timestamp(w["issued_at"]), split, OLD / "cache" / x.cache, x.cache_sha256))
    for item in load(OUT / "new_samples/manifest.json"):
        tasks.append((item["asset"], pd.Timestamp(item["issued_at"]), "later",
                      OUT / "new_samples" / item["file"], item["sha256"]))
    assert len(tasks) == len(set((a, t) for a, t, *_ in tasks)) == 110
    reference = pd.read_csv(OUT / "predictions.csv").set_index(["asset", "issued_at", "model"])
    assert reference.index.is_unique
    result = []
    for asset, t, split, file, digest in tasks:
        assert sha(file) == digest
        with np.load(file, allow_pickle=False) as z:
            meta, paths = json.loads(str(z["metadata"])), z["paths"]
        assert paths.shape == (64, H, 6)
        assert np.isfinite(paths).all() and (paths[:, :, 3] > 0).all()
        assert (meta["asset"], meta["samples"], meta["lookback"], meta["horizon"]) == (asset, 64, LB, H)
        assert meta["temperature"] == .7 and meta["top_p"] == .9
        assert meta["engine"]["Kronos-mini_sha256"] == "a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c"
        assert meta["engine"]["Kronos-Tokenizer-2k_sha256"] == "b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717"
        d = data[asset]
        i = d.index.get_loc(t)
        x = d.iloc[i-LB:i].reset_index(drop=True)
        assert len(x) == LB and x.timestamp.iloc[-1] + pd.Timedelta(hours=1) == t
        seed = hashlib.sha256((asset + str(x.timestamp.iloc[-1]) + str(PROTOCOL["seed"])).encode())
        assert int(seed.hexdigest()[:8], 16) == meta["seed"]
        if split == "later":
            assert meta["issued_at"] == str(t) and meta["plan_sha256"] == sha(OUT / "plan.json")
            assert hashlib.sha256(x.to_csv(index=False).encode()).hexdigest() == meta["context_sha256"]
        else:
            assert meta["end"] == i and meta["data_sha256"] == PROTOCOL["data_hashes"][asset]
        anchor = float(x.close.iloc[-1])
        pred = paths[:, :, 3].astype(float).mean(axis=0)
        for h in HOURS:
            y = float(d.close.iloc[i + h - 1])
            raw = float(pred[h - 1])
            if split in DATES:
                r = reference.loc[(asset, str(t), "kronos_raw")]
                cal = reference.loc[(asset, str(t), "kronos_calibrated")]
                assert t in DATES[split] and r.split == split
                np.testing.assert_allclose([anchor, y, raw, anchor + (raw-anchor)*.5],
                    [r.anchor, r[f"y{h}"], r[f"p{h}"], cal[f"p{h}"]], rtol=0, atol=1e-7)
            result.append(dict(asset=asset, issued_at=t, split=split, h=h, due=t + pd.Timedelta(hours=h),
                               anchor=anchor, raw=raw, y=y, sma24=x.close.iloc[-24:].mean(),
                               sma120=x.close.iloc[-120:].mean(), momentum=anchor/x.close.iloc[-121]-1))
    table = pd.DataFrame(result).sort_values(["h", "issued_at", "asset"]).reset_index(drop=True)
    for h in HOURS:
        part = table[table.h == h]
        assert (part.groupby("issued_at").asset.nunique() == 2).all()
        assert part.groupby("split").size().to_dict() == dict(calibration=48, validation=12, old=36, later=14)
    return table


def fit(table, t, h):
    """Minimize MAPE over fully observed horizons. Smallest scale wins exact ties."""
    history = table.loc[(table.h == h) & (table.due <= t)]
    assert (history.issued_at < t).all() and history.due.max() <= t
    assert len(history) >= 60 and not history.duplicated(["asset","issued_at"]).any()
    assert (history.groupby("issued_at").asset.nunique() == 2).all()
    last, raw, y = (history[k].to_numpy()[:, None] for k in ("anchor", "raw", "y"))
    loss = np.mean(np.abs(last + (raw - last) * LEVELS - y) / y, axis=0)
    return float(LEVELS[np.argmin(loss)]), len(history)//2, history.due.max()


def forecast(table):
    scores, audit, signals = [], [], []
    for split, dates in DATES.items():
        for t in dates:
            for h in HOURS:
                value, n, latest = fit(table, t, h)
                changed = table.copy()
                changed.loc[changed.due > t, "y"] *= 3
                assert fit(changed, t, h) == fit(table[table.due <= t], t, h) == (value, n, latest)
                assert fit(table.iloc[::-1], t, h) == (value, n, latest)
                audit.append(dict(split=split, issued_at=t, h=h, complete_dates=n, last_maturity=latest, scale=value))
                now = table[(table.issued_at == t) & (table.h == h)]
                assert len(now) == 2 and set(now.asset) == set(ASSETS)
                for row in now.itertuples():
                    delta = row.raw-row.anchor
                    for method, scale in dict(flat=0., kronos_raw=1., kronos_calibrated=.5, matured=value).items():
                        price = row.anchor + scale * delta
                        hit = None if price == row.anchor else int((price-row.anchor)*(row.y-row.anchor) > 0)
                        scores.append(dict(split=split, asset=row.asset, issued_at=t, h=h, method=method,
                                           anchor=row.anchor, price=price, actual=row.y, scale=scale,
                                           ape=100 * abs(price-row.y)/row.y, hit=hit))
                    if h == 120:
                        flag = row.sma24 >= row.sma120
                        raw = delta / row.anchor
                        buy = raw * .5 > plan["threshold"]
                        signals.append(dict(split=split, issued_at=t, asset=row.asset, sma24=row.sma24, sma120=row.sma120,
                            cash=False, buy_hold=True, momentum=row.momentum > plan["threshold"],
                            kronos_raw=raw > plan["threshold"], kronos_calibrated=buy, matured=raw*value > plan["threshold"],
                            sma=flag, joint=flag and buy))
    return pd.DataFrame(scores), pd.DataFrame(audit), pd.DataFrame(signals)


def summarize(scores):
    rows = []
    for (split, h), group in scores.groupby(["split", "h"]):
        for symbol in ["ALL", *ASSETS]:
            df = group if symbol == "ALL" else group[group.asset == symbol]
            daily = df.pivot_table(index="issued_at", columns="method", values="ape", aggfunc="mean")
            assert len(daily) == len(DATES[split]) and not daily.isna().any().any()
            indices = np.random.default_rng(20261227).integers(len(daily), size=(10000, len(daily)))
            for method in daily.columns:
                diff = (daily[method] - daily.flat).to_numpy()
                lo, hi = np.percentile(diff[indices].mean(axis=1), [2.5, 97.5])
                part = df[df.method == method]
                assert len(part) == len(daily)*(2 if symbol == "ALL" else 1)
                rows.append(dict(split=split, h=h, asset=symbol, method=method, n=len(part),
                                 mape=part.ape.mean(), diff_pp=diff.mean(), lo=lo, hi=hi,
                                 wins_vs_flat=int((diff < 0).sum()), dates=len(daily),
                                 direction_hits=int(part.hit.sum()), nonflat=int(part.hit.count())))
    return pd.DataFrame(rows)


def replay(data,signals):
    reference = pd.read_csv(OUT / "replay.csv").set_index(["split","delay_h","asset","method"])
    methods = ["cash","buy_hold","momentum","kronos_raw","kronos_calibrated","matured","sma","joint"]
    rows, errors, retests = [], [], 0
    for split, times in DATES.items():
        blocks, decisions = {}, {}
        for a in ASSETS:
            subset = signals[(signals.asset == a) & (signals.split == split)].set_index("issued_at").sort_index()
            assert subset.index.equals(times)
            decisions[a] = subset
            d = data[a]
            block = d.loc[times[0]:times[-1]+pd.Timedelta(hours=H-1),["open","high","low","close","volume"]]
            assert len(block) == H * len(times)
            blocks[a] = block
            for h in HOURS:
                past = d.close.rolling(h).mean().shift().loc[times]
                np.testing.assert_allclose(past,subset[f"sma{h}"],rtol=1e-12,atol=1e-9)
        for delay in (0,1):
            for method in methods:
                curves, counts, exposures = [], [], []
                for a in ASSETS:
                    block = blocks[a]
                    flags = list(decisions[a][method])
                    changes = {i*H+delay:bool(v) for i,v in enumerate(flags)}
                    changes[len(block)] = False
                    manual, orders = accounting(block,changes)
                    curve, fills = run_bt(block,changes)
                    assert len(fills) == len(orders)
                    for x, (i,side,price,units,fee) in zip(fills,orders):
                        assert (x["i"], x["side"]) == (i,side)
                        np.testing.assert_allclose([x["fill"],x["quantity"],x["fee"]],[price,units,fee],
                                                   atol=1e-11,rtol=1e-10)
                    errors.append(float(np.max(np.abs(manual-curve))))
                    curves.append(curve)
                    counts.append(len(orders))
                    exposures.append(100*(sum(flags)*H-int(flags[-1])*delay)/len(block))
                for asset, curve, count, exp in zip([*ASSETS,"ALL"],curves+[np.mean(curves,axis=0)],
                        counts+[sum(counts)],exposures+[np.mean(exposures)]):
                    values = stats(curve)
                    if method in methods[:5]:
                        expected = reference.loc[(split,delay,asset,method)]
                        np.testing.assert_allclose([values["net_pct"],values["drawdown_pct"],exp,count],
                            [expected.net_pct,expected.drawdown_pct,expected.exposure_time_pct,expected.orders],
                            rtol=0,atol=1e-8)
                        retests += 1
                    rows.append(dict(split=split,delay_h=delay,asset=asset,method=method,orders=count,
                                     exposure_pct=exp,**values))
    assert retests == 60 and len(errors) == 64 and max(errors) < 1.e-9
    return pd.DataFrame(rows), dict(verified_reference_rows=retests, backtrader_runs=len(errors),
                                   max_equity_error=max(errors))


def review(table, scores, audit, signals):
    """Second implementation: horizon cutoff, exhaustive scalar search and matched date loss."""
    from statistics import fmean
    pairs = {}
    counts = {}
    for point in audit.itertuples():
        dated = [r for r in table.itertuples()
                 if r.h == point.h and r.issued_at + pd.Timedelta(hours=r.h) <= point.issued_at]
        assert len(dated) == 2*point.complete_dates
        def cost(k):
            return fmean(abs(r.anchor*(1-k/20) + r.raw*k/20 - r.y) / r.y for r in dated)
        assert min(range(21), key=cost)/20 == point.scale
    np.testing.assert_allclose(scores.ape, 100*abs(scores.price/scores.actual-1), atol=1.e-10, rtol=0)
    for split, dates in DATES.items():
        part = signals[signals.split == split]
        assert (part.sma == (part.sma24 >= part.sma120)).all()
        assert (part.joint == (part.sma & part.kronos_calibrated)).all()
        counts[split] = {k:int(part[k].sum()) for k in ("matured","sma","joint")}
        for h in HOURS:
            sample = scores[(scores.split == split) & (scores.h == h)]
            wide = sample.pivot(index=["issued_at","asset"],columns="method",values="ape")
            assert len(wide) == len(dates)*2 and not wide.isna().any().any()
            delta = (wide.matured-wide.kronos_calibrated).groupby(level=0).mean()
            assert delta.index.equals(dates)
            bs = np.random.default_rng(20261227).choice(delta.to_numpy(),(10000,len(dates)),replace=True).mean(axis=1)
            pairs[f"{split}_{h}"] = dict(delta_matured_minus_fixed_pp=float(delta.mean()),
                date_wins=int((delta<0).sum()), n_dates=len(dates), ci95_pp=np.percentile(bs,[2.5,97.5]).tolist(),
                by_date_pp={str(t):float(v) for t,v in delta.items()})
    return dict(grouped_signal_counts=counts, paired=pairs, checked_fits=len(audit),
                paired_groups=len(scores)//4, same_signals_all_50=bool((signals.matured==signals.kronos_calibrated).all()))


def main():
    preflight()
    data = frames()
    table = load_sample(data)
    scores, audit, signals = forecast(table)
    summary = summarize(scores)
    assert len(audit) == 50 and len(scores) == 400 and len(signals) == 50
    assert (audit.last_maturity <= audit.issued_at).all()
    extra = review(table, scores, audit, signals)
    print(summary.loc[summary.asset == "ALL"].round(5).to_string(index=False), flush=True)
    print(audit.groupby(["split","h"]).scale.agg(["min","mean","max"]).to_string(),flush=True)
    replayed, checks = replay(data, signals)
    print(replayed[(replayed.asset == "ALL") & (replayed.delay_h == 0)].round(4).to_string(index=False))
    write(LAB / 'review.json', extra)
    files = {'review.json':sha(LAB / 'review.json')}
    for name, df in (("inputs",table),("scores",scores),("audit",audit),("signals",signals),
                     ("summary",summary),("paper",replayed)):
        dest = LAB / (name+".csv")
        df.to_csv(dest,index=False)
        files[dest.name] = sha(dest)
    write(LAB / "verification.json", dict(verified=True,**checks,caches=110, issued_dates=25,
        complete_date_fits=len(audit), perturb_future_labels=True, truncate_labels=True, reverse_row_order=True,
        no_network=True, new_training=False, local_model_inference=False, backtrader=bt.__version__,
        source=sha(Path(__file__)),plan=sha(LAB / "plan.json"),files=files))
    print(checks)


if __name__ == "__main__":
    main()
