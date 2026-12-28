"""Offline evaluation of monthly matched native Binance Spot BBO features."""
from pathlib import Path
import numpy as np
import pandas as pd

from series_common import ASSETS, frames, load, model, save, sha
from series_12_paths import BASE, PLAN, TIMES, key, read, reference
from series_12_quotes import HOUR, url

METHODS = ["half", "train_rate", "fraction", "bins", "ofi_only", "kronos", "kronos_ofi"]


def collect():
    features = load(BASE / "quotes.json")
    model_info = load(BASE / "inference.json")
    assert features["protocol"] == model_info["protocol"] == PLAN
    assert model_info["parity"]["passed"]
    assert sha(Path(__file__).with_name("series_12_quotes.py")) == features["source"]
    assert sha(Path(__file__).with_name("series_12_paths.py")) == model_info["source"]
    samples = {x["file"]:x["sha256"] for x in model_info["files"]}
    quotes = {(r["asset"], pd.Timestamp(r["issued_at"])):r for r in features["records"]}
    assert len(samples) == len(quotes) == len(features["records"]) == 48
    data = frames()
    rows, coverage = [], []
    for t in TIMES:
        stop = t.value // 1000
        pair = all(quotes[a,t]["reason"] == "ok" for a in ASSETS)
        for asset in ASSETS:
            q = quotes[asset,t]
            assert q["source"] == url(asset, t)
            coverage.append(dict(asset=asset, issued_at=t, paired=pair, reason=q["reason"],
                                 events=q.get("events"), max_gap_us=q.get("max_gap_us")))
            ctx, fields = reference(data, asset, t)
            path = BASE / "samples" / (key(asset,t) + ".npz")
            assert sha(path) == samples[path.name]
            paths = read(path, fields)
            if not pair:
                continue
            assert stop-HOUR <= q["first_us"] <= q["last_us"] < stop <= q["boundary_us"]
            assert q["events"] >= 2 and 0 <= q["max_gap_us"] <= 60_000_000 and abs(q["ofi"]) <= 1
            anchor = float(ctx.close.iloc[-1])
            for h in (1, 120):
                due = t + pd.Timedelta(hours=h)
                actual = float(data[asset].loc[due-pd.Timedelta(hours=1), "close"])
                frac = float((paths[:,h-1] > anchor).mean())
                pred = float(paths[:,h-1].mean())
                rows.append(dict(asset=asset, issued_at=t, due=due, h=h, ofi=q["ofi"],
                                 anchor=anchor, actual=actual, raw=pred, fraction=frac,
                                 signal=int(frac >= .4)+int(frac >= .6), up=int(actual > anchor),
                                 flat_ape=100*abs(anchor/actual-1), raw_ape=100*abs(pred/actual-1)))
    return pd.DataFrame(rows), pd.DataFrame(coverage), model_info["files"]


def fit(train, test):
    assert train.due.max() <= test.issued_at.min()
    features = test[["issued_at","asset","ofi","fraction","signal"]].copy()
    features["train_rate"] = train.up.mean()
    features["half"] = .5
    group = train.groupby("signal").up.agg(["size","sum"])
    features["bins"] = features.signal.map((group["sum"]+1)/(group["size"]+2)).fillna(.5)
    params = {}
    for name, cols in [("ofi_only", ["ofi"]), ("kronos", ["fraction"]),
                       ("kronos_ofi", ["fraction","ofi"])]:
        features[name], params[name] = model(train, features, cols, train.up, logistic=True)
    return features, params


def run():
    data, coverage, samples = collect()
    counts = coverage[coverage.paired].groupby(coverage.issued_at.dt.year).issued_at.nunique()
    print("Paired months by year", counts.to_dict(), flush=True)
    if any(counts.get(year,0)<8 for year in (2025,2026)):
        raise ValueError("Below protocol minimum, keep acquisition records and skip comparison")
    all_scores, predictions, params = [], [], {}
    for h, frame in data.groupby("h"):
        train = frame[frame.issued_at.dt.year == 2025]
        test = frame[frame.issued_at.dt.year == 2026]
        assert len(train) == 2*counts[2025] and len(test) == 2*counts[2026]
        z, params[str(h)] = fit(train,test)
        z = z.join(test[["up","h","due","flat_ape","raw_ape"]])
        assert not z.isna().any().any()
        predictions.append(z)
        for asset in ["ALL", *ASSETS]:
            d = z if asset == "ALL" else z[z.asset == asset]
            assert d.groupby("issued_at").size().eq(2 if asset == "ALL" else 1).all()
            daily = d[METHODS].sub(d.up,axis=0).pow(2).groupby(d.issued_at).mean()
            draws = np.random.default_rng(20261228).integers(len(daily), size=(10000,len(daily)))
            for name in METHODS:
                delta = (daily[name]-daily.kronos).to_numpy()
                lo,hi = np.percentile(delta[draws].mean(axis=1), [2.5,97.5])
                all_scores.append(dict(asset=asset, h=h, method=name, n=len(d), dates=len(daily),
                    brier=daily[name].mean(), vs_kronos=delta.mean(), lo=lo, hi=hi,
                    better=int((delta < -1e-12).sum()), worse=int((delta > 1e-12).sum()),
                    hits=int(((d[name]-.5)*(d.up-.5)>0).sum()), abstain=int((d[name]==.5).sum()),
                    actual_up=int(d.up.sum())))
    scores = pd.DataFrame(all_scores)
    table = pd.concat(predictions, ignore_index=True)
    prices = table.groupby(["h","asset"])[["raw_ape","flat_ape"]].mean().reset_index()
    assert len(scores) == 42 and len(table) == 4*counts[2026]
    save("12_ofi", __file__, {"coverage.csv":coverage, "observations.csv":data,
         "windows.csv":table, "scores.csv":scores, "prices.csv":prices},
         {"samples.json":samples, "coefficients.json":params},
         dict(protocol_sha256=PLAN, quotes_sha256=sha(BASE/"quotes.json"),
              inference_sha256=sha(BASE/"inference.json"), matched=len(samples), scheduled_dates=24,
              train_dates=int(counts[2025]), test_dates=int(counts[2026]), paths=64))
    print(scores.query("asset=='ALL' or (h==120 and method in ['kronos','kronos_ofi'])").round(6).to_string(index=False))
    print(prices.round(5).to_string(index=False))


if __name__ == "__main__":
    run()
