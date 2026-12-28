"""Ablation of cross-asset information on the same 108 frozen binary targets."""
import numpy as np
import pandas as pd

from series_common import ASSETS, DIR, frames, load, model, save, sha
from series_09_probability import read_windows

DEST = "14_relative"
PLAN = DIR / DEST / "protocol.json"
OWN = ["own_ret", "own_z"]
RELATIVE = ["relative_ret", "relative_z"]
FEATURES = {"mini": ["eth","fraction"], "own": ["eth",*OWN],
            "without_mini": ["eth",*OWN,*RELATIVE], "control": ["eth","fraction",*OWN],
            "candidate": ["eth","fraction",*OWN,*RELATIVE]}
METHODS = [*FEATURES, "half", "fraction", "fixed"]


def descriptors(log_prices):
    past = log_prices[:-1]
    assert len(past) == 399 and past.std() > 0
    return log_prices[-1] - log_prices[-121], (log_prices[-1] - past.mean())/past.std()


def features(data):
    recent = frames()
    early = pd.read_csv(DIR/"03_history/windows_h1.csv",parse_dates=["timestamp","issued_at"])
    rows = []
    for t, group in data.groupby("issued_at"):
        assert len(group) == 2 and set(group.asset) == set(ASSETS)
        labels = group.set_index("asset")
        grid = pd.date_range(end=t, periods=401, freq="h")[:-1]
        prices = {}
        for a in ASSETS:
            if labels.loc[a,"phase"] == "recent":
                table = recent[a]
            else:
                table = early[(early.asset==a) & (early.issued_at==t)].set_index("timestamp")
            x = table.loc[grid,"close"]
            assert x.index.equals(grid) and x.index[-1] < t and x.iloc[-1]==labels.loc[a,"anchor"]
            prices[a] = np.log(x.to_numpy(float))
        for a, other in [ASSETS, ASSETS[::-1]]:
            own_ret, own_z = descriptors(prices[a])
            ret, z = descriptors(prices[a]-prices[other])
            rows.append(dict(issued_at=t, asset=a, eth=int(a=="ETHUSDT"), last_open=grid[-1],
                             own_ret=own_ret, own_z=own_z, relative_ret=ret, relative_z=z))
    o = pd.DataFrame(rows)
    np.testing.assert_allclose(o.groupby("issued_at")[RELATIVE].sum(),0,atol=1e-12)
    cols = ["phase","split","asset","issued_at","due","signal","fraction","up"]
    result = data[cols].merge(o,on=["asset","issued_at"],validate="one_to_one")
    assert len(result) == 192
    return result


def fit(train, test):
    assert train.due.max() <= test.issued_at.min()
    out = test[["phase","split","issued_at","asset","fraction"]].copy()
    params = {}
    for name, keys in FEATURES.items():
        out[name], params[name] = model(train,test,keys,train.up,logistic=True)
    counts = train.groupby("signal").up.agg(["sum","size"])
    out["fixed"] = test.signal.map((counts["sum"]+1)/(counts["size"]+2)).fillna(.5)
    out["half"] = .5
    return out, params


def evaluate(windows):
    rows = []
    for phase, block in windows.groupby("phase"):
        groups = [("combined", block)]
        if phase == "recent":
            groups.extend(block.groupby("split"))
        for split, subset in groups:
            for asset in ["ALL",*ASSETS]:
                d = subset if asset == "ALL" else subset[subset.asset == asset]
                assert d.groupby("issued_at").size().eq(2 if asset == "ALL" else 1).all()
                daily = d[METHODS].sub(d.up,axis=0).pow(2).groupby(d.issued_at).mean()
                draws = np.random.default_rng(20261228).integers(len(daily), size=(10000,len(daily)))
                for name in METHODS:
                    change = (daily[name] - daily.control).to_numpy()
                    vs_no_mini = (daily[name] - daily.without_mini).to_numpy()
                    lo,hi = np.percentile(change[draws].mean(axis=1), [2.5,97.5])
                    low,high = np.percentile(vs_no_mini[draws].mean(axis=1), [2.5,97.5])
                    rows.append(dict(phase=phase, split=split, asset=asset, n=len(d), dates=len(daily),
                        method=name, brier=daily[name].mean(), vs_control=change.mean(), lo=lo, hi=hi,
                        better=int((change< -1e-12).sum()), worse=int((change>1e-12).sum()),
                        vs_without_mini=vs_no_mini.mean(), no_mini_lo=low, no_mini_hi=high,
                        hits=int(((d[name]-.5)*(d.up-.5)>0).sum()), abstain=int((d[name]==.5).sum())))
    return pd.DataFrame(rows)


def run():
    assert sha(PLAN) == "b1606473ae890c9859395754b06669a60184b4d4b35719a70090a9d259f334ad"
    data = features(read_windows())
    params, rows = {}, []
    for phase, block in data.groupby("phase"):
        train,test = block[block.split=="train"],block[block.split!="train"]
        out, params[phase] = fit(train,test)
        blind, _ = fit(train,test.drop(columns="up"))
        pd.testing.assert_frame_equal(out,blind)
        rows.append(out.assign(up=test.up))
    windows = pd.concat(rows,ignore_index=True)
    previous = pd.read_csv(DIR/"09_probability/windows.csv",parse_dates=["issued_at"])
    x = windows.merge(previous[["issued_at","asset","up","bayes"]],
                      on=["issued_at","asset","up"],validate="one_to_one")
    assert len(x)==len(windows)==108
    np.testing.assert_allclose(x.fixed,x.bayes,atol=1e-12,rtol=0)
    scores = evaluate(windows)
    assert len(scores) == 96
    save(DEST, __file__, {"features.csv":data,"windows.csv":windows,"scores.csv":scores},
         {"coefficients.json":params}, dict(protocol_sha256=sha(PLAN), derived_from=load(PLAN)["source"],
         dates=54, matched=108, blind_predictions=108, contexts=192))
    print(scores.query("split=='combined'").pivot(index=["phase","asset"],columns="method",
                                                   values="brier").round(5).to_string())
    print(scores.query("method=='candidate'").round(5).to_string(index=False))


if __name__ == "__main__":
    run()
