"""Classify the preceding market state and test its incremental H120 probability value."""
import numpy as np
import pandas as pd

from series_common import ASSETS, DIR, frames, load, save, sha
from series_09_probability import read_windows

DEST = "11_regime"
PROTOCOL = DIR / DEST / "protocol.json"
STATES = ("high_vol", "uptrend", "downtrend", "range")
GROUPS = {"joint": ["signal", "state"], "state_only": ["state"],
          "signal_only": ["signal"], "overall": []}
MODELS = [*GROUPS, "half"]


def classify(close, t):
    context = close.loc[close.index < t].tail(400)
    assert context.index.equals(pd.date_range(t - pd.Timedelta(hours=400), periods=400, freq="h"))
    x = context.to_numpy(dtype=float)
    assert np.isfinite(x).all() and (x > 0).all()
    returns = np.diff(np.log(x))
    old, new = returns[:-120], returns[-120:]
    assert (len(old), len(new)) == (279, 120)
    rms_old, rms_new = np.sqrt(np.mean(old**2)), np.sqrt(np.mean(new**2))
    assert min(rms_old, rms_new) > 0
    ratio = rms_new / rms_old
    trend = new.sum() / np.linalg.norm(new)
    if ratio >= 1.5:
        state = "high_vol"
    elif trend >= 1:
        state = "uptrend"
    elif trend <= -1:
        state = "downtrend"
    else:
        state = "range"
    return dict(state=state, volatility_ratio=ratio, trend=trend, last_open=context.index[-1],
                last_close=float(x[-1]))


def features(data):
    recent = frames()
    early = pd.read_csv(DIR / "03_history/windows_h1.csv", parse_dates=["issued_at", "timestamp"])
    out = []
    for row in data.itertuples(index=False):
        t, asset = row.issued_at, row.asset
        if row.phase == "recent":
            close = recent[asset].close
        else:
            group = early[(early.asset == asset) & (early.issued_at == t)]
            close = group.set_index("timestamp").close
        values = classify(close, t)
        assert values == classify(close[close.index < t], t)
        assert values["last_close"] == row.anchor and values["last_open"] + pd.Timedelta(hours=1) == t
        out.append(values)
    return pd.concat([data[["phase", "split", "asset", "issued_at", "due", "signal", "up"]].reset_index(
        drop=True), pd.DataFrame(out)], axis=1)


def predict(development, test):
    assert development.due.max() <= test.issued_at.min()
    out = test[["phase", "split", "asset", "issued_at", "signal", "state"]].copy()
    for name, keys in GROUPS.items():
        count, ups = name + "_n", name + "_up"
        if keys:
            table = development.groupby(keys).up.agg(["size", "sum"]).rename(
                columns={"size": count, "sum": ups})
            out = out.join(table, on=keys, validate="many_to_one")
            out[[count, ups]] = out[[count, ups]].fillna(0).astype(int)
        else:
            out[count], out[ups] = len(development), int(development.up.sum())
        out[name] = (out[ups] + 1) / (out[count] + 2)
    out["half"] = 0.5
    out["up"] = test.up
    return out


def summarize(windows):
    rows, states = [], []
    for phase, block in windows.groupby("phase"):
        groups = [("combined", block)]
        if phase == "recent":
            groups.extend(block.groupby("split"))
        for split, part in groups:
            for asset in ["ALL", *ASSETS]:
                d = part if asset == "ALL" else part[part.asset == asset]
                assert d.groupby("issued_at").size().eq(2 if asset == "ALL" else 1).all()
                err = d[MODELS].sub(d.up, axis=0).pow(2)
                daily = err.groupby(d.issued_at).mean()
                meta = dict(phase=phase, split=split, asset=asset)
                draws = np.random.default_rng(20261228).integers(len(daily), size=(10000, len(daily)))
                for method in MODELS:
                    delta = (daily[method] - daily.signal_only).to_numpy()
                    lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                    rows.append(dict(**meta, method=method, n=len(d), dates=len(daily),
                                     brier=daily[method].mean(), vs_signal=delta.mean(), lo=lo, hi=hi,
                                     better=int((delta < -1e-12).sum()), worse=int((delta > 1e-12).sum()),
                                     hits=int(((d[method] - .5) * (d.up - .5) > 0).sum()),
                                     abstain=int((d[method] == .5).sum())))
                for state in STATES:
                    g = d[d.state == state]
                    stats = err.loc[g.index].mean()
                    states.append(dict(**meta, state=state, n=len(g), up=int(g.up.sum()),
                                       actual=g.up.mean(), unseen=int(g.joint_n.eq(0).sum()),
                                       under_five=int(g.joint_n.lt(5).sum()),
                                       **{m + "_brier": stats[m] for m in MODELS}))
    return pd.DataFrame(rows), pd.DataFrame(states)


def run():
    assert sha(PROTOCOL) == "7d0919cc33372eaf531bbcc725aae9252007d3ea44baf4d7e256b0da25518d9c"
    obs = features(read_windows())
    models = []
    for phase, block in obs.groupby("phase"):
        dev, test = block[block.split == "train"], block[block.split != "train"]
        assert (len(dev), len(test)) == ((24, 58) if phase == "early" else (60, 50))
        models.append(predict(dev, test))
    windows = pd.concat(models, ignore_index=True)
    fixed = pd.read_csv(DIR / "09_probability/windows.csv", parse_dates=["issued_at"])
    match = windows.merge(fixed, on=["phase", "split", "asset", "issued_at", "signal", "up"],
                          validate="one_to_one")
    assert len(match) == len(windows) == 108
    np.testing.assert_allclose(match.signal_only, match.bayes, rtol=0, atol=1e-12)
    scores, states = summarize(windows)
    assert len(scores) == 60 and len(states) == 48
    save(DEST, __file__, {"features.csv": obs, "windows.csv": windows, "scores.csv": scores,
                          "states.csv": states}, {},
         dict(protocol_sha256=sha(PROTOCOL), derived_from=load(PROTOCOL)["step09_sha256"],
              h=120, paths=64, paired_dates=54, truncated_history_checks=len(obs), matched_fixed=len(match)))
    print(scores[scores.split == "combined"].pivot(index=["phase", "asset"], columns="method",
                                                   values="brier").round(5).to_string())
    print(scores[scores.method == "joint"].round(5).to_string(index=False))
    print(states[(states.asset == "ALL") & (states.split == "combined")].round(5).to_string(index=False))


if __name__ == "__main__":
    run()
