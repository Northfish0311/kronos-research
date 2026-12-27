"""Expanding, asset-specific H120 probability checks on the fixed study 09 data."""
import numpy as np
import pandas as pd

from series_common import ASSETS, DIR, load, save, sha
from series_09_probability import read_windows

DEST = "10_dynamic"
PROTOCOL = DIR / DEST / "protocol.json"
PREV = DIR / "09_probability"
KEY = ["phase", "split", "asset", "issued_at"]
MODELS = ("half", "fraction", "pooled_rate", "asset_rate", "pooled_fixed",
          "asset_fixed", "pooled_live", "asset_live")
REFS = ("pooled_fixed", "pooled_live", "asset_rate", "half")


def history_counts(frame, asset, signal):
    stats = {}
    for key, d in (("pooled", frame), ("asset", frame[frame.asset == asset])):
        same = d[d.signal == signal]
        stats[key + "_n"] = len(same)
        stats[key + "_up"] = int(same.up.sum())
        stats[key + "_all_n"] = len(d)
        stats[key + "_all_up"] = int(d.up.sum())
    return stats


def probability(counts, key):
    return (counts[key + "_up"] + 1) / (counts[key + "_n"] + 2)


def forecast(block, at, features):
    """No outcome, price or net return from a forecast row enters its features."""
    assert list(features.columns) == ["asset", "fraction", "signal"]
    assert len(features) == 2 and set(features.asset) == set(ASSETS)
    history = block.loc[block.due <= at, ["split", "asset", "issued_at", "due", "signal", "up"]]
    assert history.issued_at.lt(at).all() and history.due.max() <= at
    assert history.groupby("issued_at").size().eq(2).all()
    assert history.up.isin([0, 1]).all()
    dev = history[history.split == "train"]
    assert len(dev) and len(dev) == block.split.eq("train").sum()
    rows = []
    for f in features.itertuples(index=False):
        base = history_counts(dev, f.asset, f.signal)
        live = history_counts(history, f.asset, f.signal)
        rows.append(dict(asset=f.asset, fraction=f.fraction, signal=f.signal,
                         last_due=history.due.max(), dates=history.issued_at.nunique(),
                         half=0.5, asset_rate=probability(live, "asset_all"),
                         pooled_rate=probability(live, "pooled_all"),
                         pooled_fixed=probability(base, "pooled"),
                         asset_fixed=probability(base, "asset"),
                         pooled_live=probability(live, "pooled"),
                         asset_live=probability(live, "asset"),
                         **{k: v for k, v in live.items() if "_all_" not in k}))
    return rows


def walk(data):
    records = []
    for phase, block in data.groupby("phase"):
        hold = block[block.split != "train"]
        assert len(hold) == (58 if phase == "early" else 50)
        for t, pair in hold.groupby("issued_at"):
            assert pair.split.nunique() == 1
            features = pair[["asset", "fraction", "signal"]]
            predictions = forecast(block, t, features)
            # Check that all immature labels, including the other asset, can be hidden.
            blinded = block.copy()
            blinded.loc[block.due > t, "up"] = -1
            assert predictions == forecast(blinded, t, features)
            for pred in predictions:
                records.append(dict(phase=phase, split=pair.split.iat[0], issued_at=t, **pred))
    got = pd.DataFrame(records)
    labels = data[data.split != "train"][KEY + ["due", "up"]]
    result = got.merge(labels, on=KEY, validate="one_to_one")
    assert len(got) == len(result) == len(labels) == 108
    assert (result.last_due <= result.issued_at).all()
    assert result[list(MODELS)].apply(lambda c: c.between(0, 1)).all().all()
    return result


def summarize(data):
    scores, diffs, reliability = [], [], []
    for phase, phase_data in data.groupby("phase"):
        subsets = [("combined", phase_data)]
        if phase == "recent":
            subsets.extend(phase_data.groupby("split"))
        for split, subset in subsets:
            for asset in ["ALL", *ASSETS]:
                d = subset if asset == "ALL" else subset[subset.asset == asset]
                assert d.groupby("issued_at").size().eq(2 if asset == "ALL" else 1).all()
                err = d[list(MODELS)].sub(d.up, axis=0).pow(2).groupby(d.issued_at).mean()
                meta = dict(phase=phase, split=split, asset=asset, n=len(d), dates=len(err))
                draws = np.random.default_rng(20261228).integers(len(err), size=(10000, len(err)))
                for name in MODELS:
                    p = d[name]
                    hits = ((p - .5) * (d.up - .5) > 0).sum()
                    scores.append(dict(**meta, method=name, brier=err[name].mean(), hits=int(hits),
                                       abstain=int((p == .5).sum()), mean_p=p.mean(), up_rate=d.up.mean()))
                for ref in REFS:
                    delta = (err.asset_live - err[ref]).to_numpy()
                    lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                    diffs.append(dict(**meta, method="asset_live", reference=ref,
                                      delta=delta.mean(), lo=lo, hi=hi,
                                      better=int((delta < -1e-12).sum()), worse=int((delta > 1e-12).sum())))
                for signal, g in d.groupby("signal"):
                    reliability.append(dict(phase=phase, split=split, asset=asset, signal=signal,
                                            n=len(g), up=int(g.up.sum()), actual=g.up.mean(),
                                            **{k: g[k].mean() for k in MODELS if k != "half"}))
    return pd.DataFrame(scores), pd.DataFrame(diffs), pd.DataFrame(reliability)


def run():
    assert sha(PROTOCOL) == "c27d7b5c91b2f0e1ac93ed65c578c028beab4eb14d710fce087b4c715d9d1816"
    data = read_windows()
    windows = walk(data)
    reference = pd.read_csv(PREV / "windows.csv", parse_dates=["issued_at"])
    check = windows.merge(reference[KEY + ["bayes", "fraction", "up"]], on=KEY + ["fraction", "up"],
                          validate="one_to_one")
    assert len(check) == 108
    np.testing.assert_allclose(check.pooled_fixed, check.bayes, atol=1e-12, rtol=0)
    scores, pairs, reliability = summarize(windows)
    assert len(scores) == 96 and len(pairs) == 48
    save(DEST, __file__, {"windows.csv": windows, "scores.csv": scores, "paired.csv": pairs,
                          "reliability.csv": reliability}, {},
         dict(protocol_sha256=sha(PROTOCOL), derived_from=load(PROTOCOL)["step09_sha256"],
              h=120, paths=64, paired_dates=54, blinded_dates=54, matched_fixed=108))
    print(scores[scores.split == "combined"].pivot(index=["phase", "asset"], columns="method",
                                                   values="brier").round(5).to_string())
    print(pairs[pairs.reference == "pooled_fixed"].round(5).to_string(index=False))


if __name__ == "__main__":
    run()
