"""Test conditional probabilities and simulated spot costs on stored H120 paths."""
import numpy as np
import pandas as pd

from series_common import ASSETS, DIR, DATES, cache_jobs, frames, load, sample, save, sha


PROTOCOL = DIR / "09_probability/protocol.json"
BINS = ("low", "middle", "high")
FEE, SLIP = 0.001, 0.0005


def observation(phase, split, asset, issued_at, anchor, paths, truth):
    assert paths.shape == (64, 120) and len(truth) == 120
    assert np.isfinite(paths).all() and np.all(paths > 0) and np.all(truth > 0)
    assert truth[-1] != anchor
    fraction = float((paths[:, -1] > anchor).mean())
    signal = BINS[int(fraction >= .4) + int(fraction >= .6)]
    buy = truth[0] * (1 + SLIP) * (1 + FEE)
    sell = truth[-1] * (1 - SLIP) * (1 - FEE)
    return dict(phase=phase, split=split, asset=asset, issued_at=issued_at,
                due=issued_at + pd.Timedelta(hours=120), anchor=anchor,
                fraction=fraction, signal=signal, entry=truth[0], exit=truth[-1],
                up=int(truth[-1] > anchor), net_pct=100 * (sell / buy - 1))


def read_windows():
    data = frames()
    rows = []
    for job in cache_jobs():
        split, asset, t = job[:3]
        assert split in ("validation", "calibration", *DATES)
        label = split if split in DATES else "train"
        _, anchor, paths, truth = sample(data, job)
        rows.append(observation("recent", label, asset, t, anchor, paths, truth))
    folder = DIR / "03_history"
    checks = load(folder / "verification.json")
    assert sha(folder / "windows_h1.csv") == checks["input_sha256"]
    assert sha(folder / "manifest.json") == checks["files"]["manifest.json"]
    bars = pd.read_csv(folder / "windows_h1.csv", parse_dates=["issued_at", "timestamp"])
    jobs = load(folder / "manifest.json")["samples"]
    dates = sorted({pd.Timestamp(j["issue"]) for j in jobs})
    assert len(dates) == 41
    for job in jobs:
        t, asset = pd.Timestamp(job["issue"]), job["asset"]
        x = bars[(bars.issued_at == t) & (bars.asset == asset)]
        assert len(x) == 520 and x.timestamp.iloc[400] == t
        assert x.timestamp.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()
        source = folder / "samples" / job["name"]
        assert sha(source) == job["sha256"]
        with np.load(source, allow_pickle=False) as archive:
            paths = archive["closes"].astype(float)
        label = "train" if t in dates[:12] else "test"
        rows.append(observation("early", label, asset, t, x.close.iloc[399],
                                paths, x.close.iloc[400:].to_numpy()))
    table = pd.DataFrame(rows).sort_values(["issued_at", "asset"]).reset_index(drop=True)
    assert len(table) == 192 and not table.duplicated(["asset", "issued_at"]).any()
    assert table.groupby("issued_at").asset.agg(set).apply(lambda v: v == set(ASSETS)).all()
    assert table.issued_at.drop_duplicates().diff().dropna().ge(pd.Timedelta(hours=120)).all()
    return table


def estimate(train):
    # The prior and likelihood use the same smoothed joint distribution.
    cells = pd.crosstab(train.signal, train.up).reindex(index=BINS, columns=[0, 1], fill_value=0)
    joint = cells + 1
    prior = joint[1].sum() / joint.to_numpy().sum()
    likelihood = joint / joint.sum(axis=0)
    numer = prior * likelihood[1]
    posterior = numer / (numer + (1 - prior) * likelihood[0])
    np.testing.assert_allclose(posterior, joint[1] / joint.sum(axis=1), atol=1e-12, rtol=0)
    return pd.DataFrame(dict(n_train=cells.sum(axis=1), up_train=cells[1], prior=prior,
                             given_up=likelihood[1], given_down=likelihood[0], bayes=posterior,
                             training_net_pct=train.groupby("signal").net_pct.mean()))


def evaluate(phase, split, part, scores, reliability, costs):
    for asset in ["ALL", *ASSETS]:
        frame = part if asset == "ALL" else part[part.asset == asset]
        meta = dict(phase=phase, split=split, asset=asset)
        for key in BINS:
            g = frame[frame.signal == key]
            reliability.append(dict(**meta, signal=key, n=len(g), dates=g.issued_at.nunique(),
                                    up=int(g.up.sum()), up_rate=g.up.mean(), raw=g.fraction.mean(),
                                    calibrated=g.bayes.mean(), net_pct=g.net_pct.mean()))
        baseline = (frame.prior - frame.up) ** 2
        for method in ["half", "prior", "fraction", "bayes"]:
            err = (frame[method] - frame.up) ** 2
            paired = (err - baseline).groupby(frame.issued_at).mean().to_numpy()
            idx = np.random.default_rng(20261228).integers(len(paired), size=(10000, len(paired)))
            lo, hi = np.percentile(paired[idx].mean(axis=1), [2.5, 97.5])
            scores.append(dict(**meta, method=method, dates=len(paired), n=len(frame),
                               brier=err.mean(), vs_prior=paired.mean(), lo=lo, hi=hi))
        for rule in ["cash", "all", "train_mean", "high", "bin_mean"]:
            take = frame[rule]
            net = frame.net_pct.where(take, 0)
            costs.append(dict(**meta, rule=rule, n=len(frame), accepted=int(take.sum()),
                              wins=int((net > 0).sum()), mean_per_window_pct=net.mean(),
                              mean_per_trade_pct=net[take].mean()))


def run():
    assert sha(PROTOCOL) == "db03ec918d74f32819ba4fbb042b6ebad6e6d458cf417d2b61cddf36342c3eb1"
    data = read_windows()
    estimates, scored, scores, reliability, costs = [], [], [], [], []
    for phase, block in data.groupby("phase"):
        train, test = block[block.split == "train"], block[block.split != "train"]
        assert train.due.max() <= test.issued_at.min()
        assert (len(train), len(test)) == ((24, 58) if phase == "early" else (60, 50))
        fit = estimate(train)
        estimates.append(fit.reset_index().assign(phase=phase, last_due=train.due.max(),
                                                  first_test=test.issued_at.min()))
        z = test.join(fit[["prior", "bayes", "training_net_pct"]], on="signal", validate="many_to_one")
        z["half"] = .5
        z["cash"], z["all"] = False, True
        z["high"] = z.signal == "high"
        z["bin_mean"] = z.training_net_pct > 0
        z["train_mean"] = train.net_pct.mean() > 0
        assert z[["prior", "bayes"]].notna().all().all()
        scored.append(z)
        evaluate(phase, "combined", z, scores, reliability, costs)
        if phase == "recent":
            for split, subset in z.groupby("split"):
                assert set(subset.issued_at) == set(DATES[split])
                evaluate(phase, split, subset, scores, reliability, costs)
    tables = {"fit.csv": pd.concat(estimates), "development.csv": data[data.split == "train"],
              "windows.csv": pd.concat(scored), "scores.csv": pd.DataFrame(scores),
              "reliability.csv": pd.DataFrame(reliability), "costs.csv": pd.DataFrame(costs)}
    save("09_probability", __file__, tables, {}, dict(protocol_sha256=sha(PROTOCOL), h=120,
         samples=64, development=84, scored=108, fee_per_side=FEE, slip_per_side=SLIP, entry_delay_h=1))
    for key in ["fit.csv", "scores.csv", "reliability.csv", "costs.csv"]:
        report = tables[key]
        if key != "fit.csv":
            report = report[(report.asset == "ALL") & (report.split == "combined")]
        print(report.round(5).to_string(index=False))


if __name__ == "__main__":
    run()
