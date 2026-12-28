"""Monthly H120 stress test. Score frozen samples, keeping reused labels visible."""
from pathlib import Path
from hashlib import sha256
import pandas as pd
import numpy as np
from math import sqrt

from series_common import DIR, save, load, sha
from series_20_data import BASE, H, read
from series_20_paths import PLAN, calendar, inputs, read_sample, LOOKBACKS
from series_21_barriers import short_pct

EARLY = DIR/"03_history"
ORIGINS = {"16_context":"c6a31eda9198debe1af445f9ada90d616c08ab6f500382a247016c8d0919129b",
           "18_replication":"052ae111310a29a173ff91bd828ec69fc598b6e68a19084e673f77027759d33f"}


def periods():
    parts = []
    for name,expected in ORIGINS.items():
        path = DIR/name/"windows.csv"
        assert sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==expected
        part = pd.read_csv(path,parse_dates=["issued_at","due"])
        parts.append(part[["issued_at","due"]].drop_duplicates())
    old = pd.concat(parts,ignore_index=True)
    assert len(old)==53 and old.issued_at.nunique()==53 and (old.due==old.issued_at+120*H).all()
    return old


def observations(data,files):
    old = periods()
    dev = DIR/"09_probability/development.csv"
    assert sha(dev)==load(dev.with_name("verification.json"))["files"][dev.name]
    prior = pd.read_csv(dev,parse_dates=["issued_at","due"])[["issued_at","due"]].drop_duplicates()
    assert len(prior)==42 and prior.due.eq(prior.issued_at+120*H).all()
    archived = {x["name"]:x for x in load(EARLY/"manifest.json")["samples"]}
    rows = {}
    for (path,meta,ctx),item in zip(inputs(data),files,strict=True):
        assert item==dict(file=path.name,sha256=sha(path))
        v = read_sample(path,meta)
        t,a,n = pd.Timestamp(meta["issued_at"]),meta["asset"],meta["lookback"]
        due = t+120*H
        p = data[a].close
        code = a+t.strftime("_%Y%m%d.npz")
        anchor = p.at[t-H]
        assert anchor==ctx.iloc[-1].close
        if n==400:
            assert (a,t) not in rows
            hits = old[(old.issued_at<due)&(old.due>t)]
            entry,actual = p.at[t],p.at[due-H]
            rows[a,t] = dict(asset=a,issued_at=t,due=due,overlap_16_18=len(hits),
                             overlap_09=int(((prior.issued_at<due)&(prior.due>t)).sum()),
                             seen_03=int(code in archived),anchor=anchor,entry=entry,actual=actual,
                             flat_ape=100*abs(anchor-actual)/actual,short_pct=short_pct(entry,actual,1))
            if code in archived:
                saved = EARLY/"samples"/code
                assert sha(saved)==archived[code]["sha256"] and meta["seed"]==archived[code]["seed"]
                with np.load(saved,allow_pickle=False) as z:
                    assert z["closes"].shape==v.shape
                    rows[a,t]["changed_03"] = int((v!=z["closes"]).sum())
            else:
                rows[a,t]["changed_03"] = -1
        r = rows[a,t]
        pred = v[:,-1].mean()
        assert pred!=anchor and r["anchor"]==anchor and r["actual"]!=anchor
        r["raw"+str(n)] = pred
        r["ape"+str(n)] = 100*abs(pred-r["actual"])/r["actual"]
        r["hit"+str(n)] = int((pred-anchor)*(r["actual"]-anchor)>0)
    return pd.DataFrame(rows.values())


def subsets(w):
    isolated = w[w.overlap_16_18==0]
    yield "all",w
    yield "no_16_18",isolated
    yield "no_03_16_18",isolated[isolated.seen_03==0]
    yield "no_03_09_16_18",isolated[(isolated.seen_03==0)&(isolated.overlap_09==0)]
    for y,part in w.groupby(w.issued_at.dt.year):
        yield str(y),part


def score(w):
    rows = []
    for group,part in subsets(w):
        for asset,d in part.groupby("asset"):
            for n in LOOKBACKS:
                down = d["raw"+str(n)]<d.anchor
                hit = d["hit"+str(n)]
                ape = d["ape"+str(n)]
                net = d.loc[down,"short_pct"]
                actual = d.actual<d.anchor
                rows.append(dict(group=group,asset=asset,lookback=n,dates=len(d),
                    flat_mape=d.flat_ape.mean(),raw_mape=ape.mean(),delta_pp=(ape-d.flat_ape).mean(),
                    wins_vs_flat=int((ape<d.flat_ape).sum()),hits=hit.sum(),actual_down=actual.sum(),
                    down_signals=down.sum(),down_hits=hit[down].sum(),up_hits=hit[~down].sum(),
                    wins=(net>0).sum(),mean_net_pct=net.mean(),per_date_pct=net.sum()/len(d),
                    always_short_pct=d.short_pct.mean(),drop_best_pct=net.sort_values(ascending=False).iloc[1:].mean()))
    return pd.DataFrame(rows)


def down_diagnostics(scores):
    """Describe historical bearish precision against the frequency of declines at the same dates."""
    out = []
    z = 1.959963984540054
    for r in scores.itertuples(index=False):
        n = r.down_signals
        freq = 100*r.actual_down/r.dates
        if n:
            p = r.down_hits/n
            center = (p*n + z*z/2)/(n + z*z)
            margin = z*sqrt(n*p*(1-p) + z*z/4)/(n + z*z)
            obs = 100*p
            lo,hi = 100*max(0,center-margin),100*min(1,center+margin)
        else:
            obs = lo = hi = np.nan
        out.append(dict(group=r.group,asset=r.asset,lookback=r.lookback,dates=r.dates,
                        down_signals=n,down_hits=r.down_hits,hit_pct=obs,unconditional_pct=freq,
                        difference_pp=obs-freq,wilson_low=lo,wilson_high=hi))
    return pd.DataFrame(out)


def uncertainty(w):
    """Both assets share each resampled month. No independence claim for serial market regimes."""
    rows = []
    for name,x in list(subsets(w))[:4]:
        dates = x.issued_at.nunique()
        assert dates > 1
        idx = np.random.default_rng(20261229).integers(0,dates,size=(10000,dates))
        for asset,z in [*x.groupby("asset"),("BOTH",x)]:
            g = z.groupby("issued_at")[["ape1024","ape400","flat_ape"]].mean().sort_index()
            assert len(g)==dates
            for a,b in [("ape1024","flat_ape"),("ape400","flat_ape"),("ape1024","ape400")]:
                diff = (g[a]-g[b]).to_numpy()
                lo,hi = np.quantile(diff[idx].mean(axis=1),[.025,.975])
                rows.append(dict(group=name,asset=asset,left=a,right=b,dates=dates,
                                 delta_pp=diff.mean(),low_pp=lo,high_pp=hi))
    return pd.DataFrame(rows)


def run():
    info = load(BASE/"inference.json")
    assert info["source"]==sha(Path(__file__).with_name("series_20_paths.py"))
    assert info["protocol"]==PLAN and info["sources"]==sha(BASE/"sources.json")
    assert [p["start_length"] for p in info["parity"] if p["passed"]]==list(LOOKBACKS)
    assert info["model"]==load(DIR/"18_replication/inference.json")["model"]
    for name,digest in info["engine"].items():
        assert sha(Path(__file__).with_name(name))==digest
    assert len(info["files"])==232
    data = read()
    dates = calendar(data)
    w = observations(data,info["files"])
    assert len(w)==116 and w.issued_at.nunique()==58 and (w.groupby("issued_at").asset.nunique()==2).all()
    assert (w.overlap_16_18==0).sum()==92 and w.seen_03.sum()==64
    assert [part.issued_at.nunique() for _,part in list(subsets(w))[:4]]==[58,46,14,12]
    scores = score(w)
    tables = {"calendar.csv":dates,"windows.csv":w,"scores.csv":scores,"paired.csv":uncertainty(w),
              "down.csv":down_diagnostics(scores)}
    save(BASE.name,__file__,tables,{"samples.json":info["files"]},
        dict(protocol_sha256=PLAN,inference_sha256=sha(BASE/"inference.json"),sources_sha256=info["sources"],
             reference_sha256=sha(EARLY/"manifest.json"),cost_script=sha(Path(__file__).with_name("series_21_barriers.py")),
             origins_lf=ORIGINS,matched=len(w),additional_batches=len(info["files"]),dates=58,
             no_16_18=46,no_03_16_18=14,no_03_09_16_18=12,bootstrap_draws=10000,bootstrap_seed=20261229))


if __name__=="__main__":
    run()
