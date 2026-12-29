"""Independently recompute study 25 scores, turnover and stresses from paired dates."""
from collections import defaultdict
from math import isclose, isfinite, sqrt
from statistics import mean, median, stdev

from .audit_excursions import check, rows
from .audit_monthly_scores import ASSETS, GROUPS


METHODS = ("s0", "s1", "s2", "pooled3")
PAIRS = (("pool400", "flat"), ("pool1024", "flat"), ("pool1024", "pool400"),
         ("pool400", "orig400"), ("pool1024", "orig1024"), ("orig400", "flat"), ("orig1024", "flat"))


def panel(path):
    dates = defaultdict(dict)
    for row in rows(path):
        t, asset, n = (row[k] for k in ("issued_at", "asset", "lookback"))
        assert asset in ASSETS and n in ("400", "1024") and (asset,n) not in dates[t]
        r = {k:float(row[k]) for k in ("anchor", "actual", "entry", *METHODS)}
        assert all(isfinite(x) and x>0 for x in r.values())
        r["short"] = 100*(.9995*.999 - r["actual"]/r["entry"]*1.0005*1.001)
        assert isclose(r["short"], float(row["short_pct"]), abs_tol=1e-9)
        names = ["all", t[:4]]
        if int(row["overlap_16_18"]) == 0:
            names.append(GROUPS[1])
            if int(row["seen_03"]) == 0:
                names.append(GROUPS[2])
                if int(row["overlap_09"]) == 0:
                    names.append(GROUPS[3])
        dates[t][asset,n] = names, r
    groups = defaultdict(lambda:defaultdict(list))
    for t, same_date in sorted(dates.items()):
        assert len(same_date) == 4 and len({tuple(names) for names,_ in same_date.values()}) == 1
        for (asset,n), (names,r) in same_date.items():
            for group in names:
                groups[group,asset][n].append(r)
    counts = dict(zip(GROUPS, (58,46,14,12)))
    counts.update({"2022":11, "2023":11, "2024":12, "2025":12, "2026":12})
    assert len(groups) == 18
    for (group,asset), lengths in groups.items():
        a, b = lengths["400"], lengths["1024"]
        assert len(a) == len(b) == counts[group]
        assert all(x[k] == y[k] for x,y in zip(a,b) for k in ("anchor","entry","actual"))
        yield group, asset, lengths


def stability(data):
    def sign(x, ref):
        return (x>ref)-(x<ref)
    spans, votes, switches, changes = [], [], [], []
    for r in data:
        p = r["anchor"]
        batch = [r[k] for k in METHODS[:3]]
        spans.append(100*(max(batch)-min(batch))/p)
        votes.append({sign(x,p) for x in batch})
        old, new, actual = (sign(r[k],p) for k in ("s0","pooled3","actual"))
        switches.append((old,new))
        changes.append((actual*new>0)-(actual*old>0))
    return dict(dates=len(data), disagreement=sum(len(v)>1 for v in votes),
                changed=sum(a!=b for a,b in switches), all_down=votes.count({-1}), all_up=votes.count({1}),
                retained_down=switches.count((-1,-1)), added_down=sum(a>=0>b for a,b in switches),
                removed_down=sum(a<0<=b for a,b in switches), gained_hits=changes.count(1),
                lost_hits=changes.count(-1), median_range_pp=median(spans), max_range_pp=max(spans))


def stress(net):
    # Ascending order, append one extra loss with the historical worst doubled.
    n = len(net)
    assert n>5 and net[0]<0 and stdev(net)>0
    extra = [2*net[0]]
    return dict(trades=n, net_pct=mean(net), worst_pct=net[0], drop1_pct=mean(net[:-1]),
                drop5_pct=mean(net[:-5]), add_loss_pct=mean(net+extra), both_pct=mean(net[:-5]+extra),
                t_naive=mean(net)*sqrt(n)/stdev(net))


def check_reseed_scores(folder):
    scores, direction, stresses, pairs, bounds = {}, {}, {}, {}, {}
    for group, asset, lengths in panel(folder/"windows.csv"):
        errors, hits = {}, {}
        for n, data in lengths.items():
            key = group, asset, n
            direction[key] = stability(data)
            flat = errors["flat"] = [100*abs(r["anchor"]-r["actual"])/r["actual"] for r in data]
            for method in METHODS:
                err = [100*abs(r[method]-r["actual"])/r["actual"] for r in data]
                hit = [(r[method]-r["anchor"])*(r["actual"]-r["anchor"])>0 for r in data]
                down = [r for r in data if r[method]<r["anchor"]]
                net = sorted(r["short"] for r in down)
                scores[*key,method] = dict(dates=len(data),flat_mape=mean(flat),mape=mean(err),
                    delta_pp=mean(err)-mean(flat), wins_vs_flat=sum(a<b for a,b in zip(err,flat)), hits=sum(hit),
                    actual_down=sum(r["actual"]<r["anchor"] for r in data), down_signals=len(net),
                    down_hits=sum(r["actual"]<r["anchor"] for r in down), wins=sum(v>0 for v in net),
                    mean_net_pct=mean(net) if net else "", per_date_pct=sum(net)/len(data),
                    always_short_pct=mean(r["short"] for r in data))
                if group in GROUPS[:2]:
                    stresses[*key,method] = stress(net)
                if method in ("s0", "pooled3"):
                    name = ("orig" if method=="s0" else "pool")+n
                    errors[name], hits[name] = err, hit
        if group in GROUPS:
            for left,right in PAIRS:
                key = group,asset,left,right
                diffs = [x-y for x,y in zip(errors[left],errors[right])]
                gains = [] if right=="flat" else [x-y for x,y in zip(hits[left],hits[right])]
                bounds[key] = min(diffs), max(diffs)
                pairs[key] = dict(dates=len(diffs), delta_pp=mean(diffs), smaller_error=sum(d<0 for d in diffs),
                    larger_error=sum(d>0 for d in diffs), gained_hits=gains.count(1) if gains else "",
                    lost_hits=gains.count(-1) if gains else "")

    # Full replay tests bootstrap draws. Every resampled mean stays within the observed range.
    for r in rows(folder/"paired.csv"):
        key = r["group"],r["asset"],r["left"],r["right"]
        a,b = bounds[key]
        lo,hi = float(r["low_pp"]),float(r["high_pp"])
        assert isfinite(lo) and isfinite(hi) and a-1e-9 <= lo <= hi <= b+1e-9, key
        pairs[key].update(low_pp=lo, high_pp=hi)
    assert [len(t) for t in (scores,direction,stresses,pairs)] == [144,36,32,56]
    check(folder/"scores.csv","group asset lookback method",scores)
    check(folder/"stability.csv","group asset lookback",direction)
    check(folder/"stress.csv","group asset lookback method",stresses)
    check(folder/"paired.csv","group asset left right",pairs)
    print("25 verified 144 scores, 36 direction checks, 32 stress summaries and 56 paired comparisons")
