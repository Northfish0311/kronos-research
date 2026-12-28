"""Independent monthly endpoint, cost and paired-date checks for study 20."""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from math import isclose, isfinite
from statistics import mean

from .audit_excursions import check, rows


ASSETS = ("BTCUSDT", "ETHUSDT")
GROUPS = ("all", "no_16_18", "no_03_16_18", "no_03_09_16_18")
CONTRASTS = (("ape1024", "flat_ape"), ("ape400", "flat_ape"), ("ape1024", "ape400"))


def summarize(items, n):
    down = [r for r in items if r["down"+n]]
    net = sorted(r["short_pct"] for r in down)
    delta = [r["ape"+n]-r["flat_ape"] for r in items]
    hits = sum(r["hit"+n] for r in items)
    correct = sum(r["actual_down"] for r in down)
    return dict(dates=len(items), flat_mape=mean(r["flat_ape"] for r in items),
                raw_mape=mean(r["ape"+n] for r in items), delta_pp=mean(delta),
                wins_vs_flat=sum(v < 0 for v in delta), hits=hits,
                actual_down=sum(r["actual_down"] for r in items), down_signals=len(down),
                down_hits=correct, up_hits=hits-correct, wins=sum(v > 0 for v in net),
                mean_net_pct=mean(net) if net else "", per_date_pct=sum(net)/len(items),
                always_short_pct=mean(r["short_pct"] for r in items),
                drop_best_pct=mean(net[:-1]) if len(net) > 1 else "")


def check_monthly_scores(root):
    base = root / "outputs/kronos-series-20261227"
    folder = base / "20_history"
    parse = datetime.fromisoformat
    prior = {(parse(r["issued_at"]), parse(r["due"])) for panel in ("16_context", "18_replication")
             for r in rows(base / panel / "windows.csv")}
    archive = json.loads((base/"03_history/manifest.json").read_text(encoding="utf-8"))
    earlier = {(r["asset"], parse(r["issue"])) for r in archive["samples"]}
    dev = {(parse(r["issued_at"]),parse(r["due"])) for r in rows(base/"09_probability/development.csv")}
    assert len(dev)==42
    assert len(prior) == 53 and len(earlier) == 82
    groups = defaultdict(lambda: defaultdict(dict))
    for r in rows(folder/"windows.csv"):
        t, due, asset = parse(r["issued_at"]), parse(r["due"]), r["asset"]
        assert asset in ASSETS and asset not in groups["all"][t]
        assert 2022 <= t.year <= 2026 and t == datetime(t.year, t.month, 15, 12, tzinfo=timezone.utc)
        assert due == t+timedelta(hours=120)
        overlap = sum(max(t, start) < min(due, end) for start, end in prior)
        overlap_dev = sum(max(t, start) < min(due, end) for start, end in dev)
        assert int(r["overlap_09"])==overlap_dev
        seen = (asset, t) in earlier
        assert int(r["overlap_16_18"]) == overlap and int(r["seen_03"]) == seen
        assert (0 <= int(r["changed_03"]) <= 64*120) if seen else int(r["changed_03"]) == -1
        p, entry, y = (Decimal(r[k]) for k in ("anchor", "entry", "actual"))
        assert min(p, entry, y) > 0 and p != y
        # One unit short at the delayed close, then cover at expiry. Fixed pre-cost notional.
        net = (entry*1999*999 - y*2001*1001)/(20000*entry)
        x = dict(flat_ape=float(100*abs(p-y)/y), short_pct=float(net))
        for n in ("400", "1024"):
            pred = Decimal(r["raw"+n])
            assert pred > 0 and pred != p
            x["ape"+n] = float(100*abs(pred-y)/y)
            x["hit"+n] = int((pred < p) == (y < p))
        for field, value in x.items():
            assert isclose(float(r[field]), value, rel_tol=1e-12, abs_tol=1e-9), (asset,t,field)
        x.update(actual_down=y < p, down400=Decimal(r["raw400"]) < p, down1024=Decimal(r["raw1024"]) < p)
        groups["all"][t][asset] = groups[str(t.year)][t][asset] = x
        if not overlap:
            groups["no_16_18"][t][asset] = x
            if not seen:
                groups["no_03_16_18"][t][asset] = x
                if not overlap_dev:
                    groups["no_03_09_16_18"][t][asset] = x

    assert [len(groups[k]) for k in GROUPS] == [58, 46, 14, 12]
    scores, paired = {}, {}
    for group, dates in groups.items():
        assert all(set(pair) == set(ASSETS) for pair in dates.values())
        for asset in ASSETS:
            for n in ("400", "1024"):
                scores[group, asset, n] = summarize([pair[asset] for pair in dates.values()], n)
        if group in GROUPS:
            for left, right in CONTRASTS:
                for asset in (*ASSETS, "BOTH"):
                    coins = ASSETS if asset == "BOTH" else (asset,)
                    diff = [mean(pair[a][left]-pair[a][right] for a in coins) for pair in dates.values()]
                    paired[group, asset, left, right] = diff
    assert (len(scores), len(paired)) == (36, 36)
    down = {}
    for key,r in scores.items():
        n,k = r["down_signals"],r["down_hits"]
        freq = 100*r["actual_down"]/r["dates"]
        lo = hi = pct = gap = ""
        if n:
            pct = 100*k/n
            gap = pct-freq
            # Solve the score test quadratic for the two confidence limits.
            z2 = 3.841458820694124
            a,b,c = n*(n+z2), -(2*n*k+z2*n), k*k
            rad = (b*b-4*a*c)**0.5
            lo,hi = 50*(-b-rad)/a,50*(-b+rad)/a
        down[key] = dict(dates=r["dates"],down_signals=n,down_hits=k,hit_pct=pct,
                         unconditional_pct=freq,difference_pp=gap,wilson_low=lo,wilson_high=hi)
    check(folder/"down.csv", "group asset lookback", down)
    check(folder/"scores.csv", "group asset lookback", scores)
    for r in rows(folder/"paired.csv"):
        key = tuple(r[k] for k in ("group", "asset", "left", "right"))
        diff = paired.pop(key)
        lo, hi = float(r["low_pp"]), float(r["high_pp"])
        assert int(r["dates"]) == len(diff) and isclose(float(r["delta_pp"]), mean(diff), abs_tol=1e-9), key
        # The full replay verifies the RNG draws. Every resampled mean lies within the observed range.
        assert isfinite(lo) and isfinite(hi) and min(diff)-1e-9 <= lo <= hi <= max(diff)+1e-9, key
    assert not paired
    print("20 verified monthly endpoints, 36 scores and 36 paired contrasts")
