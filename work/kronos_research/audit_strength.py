"""Independent decimal and average-rank audit of study 22, standard library only."""
from decimal import Decimal
from statistics import correlation, mean
from datetime import datetime

from .audit_excursions import check, rows


def spearman(x, y):
    def ranks(values):
        return [sum(v < w for v in values) + (1 + values.count(w))/2 for w in values]
    if len(set(x)) < 2 or len(set(y)) < 2:
        return ""
    return correlation(ranks(x), ranks(y))


def rank_summary(items, bearish):
    p = [r["predicted_pct"] for r in items]
    y = [r["actual_pct"] for r in items]
    hits = [r["hit"] for r in items]
    size = list(map(abs, p))
    return dict(n=len(items), hits=sum(hits), signed_vs_signed=spearman(p, y),
                signed_vs_up=spearman(p, [v > 0 for v in y]),
                size_vs_size=spearman(size, list(map(abs, y))), size_vs_hit=spearman(size, hits),
                decline_vs_net=spearman(size, [r["net_pct"] for r in items]) if bearish else "")


def screen_summary(dates, bp):
    active = {t:r for t,r in dates.items() if r[f"short_{bp}bp"]}
    net = {t:r["net_pct"] for t,r in active.items()}
    n, count = len(dates), len(active)
    assert count >= 2
    hits = sum(r["actual"] < r["anchor"] for r in active.values())
    wins = sum(v > 0 for v in net.values())
    best = max(net, key=net.get)
    reduced = [v for t,v in net.items() if t != best]
    without = [net.get(t, 0) for t in dates if not t.startswith("2026-01-29 ")]
    return dict(dates=n, trades=count, coverage_pct=100*count/n,
                down_hits=hits, hit_pct=100*hits/count, wins=wins, win_pct=100*wins/count,
                mean_net_pct=mean(net.values()), per_date_pct=sum(net.values())/n,
                best_at=best, best_pct=net[best], drop_best_pct=mean(reduced),
                drop_best_per_date_pct=sum(reduced)/(n-1), without_jan29_pct=mean(without))


def check_strength(root):
    base = root / "outputs/kronos-series-20261227"
    dest = base / "22_strength"
    # Study 21's hold rows have also been rebuilt from the source candles by check_excursions.
    hold = [r for r in rows(base/"21_barriers/windows.csv")
            if r["rule"] == "hold" and r["bound"] == "favorable"]
    assert len(hold) == len({r["issued_at"] for r in hold}) == 53
    assert sum(r["issued_at"].startswith("2026-01-29 ") for r in hold) == 1
    windows, scores, ranks = {}, {}, {}
    for signal in ("raw400", "raw1024"):
        for r in hold:
            a, p, e, y = (Decimal(r[k]) for k in ("anchor", signal, "entry", "actual"))
            net = 100*(Decimal(".9995")*Decimal(".999") - y/e*Decimal("1.0005")*Decimal("1.001"))
            short = {f"short_{bp}bp":p < a*(10000-bp)/10000 for bp in (0,10,30)}
            windows[r["issued_at"], signal] = dict(
                phase=r["phase"], due=r["due"], anchor=a, prediction=p, entry=e, actual=y,
                predicted_pct=100*(p/a-1), actual_pct=100*(y/a-1),
                hit=int((p-a)*(y-a)>0), net_pct=net, **short)
        for phase, count in (("early",28), ("recent",25), ("combined",53)):
            dates = {t:r for (t,s),r in windows.items() if s == signal and phase in (r["phase"], "combined")}
            assert len(dates) == count
            for bp in (0,10,30):
                scores[phase, signal, str(bp)] = screen_summary(dates, bp)
            for group in ("all", "down"):
                items = [r for r in dates.values() if group == "all" or r["prediction"] < r["anchor"]]
                ranks[phase, signal, group] = rank_summary(items, group == "down")
    check(dest/"windows.csv", "issued_at signal", windows)
    check(dest/"scores.csv", "phase signal threshold_bp", scores)
    check(dest/"ranks.csv", "phase signal group", ranks)
    print("22 verified 106 ETH forecasts, 18 screen summaries and 12 rank summaries")


def check_path_halves(root, read_closes):
    """A split of an existing batch, not another seed or independent validation."""
    folder = root/"outputs/kronos-series-20261227"
    split = []
    for r in rows(folder/"19_excursions/windows.csv"):
        if r["asset"]!="ETHUSDT":
            continue
        t = datetime.fromisoformat(r["issued_at"])
        a = float(r["anchor"])
        path = folder/r["source"]/"samples"/t.strftime("ETHUSDT_%Y%m%d.npz")
        ends = read_closes(path)[119::120]
        assert mean(ends)==float(r["raw1024"]) and len(ends)==64
        first,second = (100*(mean(chunk)/a-1) for chunk in (ends[:32],ends[32:]))
        if first*second<0:
            split.append((t,r["direction"]))
        if t.isoformat()=="2026-01-29T14:00:00+00:00":
            assert (round(first,5),round(second,5),sum(x<a for x in ends))==(.26359,-.26424,25)
            assert r["direction"]=="down"
    assert len(split)==4 and sum(direction=="down" for _,direction in split)==2
    assert any(t.isoformat()=="2026-01-29T14:00:00+00:00" for t,_ in split)
    print("22 ETH split-half signs differ on 4/53 dates, including 2/20 down signals")
