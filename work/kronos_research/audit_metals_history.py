"""Reconcile studies 29-31 with archived endpoints without network or ML libraries."""
from hashlib import sha256
import json
from math import isclose, log1p
from statistics import fmean, pstdev

from . import series_29_metals_history as price
from . import series_30_metals_ratio as ratio
from . import series_31_metals_intervals as risk
from .audit_excursions import check
from .plot_metals_history import render_html
from .report_metals_history import reports

# Captured from the verified source timeline before the new GPU run completed.
CLOCK = "ecf7194b45722859953e014ec3788115638930392ecf9ca864c21b0e6e03ea1f"
LABELS = "a37095b7bf24a0275fcef10a0215000d0ce665a0ede5d86860f50a1cee360628"
NAMES = ("29_metals_history", "30_metals_ratio", "31_metals_intervals")


def load(path):
    return json.loads(path.read_bytes())


def validate_archive(series):
    folder = series / NAMES[0]
    prev = series / "28_metals"
    assert sha256((prev/"verification.json").read_bytes()).hexdigest() == load(folder/"protocol.json")["source28"]
    old = load(prev/"samples.json")
    archive = load(folder/"endpoints.json")
    assert archive["model"] == old["model"] and archive["protocol"] == price.PLAN
    assert archive["parity"]["passed"] is True and archive["parity"]["start_length"] == 400
    assert set(archive["source"]) == {*old["source"],"series_29_paths.py"}
    for name, digest in archive["source"].items():
        assert sha256((series.parents[1]/"work/kronos_research"/name).read_bytes()).hexdigest() == digest
    rows = archive["results"]
    clock = [{k:v for k,v in r.items() if k not in ("realized","samples")} for r in rows]
    assert sha256(json.dumps(clock, sort_keys=True, separators=(",",":")).encode()).hexdigest() == CLOCK
    returns = [round(r["realized"] * 1e12) for r in rows]
    assert sha256(json.dumps(returns).encode()).hexdigest() == LABELS
    # The December file, unlike the main archive, is ordered by symbol.
    reused = {(r["symbol"], r["issue"]): r for r in old["results"] + load(prev/"december.json")["rows"]}
    assert len(reused) == 218 and len(rows) == 1272
    for item in rows[1054:]:
        origin = reused.pop((item["symbol"],item["issue"]))
        assert all(item[k] == origin[k] for k in ("due","seed","samples","realized"))
    assert not reused
    return rows


def verify_table(folder, file, keys, values):
    fields = keys.split()
    keyed = {tuple(str(r[k]) for k in fields): {k:v for k,v in r.items() if k not in fields}
             for r in values}
    assert len(keyed) == len(values) and keyed
    check(folder/file, keys, keyed)


def match_outputs(folder, tables):
    assert set(tables) == {f.name for f in folder.glob("*.csv")}
    for name, values in tables.items():
        if name == "scores.csv":
            keys = "group symbol method"
        elif name == "windows.csv":
            keys = "symbol index" + (" method" if "method" in values[0] else "")
        elif name == "comparisons.csv":
            keys = "group symbol" + (" baseline" if "baseline" in values[0] else "")
        else:
            assert name == "timing.csv"
            keys = "group symbol"
        verify_table(folder, name, keys, values)


def close(actual, expected):
    assert isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-11), (actual, expected)


def cross_checks(rows, a, b, c):
    """Independent causal and accounting checks at each issue and at group boundaries."""
    assert [len(t["windows.csv"]) for t in (a,b,c)] == [1256,1032,4128]
    assert [len(t["scores.csv"]) for t in (a,b,c)] == [189,45,36]
    assert len(b["comparisons.csv"]) == 18 and len(c["comparisons.csv"]) == 9
    assert all(r["n"] == 370 for r in a["scores.csv"] if r["group"] == "joint_clean")
    assert sum(1 for r in a["windows.csv"] if not r["joint_clean"]) == 298
    forecasts = {(r["index"],r["symbol"]):r for r in a["windows.csv"]}
    ratios = {(r["index"],r["symbol"]):r for r in b["windows.csv"]}
    bands = {(r["index"],r["symbol"],r["method"]):r for r in c["windows.csv"]}
    actuals = [[r["realized"] for r in rows[j::2]] for j in range(2)]
    levels = [0.]
    for gold, silver in zip(*actuals):
        levels.append(levels[-1] + log1p(gold) - log1p(silver))
    for j,s in enumerate(price.SYMBOLS):
        actual = actuals[j]
        means = [fmean(r["samples"]) for r in rows[j::2]]
        for i in range(8,636):
            x = forecasts[i,s]
            close(x["raw"], means[i])
            for key, pred in (("raw",means[i]), ("flat",0.), ("calibrated",x["scale"]*means[i])):
                close(x[key+"_error"], 100*abs((1+pred)/(1+actual[i])-1))
            if i in (8, 119, 120, 300, 526, 527, 635):
                past = list(zip(means[:i],actual[:i]))
                best = min((k/20 for k in range(21)),
                           key=lambda v: sum(100*abs(f*v-y)/(1+y) for f,y in past))
                close(x["scale"], best)
            if i < 120:
                continue
            p = ratios[i,s]
            assert p["train_n"] == i-20 and p["issue"] == x["issue"] and p["due"] == x["due"]
            close(p["momentum"],actual[i-1])
            close(p["raw"], means[i])
            close(p["spread3"],levels[i]-levels[i-3])
            subset = levels[i-19:i+1]
            sd = pstdev(subset)
            close(p["ratio_z"], (levels[i]-fmean(subset))/sd if sd else 0.)
            for method in risk.METHODS:
                w = bands[i,s,method]
                assert (w["issue"], w["due"]) == (x["issue"],x["due"])
                assert w["below"]+w["above"]+w["covered"] == 1
                lo,hi = w["lower"], w["upper"]
                close(w["winkler"], w["width"] + 2000*abs(actual[i]-min(hi,max(lo,actual[i]))))
                if method == "kronos_cal":
                    assert lo <= x["q05"] <= x["q95"] <= hi
                if method == "flat_cal":
                    close(lo,-hi)
            if i in (120, 121, 526, 527, 635):
                for method in ("flat_cal","kronos_cal"):
                    scores = []
                    for t in range(i-100,i):
                        values = sorted(rows[2*t+j]["samples"])
                        low = .85*values[3]+.15*values[4] if method=="kronos_cal" else 0.
                        high = .15*values[-5]+.85*values[-4] if method=="kronos_cal" else 0.
                        scores.append(max(0., low-actual[t],actual[t]-high)/max(pstdev(actual[t-20:t]),1e-8))
                    pad = sorted(scores,reverse=True)[9]*max(pstdev(actual[i-20:i]),1e-8)
                    close(bands[i,s,method]["lower"], (x["q05"] if method=="kronos_cal" else 0.)-pad)
                    close(bands[i,s,method]["upper"], (x["q95"] if method=="kronos_cal" else 0.)+pad)


def check_metal_history(series):
    if not __debug__:
        raise RuntimeError("Run without -O")
    rows = validate_archive(series)
    tables = []
    for name, study in zip(NAMES, (price,ratio,risk), strict=True):
        folder = series/name
        t = study.calculate(folder)
        match_outputs(folder,t)
        tables.append(t)
        print(name,"verified",len(t["windows.csv"]),"rows and",len(t["scores.csv"]),"scores")
    cross_checks(rows,*tables)
    for name, content in reports(series).items():
        assert (series/name/"report.md").read_bytes() == content, name
    assert (series.parents[1]/"docs/metals-history.html").read_bytes() == render_html(series/NAMES[0])
    print("Verified 628 paired dates, 218 reused endpoints, 516 ratio and interval dates")
