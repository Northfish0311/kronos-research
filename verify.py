"""Read-only audit of the saved primary BTC/ETH experiment, standard library only."""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean, pstdev
from datetime import datetime, timedelta, timezone
import csv
import hashlib
import json
import math
import re
import struct
import zipfile
from work.kronos_research.audit_risk import check_risk
from work.kronos_research.audit_ashare import check_ashare
from work.kronos_research.audit_cost import check_cost
from work.kronos_research.write_verification_2627 import FILES, EXTRA
from work.kronos_research.audit_excursions import check_excursions
from work.kronos_research.audit_strength import check_strength, check_path_halves
from work.kronos_research.audit_history import check_history
from work.kronos_research.audit_seeds import check_seeds
from work.kronos_research.plot_excursions import render_html
from work.kronos_research.plot_seeds import render_html as render_seeds
from work.kronos_research.series_24_stress import check_stress
from work.kronos_research.audit_monthly_seeds import check_monthly_seeds
from work.kronos_research.audit_reseed_scores import check_reseed_scores
from work.kronos_research.plot_monthly_seeds import render_html as render_monthly_seeds

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
BASE = OUT / "kronos-two-year-2026-11-02"
STUDY = OUT / "github-kronos-study-20261225"
FACTORS = OUT / "kronos-factors-20261227"
FWD = OUT / "kronos-forward-20261227"
STARS = OUT / "kronos-stars-20261227"
SERIES = OUT / "kronos-series-20261227"
ASSETS = ["BTCUSDT", "ETHUSDT"]
SCRIPTS = ROOT / "work/kronos_research"


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check(p, expected):
    if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Digest mismatch: {p.relative_to(ROOT)}")


def check_probabilities(prices):
    """Independent check from the archived signals, time boundaries and spot closes."""
    folder = SERIES / "09_probability"
    training = read_csv(folder/"development.csv")
    test = read_csv(folder/"windows.csv")
    assert (len(training), len(test)) == (84, 108)
    scores = read_csv(folder/"scores.csv")
    costs = read_csv(folder/"costs.csv")
    for phase, n, n_high, up in [("early", 58, 20, 10), ("recent", 50, 25, 13)]:
        train = [r for r in training if r["phase"] == phase]
        rows = [r for r in test if r["phase"] == phase]
        assert len(rows) == n
        assert max(datetime.fromisoformat(r["due"]) for r in train) <= min(
            datetime.fromisoformat(r["issued_at"]) for r in rows)
        for part in [train, rows]:
            assert len({(r["issued_at"], r["asset"]) for r in part}) == len(part)
            assert all(i == 2 for i in Counter(r["issued_at"] for r in part).values())
            for r in part:
                a, t = r["asset"], datetime.fromisoformat(r["issued_at"])
                assert a in ASSETS
                due = t + timedelta(hours=120)
                assert due == datetime.fromisoformat(r["due"])
                anchor, entry, end = (float(r[k]) for k in ("anchor","entry","exit"))
                if phase == "recent":
                    assert (anchor, entry, end) == (prices[a,t], prices[a,t+timedelta(hours=1)], prices[a,due])
                f = float(r["fraction"])
                assert 0 <= f <= 1 and (64*f).is_integer()
                assert r["signal"] == ("high" if f >= .6 else "middle" if f >= .4 else "low")
                assert int(r["up"]) == int(end > anchor)
                net = 100*(end/entry * .9995*.999/(1.0005*1.001)-1)
                assert math.isclose(net, float(r["net_pct"]), abs_tol=1e-9)
        for r in rows:
            prior = (sum(int(j["up"]) for j in train) + 3)/(len(train) + 6)
            group = [j for j in train if j["signal"] == r["signal"]]
            p = (sum(int(j["up"]) for j in group) + 1)/(len(group) + 2)
            assert math.isclose(prior, float(r["prior"])) and math.isclose(p, float(r["bayes"]))
        def combined(x):
            return x["phase"] == phase and x["asset"] == "ALL" and x["split"] == "combined"
        for method in ("prior", "fraction", "half", "bayes"):
            report, = [r for r in scores if combined(r) and r["method"] == method]
            observed = mean((float(r[method])-int(r["up"]))**2 for r in rows)
            assert math.isclose(observed, float(report["brier"]), abs_tol=1e-10)
        high = [r for r in rows if r["signal"] == "high"]
        assert len(high) == n_high and sum(int(r["up"]) for r in high) == up
        result, = [r for r in costs if combined(r) and r["rule"] == "high"]
        avg = mean(float(r["net_pct"]) for r in high)
        assert math.isclose(avg, float(result["mean_per_trade_pct"]), abs_tol=1e-9)
        by_day = defaultdict(float)
        for r in high:
            by_day[r["issued_at"]] += float(r["net_pct"])
        best = max(by_day, key=by_day.get)
        without = mean(float(r["net_pct"]) for r in high if r["issued_at"] != best)
        if phase == "recent":
            assert math.isclose(without, -.829099, abs_tol=1e-6)
        print(phase, "high", f"{up}/{n_high}", "mean net %", round(avg, 6),
              "excluding best total day", best[:10], round(without, 6))


def check_extensions(prices):
    """Rebuild study 10 counts and study 11 states with standard-library arithmetic."""
    prev = SERIES / "09_probability"
    dyn, state = SERIES / "10_dynamic", SERIES / "11_regime"
    for folder in (dyn, state):
        meta = load(folder/"verification.json")
        digest = load(folder/"protocol.json")["step09_sha256"]
        assert meta["derived_from"] == digest
        check(prev/"verification.json", digest)

    dev = indexed(prev/"development.csv", 84)
    test = indexed(prev/"windows.csv", 108)
    features = indexed(state/"features.csv", 192)
    running = indexed(dyn/"windows.csv", 108)
    frozen = indexed(state/"windows.csv", 108)
    assert dev.keys().isdisjoint(test) and features.keys() == dev.keys() | test.keys()
    assert running.keys() == frozen.keys() == test.keys()
    early = {}
    hour = timedelta(hours=1)
    for b in read_csv(SERIES/"03_history/windows_h1.csv"):
        early[b["asset"], datetime.fromisoformat(b["timestamp"])+hour] = float(b["close"])
    for k, r in {**dev, **test}.items():
        phase, a, t = k
        p = prices if phase == "recent" else early
        assert datetime.fromisoformat(r["due"]) == t + 120*hour
        assert (p[a,t], p[a,t+hour], p[a,t+120*hour]) == tuple(float(r[c]) for c in ("anchor","entry","exit"))
        f = features[k]
        assert datetime.fromisoformat(f["last_open"]) + hour == t
        assert f["signal"] == r["signal"] and f["up"] == r["up"] and f["split"] == r["split"]
        returns = [math.log(p[a,t-i*hour] / p[a,t-(i+1)*hour]) for i in range(399)]
        s = math.fsum(x*x for x in returns[:120])
        v = math.sqrt((s/120) / mean(x*x for x in returns[120:]))
        z = math.fsum(returns[:120])/math.sqrt(s)
        label = "high_vol" if v >= 1.5 else "uptrend" if z >= 1 else "downtrend" if z <= -1 else "range"
        assert label == f["state"] and float(f["last_close"]) == p[a,t]
        assert math.isclose(z, float(f["trend"]), abs_tol=1e-9)
        assert math.isclose(v, float(f["volatility_ratio"]), abs_tol=1e-9)

    def verify_rate(record, name, history):
        value = (1 + sum(int(x["up"]) for x in history))/(2 + len(history))
        assert math.isclose(float(record[name]), value, abs_tol=1e-12, rel_tol=0)

    for k, r in test.items():
        phase, a, t = k
        x, y = running[k], frozen[k]
        for q in (x, y):
            assert all(q[name] == r[name] for name in ("up", "split", "signal"))
        assert float(x["fraction"]) == float(r["fraction"]) and y["state"] == features[k]["state"]
        past = [f for i, f in features.items() if i[0] == phase and datetime.fromisoformat(f["due"]) <= t]
        start = [f for f in past if f["split"] == "train"]
        assert len(start) == (60 if phase == "recent" else 24)
        assert 2*int(x["dates"]) == len(past)
        assert x["last_due"] == max(f["due"] for f in past)
        for pop, select in [("pooled", past), ("asset", [f for f in past if f["asset"] == a])]:
            group = [f for f in select if f["signal"] == r["signal"]]
            assert len(group) == int(x[pop+"_n"])
            assert sum(int(f["up"]) for f in group) == int(x[pop+"_up"])
            verify_rate(x, pop+"_rate", select)
            verify_rate(x, pop+"_live", group)
            verify_rate(x, pop+"_fixed", [f for f in group if f["split"] == "train"])
        for name, cols in [("overall", ()), ("joint", ("state","signal")),
                           ("state_only", ("state",)), ("signal_only", ("signal",))]:
            group = [f for f in start if all(f[col] == y[col] for col in cols)]
            assert len(group) == int(y[name+"_n"])
            verify_rate(y, name, group)
    for folder, table, count in [(dyn, running, 96), (state, frozen, 60)]:
        scores = read_csv(folder/"scores.csv")
        assert len(scores) == count
        for record in scores:
            phase, split, asset, method = (record[i] for i in ("phase","split","asset","method"))
            sample = [r for (p,a,_), r in table.items() if p == phase
                      and split in ("combined", r["split"]) and asset in ("ALL", a)]
            assert len(sample) == int(record["n"])
            errors = [(float(r[method])-int(r["up"]))**2 for r in sample]
            assert math.isclose(mean(errors), float(record["brier"]), abs_tol=1e-12, rel_tol=0)
            assert sum(float(r[method]) == .5 for r in sample) == int(record["abstain"])
            assert sum((float(r[method])-.5)*(int(r["up"])-.5)>0 for r in sample) == int(record["hits"])
    print("PASS: 192 market states, 108 paired forecasts per method and 156 Brier summaries")
    check_ev({**dev, **test}, test)
    check_relative({**dev, **test}, test, {"early": early, "recent": prices})


def indexed(path, count, keys=("phase", "asset")):
    rows = read_csv(path)
    table = {(*(r[c] for c in keys), datetime.fromisoformat(r["issued_at"])): r for r in rows}
    assert len(table) == len(rows) == count
    return table


def near(actual, expected):
    assert math.isclose(float(actual), expected, abs_tol=1e-9, rel_tol=0), (actual, expected)


def select_rows(table, score):
    subset = [r for r in table.values() if score["asset"] in ("ALL", r["asset"])
              and r.get("phase") == score.get("phase") and r.get("h") == score.get("h")
              and score.get("split") in ("combined", r.get("split"))]
    pairs = Counter(r["issued_at"] for r in subset)
    assert len(subset) == int(score["n"]) and len(pairs) == int(score["dates"])
    assert set(pairs.values()) == {2 if score["asset"] == "ALL" else 1}
    return subset


def daily(rows, value):
    groups = defaultdict(list)
    for r in rows:
        groups[r["issued_at"]].append(value(r))
    return [mean(groups[t]) for t in sorted(groups)]


def check_delta(score, values, field, lower_is_better):
    near(score[field], mean(values))
    sign = -1 if lower_is_better else 1
    assert int(score["better"]) == sum(x*sign > 1e-12 for x in values)
    assert int(score["worse"]) == sum(x*sign < -1e-12 for x in values)
    # Exact seeded bootstrap percentiles are recomputed separately by replay.py.
    assert min(values)-1e-10 <= float(score["lo"]) <= float(score["hi"]) <= max(values)+1e-10


def check_ev(history, test):
    folder = SERIES/"13_ev"
    windows = indexed(folder/"windows.csv", 108)
    assert windows.keys() == test.keys()
    for (phase, a, t), row in windows.items():
        src = test[phase,a,t]
        assert all(row[c] == src[c] for c in ("signal", "split", "entry", "exit"))
        hist = [r for (p,_,_),r in history.items() if p == phase and datetime.fromisoformat(r["due"]) <= t]
        group = [r for r in hist if r["signal"] == src["signal"]]
        assert row["last_due"] == max(r["due"] for r in hist) and len(hist) == 2*int(row["dates"])
        assert len(group) == int(row["group_n"]) and int(row["group_positive"]) == sum(float(r["net_pct"])>0 for r in group)
        prior = mean(float(r["net_pct"]) for r in hist)
        estimate = (sum(float(r["net_pct"]) for r in group) + 10*prior)/(len(group)+10)
        gross_estimate = (100+estimate)*1.001*1.0005/(.999*.9995)-100
        ratio = float(src["exit"])/float(src["entry"])
        near(row["unconditional"], prior)
        near(row["expected"], estimate)
        near(row["expected_gross"], gross_estimate)
        near(row["net_pct"], float(src["net_pct"]))
        near(row["gross"], 100*(ratio-1))
        near(row["double_cost"], 100*(ratio*.999*.998/(1.001*1.002)-1))
        gates = dict(cash=False, all=True, high=src["signal"]=="high", fixed_bin=src["bin_mean"]=="True",
                     live_all=prior>0, live_net=estimate>0, live_gross=gross_estimate>0)
        assert all(row[c] == str(b) for c,b in gates.items())
    scores, paired = read_csv(folder/"scores.csv"), read_csv(folder/"paired.csv")
    assert len(scores) == 84 and len(paired) == 48
    for s in scores:
        rows = select_rows(windows, s)
        trades = [r for r in rows if r[s["rule"]] == "True"]
        assert int(s["accepted"]) == len(trades) and int(s["wins"]) == sum(float(r["net_pct"])>0 for r in trades)
        near(s["allocation_pct"], 100*len(trades)/len(rows))
        if trades:
            near(s["net_per_trade_pct"], mean(float(r["net_pct"]) for r in trades))
        for field, col in [("gross","gross"), ("net","net_pct"), ("double","double_cost")]:
            near(s[field+"_per_window_pct"], sum(float(r[col]) for r in trades)/len(rows))
        equity = peak = 100.
        drawdown = 0.
        for pnl in daily(rows, lambda r: float(r["net_pct"]) if r[s["rule"]] == "True" else 0):
            equity += pnl
            peak = max(peak, equity)
            drawdown = min(drawdown, 100*(equity/peak-1))
        near(s["cumulative_pct"], equity-100)
        near(s["drawdown_pct"], drawdown)
    for s in paired:
        assert s["rule"] == "live_net"
        diff = daily(select_rows(windows, s), lambda r: float(r["net_pct"]) *
                     ((r["live_net"] == "True") - (r[s["reference"]] == "True")))
        check_delta(s, diff, "difference_pp", False)
    print("PASS: 108 mature-history EV decisions and paired fixed-notional cost summaries")


def check_fit(params, train, test, predictions, specification):
    """Verify the first-order condition of the penalized fit using only mature labels."""
    assert params.keys() == specification.keys()
    for name, p in params.items():
        cols, w = p["features"], p["weights"]
        assert cols == specification[name] and len(w) == len(cols)+1
        assert p["n"] == len(train) and p["latest_label"] == max(r["due"] for r in train)
        assert p["latest_label"] <= min(r["issued_at"] for r in test.values())
        for i,c in enumerate(cols):
            values = [float(r[c]) for r in train]
            near(p["mean"][i], mean(values))
            near(p["std"][i], pstdev(values))

        def predict(r):
            x = [1.] + [max(-5., min(5., (float(r[c])-p["mean"][i])/p["std"][i])) for i,c in enumerate(cols)]
            score = sum(a*b for a,b in zip(x,w))
            return x, 1/(1+math.exp(-score))

        gradient = [0.] + [.1*v for v in w[1:]]
        for r in train:
            x, prob = predict(r)
            for i, v in enumerate(x):
                gradient[i] += v*(prob-int(r["up"]))/len(train)
        assert max(map(abs, gradient)) < 1e-9
        for key, record in test.items():
            near(predictions[key][name], predict(record)[1])


def check_brier(folder, windows, ref, count):
    scores = read_csv(folder/"scores.csv")
    assert len(scores) == count
    for s in scores:
        method = s["method"]
        rows = select_rows(windows, s)
        def loss(r, c):
            p = float(r[c])
            assert 0 <= p <= 1
            return (p-int(r["up"]))**2
        near(s["brier"], mean(loss(r,method) for r in rows))
        delta = daily(rows, lambda r: loss(r,method)-loss(r,ref))
        check_delta(s, delta, "vs_"+ref, True)
        assert int(s["hits"]) == sum((float(r[method])-.5)*(int(r["up"])-.5)>0 for r in rows)
        assert int(s["abstain"]) == sum(float(r[method]) == .5 for r in rows)
        if "vs_without_mini" in s:
            near(s["vs_without_mini"], mean(loss(r,method)-loss(r,"without_mini") for r in rows))
        else:
            assert int(s["actual_up"]) == sum(int(r["up"]) for r in rows)


def check_relative(history, test, prices):
    folder = SERIES/"14_relative"
    features = indexed(folder/"features.csv", 192)
    windows = indexed(folder/"windows.csv", 108)
    assert features.keys() == history.keys() and windows.keys() == test.keys()
    for k, src in history.items():
        phase, a, t = k
        f, p = features[k], prices[phase]
        assert all(f[c] == src[c] for c in ("split","due","fraction","signal","up"))
        assert datetime.fromisoformat(f["last_open"]) == t-timedelta(hours=1)
        assert int(f["eth"]) == int(a=="ETHUSDT")
        other, = set(ASSETS)-{a}
        times = [t-timedelta(hours=i) for i in range(400)]
        for name, series in [("own", [math.log(p[a,u]) for u in times]),
                             ("relative", [math.log(p[a,u]/p[other,u]) for u in times])]:
            near(f[name+"_ret"], series[0]-series[120])
            near(f[name+"_z"], (series[0]-mean(series[1:]))/pstdev(series[1:]))
        if k in test:
            assert all(windows[k][c] == src[c] for c in ("up","fraction","split"))
            near(windows[k]["fixed"], float(src["bayes"]))
            near(windows[k]["half"], .5)
    own, relative = ["own_ret","own_z"], ["relative_ret","relative_z"]
    spec = dict(mini=["eth","fraction"], own=["eth",*own], without_mini=["eth",*own,*relative],
                control=["eth","fraction",*own], candidate=["eth","fraction",*own,*relative])
    for phase in ("recent","early"):
        train = [f for k,f in features.items() if k[0]==phase and k not in test]
        target = {k:features[k] for k in test if k[0]==phase}
        check_fit(load(folder/"coefficients.json")[phase], train, target, windows, spec)
    check_brier(folder, windows, "control", 96)
    print("PASS: 192 matched relative price features, frozen fits and 96 Brier summaries")


def read_closes(path):
    """The two extra panels store C-order NPY v1 float32 matrices."""
    with zipfile.ZipFile(path) as z:
        assert sorted(z.namelist()) == ["closes.npy","metadata.npy"]
        header, payload = z.read("closes.npy").split(b"\n",1)
    assert header.startswith(b"\x93NUMPY\x01\x00") and b"'<f4'" in header and b"(64, 120)" in header
    assert b"'fortran_order': False" in header
    values = struct.unpack("<7680f", payload)
    assert all(math.isfinite(x) and x > 0 for x in values)
    return values


def check_context(prices, seed, extra):
    folder = SERIES/"16_context"
    v = load(folder/"verification.json")
    check(folder/"inference.json", v["inference_sha256"])
    run = load(folder/"inference.json")
    check(SCRIPTS/"series_16_paths.py", run["source"])
    assert run["protocol"] == v["protocol_sha256"] and run["files"] == load(folder/"samples.json")
    assert run["parity"]["passed"] and run["parity"]["start_length"] == 1024
    assert run["model"] == load(SERIES/"12_ofi/inference.json")["model"]
    table = indexed(folder/"windows.csv", 50, ("asset",))
    original = {(r["asset"],datetime.fromisoformat(r["issued_at"])):r.get("cache_sha256",r.get("sha256"))
                for r in seed+extra}
    ref = {(r["asset"],datetime.fromisoformat(r["issued_at"])):r for r in read_csv(FACTORS/"forecasts.csv")
           if r["split"] in ("old","later") and r["h"]=="120" and r["model"]=="kronos_raw"}
    assert ref.keys() == table.keys()
    assert {r["file"] for r in run["files"]} == {f"{a}_{t:%Y%m%d}.npz" for a,t in table}
    for (a,t), r in table.items():
        assert r["original"] == original[a,t] and r["split"] == ref[a,t]["split"]
        assert datetime.fromisoformat(r["first_open"]) == t-timedelta(hours=1024)
        assert datetime.fromisoformat(r["due"]) == t+timedelta(hours=120)
        p = prices[a,t]
        assert (p,prices[a,t+timedelta(hours=120)]) == (float(r["flat"]),float(r["actual"]))
        x = float(ref[a,t]["predicted"])
        y = mean(read_closes(folder/"samples"/f"{a}_{t:%Y%m%d}.npz")[119::120])
        for name, value in dict(raw400=x, raw1024=y, fixed400=(p+x)/2, fixed1024=(p+y)/2,
                                blend=(2*p+x+y)/4).items():
            near(r[name], value)
    scores = read_csv(folder/"scores.csv")
    assert len({(s["split"],s["asset"],s["method"]) for s in scores}) == len(scores) == 54
    for s in scores:
        rows = select_rows(table,s)
        m = s["method"]
        base = "fixed400" if m in ("fixed400","fixed1024","blend") else "raw400"
        assert s["reference"] == base
        def loss(r, k):
            return 100*abs(float(r[k])/float(r["actual"])-1)
        near(s["mape"], mean(loss(r,m) for r in rows))
        near(s["vs_flat_pp"], mean(loss(r,m)-loss(r,"flat") for r in rows))
        near(s["mean_abs_move_pct"], mean(100*abs(float(r[m])/float(r["flat"])-1) for r in rows))
        delta = daily(rows, lambda r:loss(r,m)-loss(r,base))
        check_delta(s,delta,"delta_pp",True)
        leave = [(sum(delta)-x)/(len(delta)-1) for x in delta]
        near(s["omit_min"],min(leave))
        near(s["omit_max"],max(leave))
        signs = [(float(r[m])-float(r["flat"]))*(float(r["actual"])-float(r["flat"])) for r in rows]
        assert int(s["hits"]) == sum(x>0 for x in signs) and int(s["abstain"]) == signs.count(0)
    print("PASS: 50 matched 400/1024 contexts, 54 price and direction summaries")


def check_replication(prices, seed):
    folder = SERIES/"18_replication"
    v = load(folder/"verification.json")
    check(folder/"inference.json",v["inference_sha256"])
    run = load(folder/"inference.json")
    assert run["source"]==v["source_sha256"] and run["protocol"]==v["protocol_sha256"]
    assert run["files"]==load(folder/"samples.json") and run["parity"]["passed"]
    bench = SERIES/"16_context/cache_benchmark.json"
    check(bench,run["benchmark"])
    b = load(bench)
    prior = load(bench.parent/"inference.json")
    check(bench.parent/"inference.json",b["inference"])
    assert b["protocol"] == prior["protocol"] and run["model"] == prior["model"]
    for script,digest in b["sources"].items():
        check(SCRIPTS/script,digest)
    for mode,n in [("static",50),("cached",2)]:
        rows = [r for r in b["rows"] if r["method"]==mode]
        assert len(rows)==2*n and all(r["passed"] for r in b["parity"][mode])
        assert {(r["file"],r["context"]) for r in rows} == {
            (item["file"],k) for item in prior["files"][:n] for k in (400,1024)}
        assert all(r["equal_closes"]==7680 and r["seconds"]>0 and r["peak_allocated_mib"]>0 for r in rows)
    assert len(b["rows"])==104 and sum(r["full_pair_checked"] for r in b["rows"])==4
    coverage = indexed(folder/"coverage.csv",60,("asset",))
    table = indexed(folder/"windows.csv",56,("asset",))
    dev = {(r["asset"],datetime.fromisoformat(r["issued_at"])):r for r in seed if r["split"]!="test"}
    assert coverage.keys() == dev.keys()
    assert {r["file"] for r in run["files"]}=={f"{a}_{t:%Y%m%d}.npz" for a,t in table}
    first = min(t for a,t in prices)-timedelta(hours=1)
    ts = sorted({t for a,t in table})
    assert len(ts)==28 and all(y-x>=timedelta(hours=120) for x,y in zip(ts,ts[1:]))
    assert ts[-1]+timedelta(hours=120)==min(t for a,t in indexed(bench.parent/"windows.csv",50,("asset",)))
    for (a,t),c in coverage.items():
        ready = t-first>=timedelta(hours=1024)
        assert (t-first)==timedelta(hours=int(c["available_hours"]))
        assert c["included"]==str(ready) and ((a,t) in table)==ready
        assert c["reason"]==("ok" if ready else "insufficient_context")
        assert c["original"]==dev[a,t]["cache_sha256"]
        if not ready:
            continue
        r = table[a,t]
        assert datetime.fromisoformat(r["due"])==t+timedelta(hours=120)
        near(r["anchor"],prices[a,t])
        near(r["actual"],prices[a,t+timedelta(hours=120)])
        with zipfile.ZipFile(BASE/"cache"/dev[a,t]["cache"]) as z:
            head,payload = z.read("paths.npy").split(b"\n",1)
        assert b"(64, 120, 6)" in head and b"'<f4'" in head and b"'fortran_order': False" in head
        near(r["raw400"],mean(struct.unpack_from("<f",payload,4*(i*720+717))[0] for i in range(64)))
        near(r["raw1024"],mean(read_closes(folder/"samples"/f"{a}_{t:%Y%m%d}.npz")[119::120]))
    scores = read_csv(folder/"scores.csv")
    assert len(scores)==3 and {r["asset"] for r in scores}=={"ALL",*ASSETS}
    for s in scores:
        rows = select_rows(table,s)
        up = sum(float(r["actual"])>float(r["anchor"]) for r in rows)
        assert (int(s["up"]),int(s["down"]))==(up,len(rows)-up)
        near(s["flat_mape"],mean(100*abs(float(r["anchor"])/float(r["actual"])-1) for r in rows))
        hits = {}
        for n in ("400","1024"):
            key = "raw"+n
            assert all(float(r[key])!=float(r["anchor"]) for r in rows) and int(s["abstain"+n])==0
            hits[n] = {i for i,r in enumerate(rows) if
                (float(r[key])-float(r["anchor"]))*(float(r["actual"])-float(r["anchor"]))>0}
            assert len(hits[n])==int(s["hits"+n])
            for metric,ref in [("move","anchor"),("mape","actual")]:
                near(s[metric+n],mean(100*abs(float(r[key])/float(r[ref])-1) for r in rows))
        assert int(s["only400"])==len(hits["400"]-hits["1024"])
        assert int(s["only1024"])==len(hits["1024"]-hits["400"])
        near(s["accuracy_diff_pp"],100*(len(hits["1024"])-len(hits["400"]))/len(rows))
        near(s["mape_diff_pp"],float(s["mape1024"])-float(s["mape400"]))
    print("PASS: GPU benchmark manifest and 56 earlier paired forecasts, 4 explicit exclusions")


def check_intervals():
    folder = SERIES/"17_intervals"
    data = indexed(folder/"panel.csv",192)
    test = indexed(SERIES/"15_risk/windows.csv",108)
    all_rows = {**test, **indexed(SERIES/"09_probability/development.csv",84)}
    assert data.keys() == all_rows.keys()
    for key,r in data.items():
        assert all(r[c] == all_rows[key][c] for c in ("anchor","due","exit","split"))
        if key in test:
            near(r["rv"],float(test[key]["rv120"]))
    methods = {"flat_constant":("anchor","constant"),"half_constant":("mid","constant"),
               "flat_rv":("anchor","rv"),"half_rv":("mid","rv"),"half_paths":("mid","dispersion")}
    table = indexed(folder/"windows.csv",648,("method","phase","asset"))
    for (phase,a,t),r in test.items():
        past = [x for (p,_,_),x in data.items() if p==phase and datetime.fromisoformat(x["due"])<=t]
        x = data[phase,a,t]
        k = (4*(len(past)+1)+4)//5
        bands = {"raw":(float(x["low"]),float(x["high"]))}
        for m,(center,scale) in methods.items():
            residuals = sorted(abs(math.log(float(q["exit"])/float(q[center])))/float(q[scale]) for q in past)
            factor = math.exp(float(x[scale])*residuals[k-1])
            bands[m] = float(x[center])/factor, float(x[center])*factor
        for m,(l,u) in bands.items():
            w = table[m,phase,a,t]
            assert w["latest_due"]==max(q["due"] for q in past) and int(w["n_history"])==len(past)
            assert all(w[c]==r[c] for c in ("anchor","exit","split"))
            near(w["lower"],l)
            near(w["upper"],u)
            p,y = float(r["anchor"]),float(r["exit"])
            near(w["score"],100*(u-l+10*max(0,l-y,y-u))/p)
            near(w["half_width_pct"],50*(u-l)/p)
            for col, flag in zip(("below","covered","above"),(y<l,l<=y<=u,y>u)):
                assert w[col]==str(flag)
    scores = read_csv(folder/"scores.csv")
    assert len({tuple(r[k] for k in ("phase","split","asset","method")) for r in scores}) == len(scores)==72
    for s in scores:
        subset = {k:r for k,r in table.items() if k[0]==s["method"]}
        rows = select_rows(subset,s)
        for c in ("covered","below","above"):
            assert int(s[c])==sum(w[c]=="True" for w in rows)
        for c in ("score","half_width_pct"):
            near(s[c],mean(float(w[c]) for w in rows))
        def diff(w):
            key = ("half_constant",w["phase"],w["asset"],datetime.fromisoformat(w["issued_at"]))
            return float(w["score"])-float(table[key]["score"])
        check_delta(s,daily(rows,diff),"vs_half_constant",True)
    print("PASS: 648 maturity-gated intervals, scores and coverage")


def check_ofi(prices):
    """Audit saved summaries and path endpoints. Raw order book events stay outside the archive."""
    folder = SERIES/"12_ofi"
    meta = load(folder/"verification.json")
    for name, script in [("quotes","quotes"), ("inference","paths")]:
        check(folder/(name+".json"), meta[name+"_sha256"])
        source = load(folder/(name+".json"))
        check(SCRIPTS/f"series_12_{script}.py", source["source"])
        assert source["protocol"] == meta["protocol_sha256"]
    model = load(folder/"inference.json")
    assert model["parity"]["passed"] and model["files"] == load(folder/"samples.json")
    dates = [datetime(y,m,1,1,tzinfo=timezone.utc) for y in (2025,2026) for m in range(1,13)]
    assert {r["file"] for r in model["files"]} == {f"{a}_{t:%Y%m%d}.npz" for a in ASSETS for t in dates}
    assert len(model["files"]) == 48 and meta["paths"] == 64
    records = load(folder/"quotes.json")["records"]
    quotes = {(r["asset"], datetime.fromisoformat(r["issued_at"])):r for r in records}
    coverage = indexed(folder/"coverage.csv", 48, ("asset",))
    assert len(quotes) == len(records) == 48 and coverage.keys() == quotes.keys()
    valid = [t for t in dates if all(quotes[a,t]["reason"]=="ok" for a in ASSETS)]
    for year, label in [(2025,"train_dates"), (2026,"test_dates")]:
        assert 8 <= sum(t.year==year for t in valid) == meta[label]
    obs = indexed(folder/"observations.csv", 4*len(valid), ("h","asset"))
    windows = indexed(folder/"windows.csv", 4*meta["test_dates"], ("h","asset"))
    for (a,t), q in quotes.items():
        source = f"https://datasets.tardis.dev/v1/binance/book_ticker/{t:%Y/%m/%d}/{a}.csv.gz"
        assert q["source"] == source and q["reason"] == coverage[a,t]["reason"]
        assert q["reason"] == "ok"
        assert (int(coverage[a,t]["events"]),int(coverage[a,t]["max_gap_us"])) == (q["events"],q["max_gap_us"])
        assert coverage[a,t]["paired"] == str(t in valid)
        if t not in valid:
            continue
        cutoff = int(t.timestamp())*1_000_000
        assert cutoff-3_600_000_000 <= q["first_us"] <= q["last_us"] < cutoff <= q["boundary_us"]
        assert 0 <= q["max_gap_us"] <= 60_000_000 and q["events"] >= 2 and abs(q["ofi"]) <= 1
        assert re.fullmatch("[a-f0-9]{64}", q["prefix_sha256"])
        values = read_closes(folder/"samples"/f"{a}_{t:%Y%m%d}.npz")
        for h in (1,120):
            key = str(h),a,t
            r = obs[key]
            due = t+timedelta(hours=h)
            anchor, actual = prices[a,t], prices[a,due]
            paths = values[h-1::120]
            fraction = sum(x>anchor for x in paths)/64
            assert datetime.fromisoformat(r["due"]) == due and int(r["up"]) == int(actual>anchor)
            assert (float(r["anchor"]), float(r["actual"])) == (anchor,actual)
            assert float(r["fraction"]) == fraction and int(r["signal"]) == (fraction>=.4)+(fraction>=.6)
            near(r["ofi"], q["ofi"])
            near(r["raw"], mean(paths))
            near(r["raw_ape"], 100*abs(mean(paths)/actual-1))
            near(r["flat_ape"], 100*abs(anchor/actual-1))
            if t.year==2026:
                w = windows[key]
                assert all(w[c]==r[c] for c in ("due","up","signal","fraction","ofi","raw_ape","flat_ape"))
                near(w["half"], .5)
    spec = dict(ofi_only=["ofi"], kronos=["fraction"], kronos_ofi=["fraction","ofi"])
    for h in ("1","120"):
        train = [r for (i,_,t),r in obs.items() if i==h and t.year==2025]
        test = {k:obs[k] for k in windows if k[0]==h}
        check_fit(load(folder/"coefficients.json")[h], train, test, windows, spec)
        for k, r in test.items():
            subset = [q for q in train if q["signal"] == r["signal"]]
            near(windows[k]["bins"], (1+sum(int(q["up"]) for q in subset))/(2+len(subset)))
            near(windows[k]["train_rate"], mean(int(q["up"]) for q in train))
    for row in read_csv(folder/"prices.csv"):
        for metric in ("raw_ape","flat_ape"):
            near(row[metric], mean(float(r[metric]) for (h,a,t),r in windows.items()
                                   if h==row["h"] and a==row["asset"]))
    check_brier(folder, windows, "kronos", 42)
    print("PASS: 48 scheduled quote records,", len(valid), "paired months, H1/H120 paths and OFI fits")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    for f in [ROOT/"README.md", ROOT/"CONTRIBUTING.md", ROOT/"THIRD_PARTY.md", *ROOT.glob('docs/*.md'), FACTORS/"report.md"]:
        content = f.read_text(encoding="utf-8")
        for name in re.findall(r'\]\(([^)\s]+)\)', content):
            if name.startswith(("https://", "http://", "#")):
                continue
            local = (f.parent / name.split("#")[0]).resolve()
            assert local.is_relative_to(ROOT) and local.exists(), (f.name, name)
    for p in [FACTORS/"verification.json", FACTORS/"interval_verification.json",
              FACTORS/"uncertainty_verification.json", STARS/"verification.json", FWD/"verification.json"]:
        evidence = load(p)
        assert evidence.get("passed", evidence.get("verified"))
        for file, digest in evidence["files"].items():
            check(p.parent / file, digest)
    for name in FILES:
        assert (SERIES/name/"verification.json").is_file(), name
    for p in SERIES.glob("*/verification.json"):
        v = load(p)
        assert v["passed"]
        if p.parent.name in FILES:
            name = p.parent.name
            check(SCRIPTS/f"series_{name}.py", v["source_sha256"])
            assert set(v["files"]) == set(FILES[name].split())
            assert set(v["support"]) == set(EXTRA[name])
            for module, digest in v["support"].items():
                check(SCRIPTS/module, digest)
        elif p.parent.name in ("12_ofi","13_ev","14_relative","15_risk","16_context","17_intervals","18_replication"):
            check(SCRIPTS/f"series_{p.parent.name}.py", v["source_sha256"])
            check(SCRIPTS/"series_common.py", v["common_sha256"])
            if p.parent.name != "12_ofi":
                assert v["derived_from"] == load(p.parent/"protocol.json")["source"]
                check(SERIES/"09_probability/verification.json", v["derived_from"])
        elif p.parent.name=="25_monthly_seeds":
            check(SCRIPTS/"series_25_monthly_seeds.py",v["source_sha256"])
            check(SCRIPTS/"series_common.py",v["common_sha256"])
            check(p.parent/"inference.json",v["inference_sha256"])
            assert v["derived_from"] == {"20_history":load(p.parent/"protocol.json")["source"]}
            check(SERIES/"20_history/verification.json",v["derived_from"]["20_history"])
            assert (v["matched"],v["additional_batches"],v["total_batches"]) == (232,464,696)
            assert (v["dates"],v["no_16_18"],v["paths_per_batch"]) == (58,46,64)
            assert (v["bootstrap_draws"],v["bootstrap_seed"]) == (10000,20261229)
            assert set(v["files"]) == {"windows.csv","scores.csv","paired.csv","stability.csv","stress.csv","samples.json"}
        elif p.parent.name=="23_seeds":
            check(SCRIPTS/"series_23_seeds.py",v["source_sha256"])
            check(SCRIPTS/"series_common.py",v["common_sha256"])
            check(p.parent/"inference.json",v["inference_sha256"])
            assert v["derived_from"] == {"22_strength":load(p.parent/"protocol.json")["source"]}
            check(SERIES/"22_strength/verification.json",v["derived_from"]["22_strength"])
            assert (v["matched"],v["additional_batches"],v["total_batches"]) == (53,116,169)
            assert set(v["files"]) == {"windows.csv","scores.csv","paired.csv","stability.csv","samples.json"}
        elif p.parent.name in ("19_excursions","21_barriers","22_strength"):
            check(SCRIPTS/f"series_{p.parent.name}.py", v["source_sha256"])
            check(SCRIPTS/"series_common.py", v["common_sha256"])
            sources = v.get("sources",v.get("derived_from"))
            expected = {"21_barriers"} if p.parent.name=="22_strength" else {"16_context","18_replication"}
            assert set(sources)==expected
            for name,digest in sources.items():
                check(SERIES/name/"verification.json",digest)
            if p.parent.name=="21_barriers":
                check(BASE/"data/ETHUSDT.csv",v["ohlc_sha256"]["original"])
                check(STUDY/"extension/ETHUSDT.csv",v["ohlc_sha256"]["extension"])
        check(SERIES / "plan.json",v["plan_sha256"])
        if "amendment" in v:
            check(SERIES / "amendment.json",v["amendment"])
        if "protocol_sha256" in v:
            check(p.parent / "protocol.json",v["protocol_sha256"])
        for file, digest in v["files"].items():
            check(p.parent / file, digest)
        if p.parent.name=="03_history":
            check(p.parent / "windows_h1.csv",v["input_sha256"])
            check(p.parent / "sources.json",v["sources_sha256"])
            samples=load(p.parent / "manifest.json")["samples"]
            assert len(samples)==2*v["included"]
            for item in samples:
                check(p.parent/"samples"/item["name"],item["sha256"])
        if p.parent.name=="04_flows":
            for name,key in [("features","input"),("availability","availability"),("sources","sources")]:
                check(p.parent/(name+(".json" if name=="sources" else ".csv")),v[key+"_sha256"])
        # Metals store endpoint samples inline, verified by check_metals below.
        if "samples.json" in v["files"] and p.parent.name != "28_metals":
            samples=load(p.parent/"samples.json")
            assert len(samples)==v.get("additional_batches",v.get("matched"))
            for item in samples:
                check(p.parent/"samples"/item["file"],item["sha256"])
    check(FWD / "forecast_manifest.json", load(SERIES/"plan.json")["inputs"]["forward_manifest"])
    protocol = load(BASE/"protocol.json")
    check(BASE/"protocol.json", load(BASE/"selection.json")["protocol_sha256"])
    check(BASE/"selection.json", load(BASE/"test_results.json")["selection_sha256"])
    seed = read_csv(BASE / "experiments/ridge_20261111/window_metrics.csv")
    extra = load(STUDY / "new_samples/manifest.json")
    assert len(seed)==96 and len(extra)==14
    for item in seed:
        check(BASE/"cache"/item["cache"], item["cache_sha256"])
    for item in extra:
        check(STUDY/"new_samples"/item["file"],item["sha256"])
    for tag in ("mini","small","base"):
        items = [i for i in load(BASE/"comparison"/(tag+".json"))["cache_manifest"]
                 if i["window"].endswith(tuple(ASSETS))]
        assert len(items)==36
        for item in items:
            check(BASE/"cache"/item["file"], item["sha256"])
    prices = {}
    for a in ASSETS:
        p = BASE/"data"/(a+".csv")
        q = STUDY/"extension"/(a+".csv")
        check(p, protocol["data_hashes"][a])
        check(q, load(STUDY/"extension/snapshot.json")["assets"][a]["sha256"])
        candles = read_csv(p)+read_csv(q)
        assert len(candles)==18720
        start = datetime.fromisoformat(protocol["data_start"])
        for i,r in enumerate(candles):
            dt = datetime.fromisoformat(r["timestamp"])
            assert dt==start+timedelta(hours=i)
            prices[a,dt+timedelta(hours=1)] = float(r["close"])
    groups = defaultdict(list)
    seen = set()
    for r in read_csv(FACTORS/"forecasts.csv"):
        if r["split"] not in ("old","later") or r["h"]!="120":
            continue
        a,t = r["asset"], datetime.fromisoformat(r["issued_at"])
        m = r["model"]
        assert (a,t,m) not in seen
        seen.add((a,t,m))
        anchor,y = prices[a,t],prices[a,t+timedelta(hours=120)]
        assert anchor==float(r["anchor"]) and y==float(r["actual"])
        pred = float(r["predicted"])
        if m=="flat":
            assert pred==anchor
        err = 100*abs(pred-y)/y
        assert abs(err-float(r["ape"]))<1e-9
        groups[m].append((a,t,err,int((y-anchor)*(pred-anchor)>0)))
    assert len(groups)==9 and all(len(v)==50 for v in groups.values())
    for m,expected in (("flat",3.81827),("kronos_raw",3.91139),("kronos_calibrated",3.69244),("fusion",3.71228)):
        data = groups[m]
        assert Counter(a for a,*_ in data)==dict.fromkeys(ASSETS,25)
        assert all(n==2 for n in Counter(t for _,t,*_ in data).values())
        assert math.isclose(mean(row[2] for row in data),expected,abs_tol=0.00001)
        print(m,round(mean(row[2] for row in data),5))
    assert [sum(x[3] for x in groups["kronos_calibrated"] if x[0]==a) for a in ASSETS]==[17,12]
    check_probabilities(prices)
    check_extensions(prices)
    check_ofi(prices)
    check_risk(ROOT,prices)
    check_context(prices,seed,extra)
    check_intervals()
    check_replication(prices,seed)
    check_excursions(ROOT)
    check_history(ROOT,prices,read_closes)
    check_strength(ROOT)
    check_path_halves(ROOT,read_closes)
    check_seeds(ROOT,read_closes)
    check_stress()
    check_monthly_seeds(ROOT,read_closes)
    check_reseed_scores(SERIES/"25_monthly_seeds")
    check_cost(SERIES)
    check_ashare(SERIES)
    from work.kronos_research.audit_metals import check_metals
    check_metals(SERIES)
    from work.kronos_research.audit_metals_history import check_metal_history
    check_metal_history(SERIES)
    assert (ROOT/"docs/monthly-seeds.html").read_bytes()==render_monthly_seeds()
    assert (ROOT/"docs/eth-review.html").read_bytes()==render_html()
    assert (ROOT/"docs/eth-seeds.html").read_bytes()==render_seeds()
    print("PASS: links, historical inputs, 110 main caches, 108 comparison caches, paired endpoints and saved forward record")


if __name__ == "__main__":
    main()
