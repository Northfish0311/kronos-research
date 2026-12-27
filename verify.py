"""Read-only audit of the saved primary BTC/ETH experiment, standard library only."""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
from datetime import datetime, timedelta
import csv
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
BASE = OUT / "kronos-two-year-2026-11-02"
STUDY = OUT / "github-kronos-study-20261225"
FACTORS = OUT / "kronos-factors-20261227"
FWD = OUT / "kronos-forward-20261227"
STARS = OUT / "kronos-stars-20261227"
SERIES = OUT / "kronos-series-20261227"
ASSETS = ["BTCUSDT", "ETHUSDT"]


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

    def key(r):
        return r["phase"], r["asset"], datetime.fromisoformat(r["issued_at"])

    def indexed(path, count):
        rows = read_csv(path)
        table = {key(r): r for r in rows}
        assert len(table) == len(rows) == count
        return table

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
        assert (p[a,t], p[a,t+120*hour]) == (float(r["anchor"]), float(r["exit"]))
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
    for p in SERIES.glob("*/verification.json"):
        v = load(p)
        assert v["passed"]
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
        if "samples.json" in v["files"]:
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
    print("PASS: links, historical inputs, 110 main caches, 108 comparison caches, paired endpoints and saved forward record")


if __name__ == "__main__":
    main()
