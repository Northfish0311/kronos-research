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
    print("PASS: links, historical inputs, 110 main caches, 108 comparison caches, paired endpoints and saved forward record")


if __name__ == "__main__":
    main()
