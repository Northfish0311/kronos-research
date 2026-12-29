"""Offline stress tests on fixed-notional ETH short proxies. No execution or model calls."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/kronos-series-20261227"
DEST = BASE / "24_stress"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def panel(name, plan):
    path = BASE/name/"windows.csv"
    manifest = load(path.parent/"verification.json")
    assert manifest["passed"] and manifest["files"][path.name] == digest(path)
    assert sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()==plan["windows_lf"][name]
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if name == "20_history":
        rows = [r for r in rows if r["asset"]=="ETHUSDT" and r["overlap_16_18"]=="0"]
    assert len(rows) == (46 if name=="20_history" else 53)
    for r in rows:
        start, end = (datetime.fromisoformat(r[k]) for k in ("issued_at", "due"))
        assert start.utcoffset()==end.utcoffset()==timedelta(0) and end-start==timedelta(hours=120)
        anchor, entry, actual = (float(r[k]) for k in ("anchor", "entry", "actual"))
        assert all(math.isfinite(v) and v>0 for v in (anchor, entry, actual))
        net = 100*(.9995*.999 - actual/entry*1.0005*1.001)
        assert abs(net - float(r["short_pct" if name=="20_history" else "net_pct"]))<1e-9
        r.update(start=start, end=end, net=net, anchor=anchor, actual=actual)
    return rows


def series(plan):
    primary, other = panel("23_seeds", plan), panel("20_history", plan)
    ordered = sorted(primary+other, key=lambda r:r["start"])
    assert all(x["end"]<=y["start"] for x,y in zip(ordered, ordered[1:]))
    for phase in ("combined", "early", "recent"):
        data = [r for r in primary if phase=="combined" or phase==r["phase"]]
        assert len(data) == {"combined":53, "early":28, "recent":25}[phase]
        for model in ("raw400", "s0", "s1", "s2", "pooled3"):
            yield phase, model, data
    for model in ("raw400", "raw1024"):
        yield "monthly", model, other


def summarize(phase, model, data):
    assert all(math.isfinite(float(r[model])) and float(r[model])>0 for r in data)
    trades = sorted((r for r in data if float(r[model]) < r["anchor"]), key=lambda r:(-r["net"], r["start"]))
    returns = [r["net"] for r in trades]
    n = len(trades)
    wins, losses = [x for x in returns if x>0], [x for x in returns if x<0]
    assert n>5 and wins and losses and len(wins)+len(losses)==n
    ev, sd = mean(returns), stdev(returns)
    assert math.isclose(ev,(len(wins)*mean(wins)+len(losses)*mean(losses))/n, abs_tol=1e-10)
    extreme = 2*returns[-1]   # Add a trade. Do not replace the historical worst.
    per_date = sum(returns)/len(data)
    matched_exposure = mean(r["net"] for r in data) * n/len(data)
    row = dict(phase=phase, method=model, dates=len(data), trades=n, down_hits=sum(
                   r["actual"]<r["anchor"] for r in trades), wins=len(wins), avg_win_pct=mean(wins),
               avg_loss_pct=mean(losses), net_pct=ev, sd_pct=sd, t_naive=ev*math.sqrt(n)/sd,
               per_date_pct=per_date, same_exposure_pct=matched_exposure,
               lift_per_date_pp=per_date-matched_exposure,
               best_pct=max(returns), worst_pct=min(returns), worst_at=trades[-1]["issued_at"],
               drop1_pct=mean(returns[1:]), drop5_pct=mean(returns[5:]),
               add_loss_pct=mean(returns+[extreme]), both_pct=mean(returns[5:]+[extreme]))
    details = [dict(phase=phase, method=model, rank=i, issued_at=r["issued_at"], due=r["due"],
                    net_pct=r["net"], excluded_by_drop5=int(i<=5)) for i,r in enumerate(trades,1)]
    return row, details


def render():
    assert digest(DEST/"protocol.json")=="f1732df4d02ed402f21c7457491894e056aad443c09c70853aaa2c828743655f"
    scores, trades = [], []
    for phase, method, data in series(load(DEST/"protocol.json")):
        row, details = summarize(phase, method, data)
        scores.append(row)
        trades.extend(details)
    assert len(scores)==17

    def encode(records):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        # Stable text across libc square root and Python patch versions.
        for row in records:
            writer.writerow({k:format(v, ".10f") if type(v) is float else v for k,v in row.items()})
        return stream.getvalue().encode("utf8")
    return {"scores.csv":encode(scores), "ranked.csv":encode(trades)}


def check_stress():
    meta = load(DEST/"verification.json")
    assert meta["derived_from"] == load(DEST/"protocol.json")["sources"]
    for name, expected in meta["derived_from"].items():
        assert digest(BASE/name/"verification.json") == expected
    assert digest(Path(__file__)) == meta["source_sha256"]
    output = render()
    assert set(output) == set(meta["files"])
    for name, data in output.items():
        assert (DEST/name).read_bytes()==data
    print("24 verified 17 retrospective ETH stress summaries and ranked trades")


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    manifest = DEST/"verification.json"
    assert not manifest.exists()
    files = {}
    for name, data in render().items():
        path = DEST/name
        with path.open("xb") as f:
            f.write(data)
        files[name] = digest(path)
    meta = dict(passed=True, plan_sha256=digest(BASE/"plan.json"), source_sha256=digest(Path(__file__)),
                files=files, protocol_sha256=digest(DEST/"protocol.json"),
                derived_from=load(DEST/"protocol.json")["sources"])
    with manifest.open("x",encoding="utf8") as f:
        json.dump(meta,f,indent=2)


if __name__=="__main__":
    main()
