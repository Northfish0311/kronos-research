"""Verify the archived model output, independent chronological fit, scores and offline page."""
from datetime import datetime
from hashlib import sha256
import json
from math import isclose
from statistics import fmean, quantiles

from .audit_excursions import rows, check
from .plot_metals import render_html
from .series_28_metals import calculate
from .metals_december import score as score_december


def check_metals(series):
    folder = series / "28_metals"
    p = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    data = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
    assert data["protocol"] == "1ba12444d0a836163133309b0b21e5790e7c184521a662bcfe208644f48c50c1"
    assert data["model"]["model"] == "Kronos-mini" and data["model"]["device"] == "cuda"
    assert data["model"]["revision"] == "f4e68697d9d5aed55cef5c96aabc3376bcad9f81"
    assert data["model"]["tokenizer_revision"] == "26966d0035065a0cae0ebad7af8ece35bc1fb51c"
    assert set(data["source"]) == {"engine.py", "engine_static.py", "engine_cached.py", "series_28_paths.py"}
    for name, digest in data["source"].items():
        assert sha256((series.parents[1]/"work/kronos_research"/name).read_bytes()).hexdigest() == digest
    tables = calculate(folder)
    for name, keys in (("windows.csv", "symbol issue"), ("scores.csv", "symbol method")):
        fields = keys.split()
        expected = {tuple(r[k] for k in fields): {k:v for k,v in r.items() if k not in fields}
                    for r in tables[name]}
        assert len(expected) == len(tables[name])
        check(folder/name, keys, expected)
    windows = list(rows(folder/"windows.csv"))
    assert len(windows) == 196
    for symbol in p["symbols"]:
        sample = [r for r in data["results"] if r["symbol"] == symbol]
        out = [r for r in windows if r["symbol"] == symbol]
        assert len(sample) == 106 and len(out) == 98
        for i, row in enumerate(out, 8):
            item = sample[i]
            assert row["issue"] == item["issue"] and row["due"] == item["due"]
            pairs = [(fmean(r["samples"]), r["realized"]) for r in sample[:i]
                     if datetime.fromisoformat(r["due"]) <= datetime.fromisoformat(item["issue"])]
            assert len(pairs) == i
            def score(s):
                return sum(abs(s * x - y) / (1 + y) for x, y in pairs)
            best = min((j / 20 for j in range(21)), key=score)
            assert best == float(row["scale"]), (symbol, i)
            y = 1 + float(row["realized"])
            q = quantiles(item["samples"], n=20, method="inclusive")
            assert isclose(float(row["q05"]), q[0], abs_tol=1e-12)
            assert isclose(float(row["q95"]), q[-1], abs_tol=1e-12)
            raw = fmean(item["samples"])
            for key, pred in [("flat", 0.), ("raw", raw), ("calibrated", best * raw)]:
                assert isclose(float(row[key + "_error"]), 100 * abs((1 + pred)/y - 1), abs_tol=1e-10)
    assert (series.parents[1]/"docs/metals.html").read_bytes() == render_html(folder)
    inventory = json.loads((folder / "inventory.json").read_text(encoding="utf-8"))
    extension = json.loads((folder / "december.json").read_text(encoding="utf-8"))
    assert inventory["xarg_commit"] == p["commit"]
    assert all(inventory["inputs"][name] == digest for name, digest in p["sha256"].items())
    for symbol, exclusive in zip(p["symbols"], ("only_gold", "only_silver")):
        details = inventory[symbol]
        assert details["csv_sha256"] == extension["sha256"][symbol]
        assert details["total"] == inventory["shared"] + inventory[exclusive] == sum(details["annual"].values())
        assert details["total"] - details["h1"] == 459
    assert score_december(folder, extension) == {"XAUUSD": [2.9183, 2.762, 2.9027], "XAGUSD": [5.5425, 4.8524, 5.4965]}
    print("28 supplementary December check: 3 pairs, 99 remaining bars excluded")
    print("28 verified 212 batches, 13568 samples, 98 paired dates, calibration and metal scores")
