# -*- coding: utf-8 -*-
"""Refresh manifests only after offline checks of the archived studies."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SERIES = ROOT / "outputs/kronos-series-20261227"
SCRIPTS = ROOT / "work/kronos_research"
sys.path.insert(0, str(ROOT))
from work.kronos_research.audit_ashare import check_ashare
from work.kronos_research.audit_cost import check_cost


FILES = {
    "26_cost": "breakeven.csv cost_curve.png cost_curve_zoom.png delay.csv grid.csv protocol.json report.md trades.csv",
    "27_ashare": "breakeven.csv cumulative.png forecast.csv grid.csv magnitude.csv protocol.json report.md split.csv windows.csv",
    "28_metals": "protocol.json report.md samples.json scores.csv windows.csv december.json inventory.json",
    "29_metals_history": "protocol.json report.md endpoints.json scores.csv windows.csv",
    "30_metals_ratio": "protocol.json report.md windows.csv scores.csv comparisons.csv timing.csv",
    "31_metals_intervals": "protocol.json report.md windows.csv scores.csv comparisons.csv",
}
EXTRA = {
    "26_cost": ["plot_cost.py", "audit_cost.py"],
    "27_ashare": ["plot_ashare.py", "audit_ashare.py"],
    "28_metals": ["plot_metals.py", "series_28_paths.py", "audit_metals.py", "metals_december.py", "prepare_metals.py"],
    "29_metals_history": ["series_29_paths.py", "audit_metals_history.py", "plot_metals_history.py", "report_metals_history.py"],
    "30_metals_ratio": ["series_29_metals_history.py", "audit_metals_history.py", "report_metals_history.py"],
    "31_metals_intervals": ["series_29_metals_history.py", "audit_metals_history.py", "report_metals_history.py"],
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(name):
    d = SERIES / name
    files = {p: sha(d / p) for p in FILES[name].split()}
    v = dict(passed=True,
             plan_sha256=sha(SERIES / "plan.json"),
             source_sha256=sha(SCRIPTS / f"series_{name}.py"),
             support={p: sha(SCRIPTS / p) for p in EXTRA[name]},
             protocol_sha256=files["protocol.json"],
             files=files)
    (d / "verification.json").write_text(json.dumps(v, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(name, len(files), "files hashed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-only", action="store_true", help="Recheck and refresh studies 29-31")
    parser.add_argument("--include-metals", action="store_true")
    args = parser.parse_args()
    if args.history_only:
        from work.kronos_research.audit_metals_history import check_metal_history, NAMES
        check_metal_history(SERIES)
        for study in NAMES:
            build(study)
        sys.exit(0)
    check_cost(SERIES)
    check_ashare(SERIES)
    if args.include_metals:
        from work.kronos_research.audit_metals import check_metals
        check_metals(SERIES)
        build("28_metals")
    build("26_cost")
    build("27_ashare")
