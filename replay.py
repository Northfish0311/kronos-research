"""Recompute research summaries in an isolated temporary checkout with no network or GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import json
import math
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
SERIES=Path("outputs/kronos-series-20261227")
JOBS={
    "01_assets": ["series_01_assets.py"],
    "02_direction": ["series_02_direction.py"],
    "04_flows": ["series_04_flows.py","run"],
    "05_horizons": ["series_05_horizons.py"],
    "08_sizes": ["series_08_compare.py","sizes"],
    "08_sampling": ["series_08_compare.py","offline"],
    "09_probability": ["series_09_probability.py"],
    "10_dynamic": ["series_10_dynamic.py"],
    "11_regime": ["series_11_regime.py"],
    "12_ofi": ["series_12_ofi.py"],
    "13_ev": ["series_13_ev.py"],
    "14_relative": ["series_14_relative.py"],
    "15_risk": ["series_15_risk.py"],
    "16_context": ["series_16_context.py"],
    "17_intervals": ["series_17_intervals.py"],
    "18_replication": ["series_18_replication.py"],
    "19_excursions": ["series_19_excursions.py"],
    "20_history": ["series_20_history.py"],
    "21_barriers": ["series_21_barriers.py"],
    "22_strength": ["series_22_strength.py"],
    "23_seeds": ["series_23_seeds.py"],
    "24_stress": ["series_24_stress.py"],
    "25_monthly_seeds": ["series_25_monthly_seeds.py"],
    "26_cost": ["series_26_cost.py"],
    "27_ashare": ["series_27_ashare.py"],
    "28_metals": ["series_28_metals.py"],
    "29_metals_history": ["series_29_metals_history.py"],
    "30_metals_ratio": ["series_30_metals_ratio.py"],
    "31_metals_intervals": ["series_31_metals_intervals.py"],
}

INPUT_TABLES = {"27_ashare": {"forecast.csv", "windows.csv"}}


def compare(a,b):
    with a.open(newline="",encoding="utf-8-sig") as f, b.open(newline="",encoding="utf-8-sig") as g:
        rows,ref=list(csv.reader(f)),list(csv.reader(g))
    assert len(rows)==len(ref) and rows[0]==ref[0]
    for i,(test,old) in enumerate(zip(rows,ref)):
        assert len(test)==len(old)
        for j,(x,y) in enumerate(zip(test,old)):
            if x==y: continue
            try: ok=math.isclose(float(x),float(y),abs_tol=1e-8,rel_tol=1e-10)
            except ValueError: ok=False
            assert ok,(a.name,i,rows[0][j],x,y)
    return len(rows)-1


def run(jobs):
    if not __debug__: raise RuntimeError("Run without -O")
    subprocess.run([sys.executable,"-B","verify.py"],cwd=ROOT,check=True)
    with TemporaryDirectory(prefix="kronos-replay-") as tmp:
        target=Path(tmp)
        for directory in ["work/kronos_research","outputs"]:
            shutil.copytree(ROOT/directory,target/directory,
                ignore=shutil.ignore_patterns("raw","__pycache__","*.pt","*.safetensors","research_ext",
                                           "chronos_ext","bolt_tiny","chronos2_small","test-temp"))
        if len(jobs)>1:
            subprocess.run([sys.executable,"-B","-X","utf8","work/kronos_research/audit_series.py"],
                           cwd=target,check=True)
        for key in jobs:
            dest=target/SERIES/key
            # Remove generated tables only inside this disposable directory.
            manifest=dest/"verification.json"
            outputs=set(json.loads(manifest.read_text(encoding="utf-8"))["files"])
            outputs -= INPUT_TABLES.get(key, set())
            manifest.unlink()
            for name in outputs:
                if name.endswith(".csv"):
                    path=(dest/name).resolve()
                    assert path.parent==dest.resolve()
                    path.unlink()
            prog,*args=JOBS[key]
            cmd=[sys.executable,"-B","-X","utf8","work/kronos_research/"+prog,*args]
            result=subprocess.run(cmd,cwd=target,text=True,capture_output=True,encoding="utf-8")
            if result.returncode:
                raise RuntimeError(result.stdout+result.stderr)
            checked=sum(compare(dest/name,ROOT/SERIES/key/name) for name in outputs if name.endswith(".csv"))
            print("Replay OK",key,checked,"rows",flush=True)
        for test in ("test_series_forward.py", "test_series_ofi.py", "test_monthly_seeds.py",
                     "test_metals.py", "test_metal_history.py", "test_metals_ratio.py"):
            subprocess.run([sys.executable,"-B","-X","utf8","work/kronos_research/"+test],
                           cwd=target,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--only",choices=list(JOBS))
    args=parser.parse_args()
    run([args.only] if args.only else JOBS)
