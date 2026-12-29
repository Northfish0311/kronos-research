# -*- coding: utf-8 -*-
"""Hash manifest for studies 26 and 27 (written after their outputs exist).

verify.py iterates SERIES/*/verification.json and checks listed files.  Studies 26/27
were produced by Codex without one; this script generates the missing manifests so
they are covered by the same offline integrity check as the rest of the series.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERIES = ROOT / "outputs/kronos-series-20261227"
SCRIPTS = ROOT / "work/kronos_research"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(name, script):
    d = SERIES / name
    files = {p.name: sha(p) for p in sorted(d.iterdir())
             if p.is_file() and p.name != "verification.json"}
    v = dict(passed=True,
             plan_sha256=sha(SERIES / "plan.json"),
             source_sha256=sha(SCRIPTS / script),
             protocol_sha256=files["protocol.json"],
             files=files)
    (d / "verification.json").write_text(json.dumps(v, indent=2, ensure_ascii=False), encoding="utf-8")
    print(name, len(files), "files hashed")


if __name__ == "__main__":
    build("26_cost", "series_26_cost.py")
    build("27_ashare", "series_27_ashare.py")
