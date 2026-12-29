# -*- coding: utf-8 -*-
"""25-date pooled paired bootstrap for the main 120h endpoint MAPE table (README).

Old (18 dates) + later (7 dates) are pooled here; `outputs/kronos-factors-20261227/metrics.csv`
only has the two segments separately. The same date-block bootstrap as verify_multifactor.metrics:
resample dates, both coins move together, 10,000 draws, percentile 95% interval.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "outputs/kronos-factors-20261227"

df = pd.read_csv(F / "forecasts.csv", parse_dates=["issued_at"])
sub = df[(df.h == 120) & (df.split.isin(["old", "later"]))]
daily = sub.pivot_table(index="issued_at", columns="model", values="ape", aggfunc="mean")
print("dates:", len(daily), "models:", list(daily.columns))
flat = daily["flat"]
MODELS = ["kronos_raw", "kronos_calibrated", "fusion", "all", "price", "price_volume", "price_cross", "lightgbm"]

rng = np.random.default_rng(20261227 + 120 + len(daily))
idx = rng.integers(len(daily), size=(10000, len(daily)))
rows = []
for model in MODELS:
    delta = (daily[model] - flat).to_numpy()
    bs = delta[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    z = sub[sub.model == model]
    rows.append(dict(model=model, dates=len(daily), n=len(z),
                     mape=float(z.ape.mean()), flat_mape=float(sub[sub.model == "flat"].ape.mean()),
                     delta_vs_flat_pp=float(delta.mean()), ci_low=float(lo), ci_high=float(hi),
                     date_wins=int((delta < 0).sum()),
                     boot_p_ge0=float((bs >= 0).mean())))
out = pd.DataFrame(rows)
out.to_csv(F / "pooled_25date_ci.csv", index=False)
print(out.round(4).to_string(index=False))
print("\nfor README (delta_vs_flat_pp, CI):")
for r in out.itertuples(index=False):
    print(f"{r.model:18s} MAPE {r.mape:.4f}%  delta {r.delta_vs_flat_pp:+.4f}pp  "
          f"95% [{r.ci_low:+.4f}, {r.ci_high:+.4f}]  wins {r.date_wins}/{r.dates}")
