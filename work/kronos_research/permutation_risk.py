# -*- coding: utf-8 -*-
"""Permutation test for the 15_risk vol_cap sizing rule.

Null: the dates that carry the signal/weight block are exchangeable among the phase's dates.

 (a) weight-block permutation: permute the whole per-date (BTC, ETH) vol_cap weight vector
     across dates (keeps the multiset of exposures, tests timing).
 (b) signal permutation: shuffle the `high` flag within each asset across dates
     (keeps per-asset signal counts); weights recomputed with each date's own rv120.

Statistic: compounded net return over the phase (same accounting as series_15_risk.portfolio).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work/kronos_research"))
from series_15_risk import inputs, SCALE  # noqa: E402

ASSETS = ["BTCUSDT", "ETHUSDT"]
B = 20000
SEED = 20261229
DEST = ROOT / "outputs/kronos-series-20261227/15_risk/permutation.json"


def main():
    table, paths = inputs()
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED, "draws": B, "statistic": "compounded net return (%) over the phase",
           "phases": {}}
    for phase in ["early", "recent"]:
        d = table[table.phase == phase]
        dates = sorted(d.issued_at.unique())
        W = np.zeros((len(dates), 2)); RV = np.zeros((len(dates), 2)); H = np.zeros((len(dates), 2), bool)
        R = np.zeros((len(dates), 2))
        for i, t in enumerate(dates):
            for j, a in enumerate(ASSETS):
                row = d[(d.issued_at == t) & (d.asset == a)].iloc[0]
                W[i, j] = row.vol_cap; RV[i, j] = row.rv120; H[i, j] = bool(row.high)
                R[i, j] = paths[row.name, -1]
        actual = float((np.prod(1 + (W * R).sum(1)) - 1) * 100)

        # (a) weight blocks permuted across dates
        block = np.empty(B)
        for b in range(B):
            perm = rng.permutation(len(dates))
            block[b] = (np.prod(1 + (W[perm] * R).sum(1)) - 1) * 100
        # (b) high flags shuffled within each asset column
        sig = np.empty(B)
        for b in range(B):
            Hp = H.copy()
            for j in range(2):
                Hp[:, j] = rng.permutation(H[:, j])
            Wp = 0.5 * Hp * SCALE / np.maximum(SCALE, RV)
            sig[b] = (np.prod(1 + (Wp * R).sum(1)) - 1) * 100

        out["phases"][phase] = {
            "dates": len(dates),
            "actual_cum_pct": actual,
            "mean_total_weight": float((W * H).sum() / max(H.sum(), 1)) if False else float(W.sum() / H.sum()),
            "block_perm": {"median": float(np.median(block)), "mean": float(block.mean()),
                           "q025": float(np.percentile(block, 2.5)), "q975": float(np.percentile(block, 97.5)),
                           "p_ge_actual": float(np.mean(block >= actual)),
                           "frac_positive": float((block > 0).mean())},
            "signal_perm": {"median": float(np.median(sig)), "mean": float(sig.mean()),
                            "q025": float(np.percentile(sig, 2.5)), "q975": float(np.percentile(sig, 97.5)),
                            "p_ge_actual": float(np.mean(sig >= actual)),
                            "frac_positive": float((sig > 0).mean())},
        }
        # sanity: actual should equal the saved score for the ALL vol_cap row
        sc = pd.read_csv(ROOT / "outputs/kronos-series-20261227/15_risk/scores.csv")
        saved = float(sc[(sc.phase == phase) & (sc.asset == "ALL") & (sc.rule == "vol_cap")].cumulative_pct.iloc[0])
        assert abs(actual - saved) < 1e-8, (phase, actual, saved)
        print(phase, "actual %.4f%%" % actual,
              "| block p=%.3f median=%.3f" % (np.mean(block >= actual), np.median(block)),
              "| signal p=%.3f median=%.3f" % (np.mean(sig >= actual), np.median(sig)),
              flush=True)

    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", DEST)


if __name__ == "__main__":
    main()
