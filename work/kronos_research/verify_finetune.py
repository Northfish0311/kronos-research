"""Recompute saved fine-tuning scores from frozen data and prediction arrays."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(root):
    out = root / "experiments/head_finetune_20261111"
    protocol = read(root / "protocol.json")
    result = read(out / "results.json")
    training = read(out / "training.json")
    assert sha(out / "head.pt") == result["head_sha256"]
    assert sha(root / "protocol.json") == result["plan"]["protocol_sha256"]
    data = {}
    for asset in ("BTCUSDT", "ETHUSDT"):
        path = root / "data" / (asset + ".csv")
        assert sha(path) == protocol["data_hashes"][asset]
        data[asset] = pd.read_csv(path)
    manifest = {r["window"]: r for r in read(root / "comparison/mini.json")["cache_manifest"]}
    rows = []
    for job in protocol["comparison"]:
        asset = job["asset"]
        if asset not in data:
            continue
        end = job["end"]
        truth = data[asset].close.iloc[end:end + 120].to_numpy(float)
        anchor = float(data[asset].close.iloc[end - 1])
        cache = root / "cache" / manifest[job["id"]]["file"]
        assert sha(cache) == manifest[job["id"]]["sha256"]
        with np.load(cache, allow_pickle=False) as f:
            original = f["paths"][:, :, 3].astype(float).mean(0)
        with np.load(out / (job["id"] + ".npz"), allow_pickle=False) as f:
            tuned = f["paths"][:, :, 3].astype(float).mean(0)
        assert truth.shape == original.shape == tuned.shape == (120,)
        assert np.isfinite(tuned).all() and (truth > 0).all()
        def error(pred):
            return float(100 * np.mean(np.abs(pred - truth) / truth))
        rows.append(dict(asset=asset, date=job["issued_at"], base_mini=error(original),
                         finetuned=error(tuned), flat=error(anchor),
                         base_direction=bool(np.sign(original[-1]-anchor) == np.sign(truth[-1]-anchor)),
                         tuned_direction=bool(np.sign(tuned[-1]-anchor) == np.sign(truth[-1]-anchor))))
    table = pd.DataFrame(rows)
    for key in ("base_mini", "finetuned", "flat", "base_direction", "tuned_direction"):
        expected = result["metrics"]["ALL"][key]
        assert abs(float(table[key].mean()) - expected) < 1e-10, (key, expected)
    # Resample paired dates so the two assets on the same date remain together.
    grouped = table.groupby("date")[["base_mini", "finetuned", "flat"]].mean()
    rng = np.random.default_rng(314159)
    indices = rng.integers(0, len(grouped), size=(10000, len(grouped)))
    intervals = {}
    for baseline in ("base_mini", "flat"):
        diff = (grouped.finetuned - grouped[baseline]).to_numpy()
        intervals[baseline] = dict(delta_pp=float(diff.mean()),
                                   ci95_pp=np.quantile(diff[indices].mean(1), [.025, .975]).tolist())
    report = dict(verified_windows=len(table), distinct_dates=len(grouped), paired_date_bootstrap=intervals,
                  base_validation_cross_entropy=training["base_validation_cross_entropy"],
                  best_trained_validation_cross_entropy=training["best_validation_cross_entropy"],
                  note="Exploratory retrospective evaluation. The unchanged head had lower validation loss.")
    (out / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
