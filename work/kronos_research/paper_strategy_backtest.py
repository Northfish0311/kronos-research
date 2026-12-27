"""Long-only paper backtest on frozen Kronos windows and closed spot candles.

Run with the existing Kronos Python environment. No exchange access is used.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEE = 0.001
SLIPPAGE = 0.0005
THRESHOLD = 0.005
STRATEGIES = ("cash", "buy_hold", "momentum", "kronos_raw", "kronos_calibrated")
ASSETS = ("BTCUSDT", "ETHUSDT")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def simulate(frame, targets):
    """Targets are decided before the corresponding 120-hour block opens."""
    cash, units = 1.0, 0.0
    equity, trades = [], []
    for block, target in targets:
        for n, row in enumerate(block.itertuples(index=False)):
            if n == 0 and target and units == 0:
                price = float(row.open) * (1 + SLIPPAGE)
                units = cash / (price * (1 + FEE))
                fee = units * price * FEE
                trades.append(dict(time=str(row.timestamp), side="buy", price=price, units=units, fee=fee))
                cash = 0.0
            elif n == 0 and not target and units > 0:
                price = float(row.open) * (1 - SLIPPAGE)
                fee = units * price * FEE
                trades.append(dict(time=str(row.timestamp), side="sell", price=price, units=units, fee=fee))
                cash = units * price - fee
                units = 0.0
            equity.append(cash + units * float(row.close))
    if units:
        row = targets[-1][0].iloc[-1]
        price = float(row.close) * (1 - SLIPPAGE)
        fee = units * price * FEE
        trades.append(dict(time=str(row.timestamp + pd.Timedelta(hours=1)), side="sell", price=price,
                           units=units, fee=fee))
        equity[-1] = units * price - fee
    return np.array(equity), trades


def stats(equity):
    values = np.r_[1.0, equity]
    peaks = np.maximum.accumulate(values)
    return dict(total_return_pct=float((values[-1] - 1) * 100),
                max_drawdown_pct=float(np.min(values / peaks - 1) * 100))


def main(root, out):
    out.mkdir(parents=True, exist_ok=False)
    protocol = read(root / "protocol.json")
    selected = read(root / "selection.json")
    assert sha(root / "selection.json") == read(root / "test_results.json")["selection_sha256"]
    spec = selected["spec"]
    assert spec["aggregate"] == "mean64" and len(spec["scale"]) == 120
    cache = {}
    for path in (root / "cache").glob("*.npz"):
        with np.load(path, allow_pickle=False) as f:
            m = json.loads(str(f["metadata"]))
            if m.get("samples") == 64 and m.get("engine", {}).get("model") == "Kronos-mini":
                key = (m["asset"], m["end"])
                if key in cache:
                    raise ValueError("Duplicate prediction cache")
                cache[key] = (path, m)
    signals, all_equity, all_trades, per_asset = [], {}, [], {}
    for asset in ASSETS:
        path = root / "data" / (asset + ".csv")
        assert sha(path) == protocol["data_hashes"][asset]
        data = pd.read_csv(path)
        data["timestamp"] = pd.to_datetime(data.timestamp, utc=True)
        assert data.timestamp.diff().dropna().eq(pd.Timedelta(hours=1)).all()
        assert (data[["open", "close"]] > 0).all().all()
        jobs = sorted((j for j in protocol["windows"] if j["asset"] == asset and j["split"] == "test"),
                      key=lambda j: j["end"])
        assert len(jobs) == 18
        assert all(b["end"] - a["end"] == 120 for a, b in zip(jobs, jobs[1:]))
        blocks = {s: [] for s in STRATEGIES}
        times = []
        for job in jobs:
            end = job["end"]
            path, meta = cache[(asset, end)]
            assert meta["data_sha256"] == protocol["data_hashes"][asset]
            assert meta["lookback"] == 400 and meta["horizon"] == 120
            with np.load(path, allow_pickle=False) as f:
                paths = f["paths"][:, :, 3].astype(float)
            assert paths.shape == (64, 120) and np.isfinite(paths).all()
            anchor = float(data.close.iloc[end - 1])
            raw = paths.mean(axis=0) / anchor - 1
            raw_return = float(raw[-1])
            calibrated = float(raw[-1] * spec["scale"][-1] + spec.get("drift_at_120", 0.))
            momentum = float(anchor / data.close.iloc[end - 121] - 1)
            block = data.iloc[end:end + 120].copy()
            assert len(block) == 120 and block.timestamp.iloc[0] == pd.Timestamp(job["issued_at"])
            targets = dict(cash=False, buy_hold=True, momentum=momentum > THRESHOLD,
                           kronos_raw=raw_return > THRESHOLD, kronos_calibrated=calibrated > THRESHOLD)
            signals.append(dict(asset=asset, issued_at=job["issued_at"], anchor=anchor,
                                momentum_return=momentum, raw_return=raw_return,
                                calibrated_return=calibrated, cache_sha256=sha(path), **targets))
            times.extend(block.timestamp.tolist())
            for strategy in STRATEGIES:
                blocks[strategy].append((block, targets[strategy]))
        per_asset[asset] = {}
        for strategy in STRATEGIES:
            curve, trades = simulate(data, blocks[strategy])
            all_equity[(asset, strategy)] = curve
            all_trades.extend(dict(asset=asset, strategy=strategy, **t) for t in trades)
            per_asset[asset][strategy] = dict(**stats(curve), orders=len(trades))
    # Both sleeves start with half of initial capital and compound independently.
    portfolio = {s: (all_equity[(ASSETS[0], s)] + all_equity[(ASSETS[1], s)]) / 2 for s in STRATEGIES}
    result = dict(assumptions=dict(fee_per_side=FEE, slippage_per_side=SLIPPAGE,
                                   threshold=THRESHOLD, horizon_hours=120, long_only=True,
                                   initial_allocation="50% each, independent sleeves, no rebalancing"),
                  protocol_sha256=sha(root / "protocol.json"), selection_sha256=sha(root / "selection.json"),
                  script_sha256=sha(Path(__file__)), per_asset=per_asset,
                  portfolio={s: dict(**stats(c), orders=sum(per_asset[a][s]["orders"] for a in ASSETS))
                             for s, c in portfolio.items()},
                  start=str(times[0]), end_exclusive=str(times[-1] + pd.Timedelta(hours=1)),
                  note="Exploratory retrospective simulation. Test windows were previously inspected.")
    write(out / "results.json", result)
    pd.DataFrame(signals).to_csv(out / "signals.csv", index=False)
    pd.DataFrame(all_trades).to_csv(out / "orders.csv", index=False)
    pd.DataFrame(dict(timestamp=times, **portfolio)).to_csv(out / "equity.csv", index=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.out)
