"""Independently reconstruct paper equity by holding periods."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main(root, out):
    result = json.loads((out / 'results.json').read_text(encoding='utf-8'))
    protocol = json.loads((root / 'protocol.json').read_text(encoding='utf-8'))
    signals = pd.read_csv(out / 'signals.csv')
    curves = pd.read_csv(out / 'equity.csv')
    orders = pd.read_csv(out / 'orders.csv')
    fee = result['assumptions']['fee_per_side']
    slip = result['assumptions']['slippage_per_side']
    strategies = ['cash', 'buy_hold', 'momentum', 'kronos_raw', 'kronos_calibrated']
    asset_curves = {}
    max_error = 0.
    for asset in ['BTCUSDT', 'ETHUSDT']:
        path = root / 'data' / (asset + '.csv')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol['data_hashes'][asset]
        data = pd.read_csv(path)
        data.timestamp = pd.to_datetime(data.timestamp, utc=True)
        sig = signals[signals.asset == asset].copy()
        sig.issued_at = pd.to_datetime(sig.issued_at, utc=True)
        sig = sig.sort_values('issued_at')
        for strategy in strategies:
            targets = sig[strategy].astype(bool).to_numpy()
            # Combine consecutive long blocks into a single trade interval.
            edges = np.diff(np.r_[0, targets.astype(int), 0])
            starts, stops = np.where(edges == 1)[0], np.where(edges == -1)[0]
            assert len(starts) == len(stops)
            capital = 1.
            curve = np.ones(len(sig) * 120)
            cursor = 0
            for start, stop in zip(starts, stops):
                i = int(data.index[data.timestamp == sig.iloc[start].issued_at][0])
                length = (stop-start) * 120
                segment = data.iloc[i:i+length]
                offset = int(start * 120)
                curve[cursor:offset] = capital
                units = capital / (float(segment.open.iloc[0]) * (1+slip) * (1+fee))
                curve[offset:offset+length] = units * segment.close.to_numpy(float)
                capital = units * float(segment.close.iloc[-1]) * (1-slip) * (1-fee) if stop == len(sig) else None
                if capital is None:
                    next_i = i + length
                    capital = units * float(data.open.iloc[next_i]) * (1-slip) * (1-fee)
                cursor = offset + length
                if stop == len(sig):
                    curve[-1] = capital
            curve[cursor:] = capital
            asset_curves[asset, strategy] = curve
            expected = result['per_asset'][asset][strategy]
            dd = np.min(np.r_[1., curve] / np.maximum.accumulate(np.r_[1., curve])-1)*100
            max_error = max(max_error, abs((curve[-1]-1)*100-expected['total_return_pct']),
                            abs(dd-expected['max_drawdown_pct']))
            assert len(orders[(orders.asset == asset) & (orders.strategy == strategy)]) == 2*len(starts)
    for strategy in strategies:
        curve = (asset_curves['BTCUSDT', strategy] + asset_curves['ETHUSDT', strategy])/2
        max_error = max(max_error, float(np.max(np.abs(curve-curves[strategy].to_numpy()))))
    assert max_error < 1e-8, max_error
    verification = dict(passed=True, max_absolute_difference=max_error, strategies=len(strategies),
                        assets=2, hours=len(curves), method='Independent contiguous holding-period reconstruction')
    (out / 'verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    main(a.root, a.out)
