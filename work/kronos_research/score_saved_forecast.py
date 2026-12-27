"""Score an immutable forecast against subsequently closed, verified H1 data.

Only matching close times are scored. A forecast that has not reached 120 hours
is explicitly partial. No model, parameters, or saved predictions are changed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def score(previous, current):
    previous, current = previous.resolve(), current.resolve()
    old, new = read(previous/'summary.json'), read(current/'summary.json')
    for folder in [previous, current]:
        check = read(folder/'verification.json')
        if not check['passed'] or check['summary_sha256'] != sha(folder/'summary.json'):
            raise ValueError('Forecast verification is missing or stale')
    anchor = pd.Timestamp(old['data_snapshot']['issued_after_utc'])
    cutoff = pd.Timestamp(new['data_snapshot']['issued_after_utc'])
    target_end = anchor + pd.Timedelta(hours=120)
    observed_end = min(cutoff, target_end)
    expected = pd.date_range(anchor+pd.Timedelta(hours=1), observed_end, freq='h')
    if not len(expected):
        raise ValueError('No later closed hours to score')
    output = current/('prior_' + previous.name)
    if output.exists():
        raise FileExistsError('Saved score is immutable: ' + str(output))
    result = dict(previous_forecast=str(previous), actual_snapshot=str(current),
                  previous_summary_sha256=sha(previous/'summary.json'),
                  actual_summary_sha256=sha(current/'summary.json'),
                  anchor_beijing=str(anchor.tz_convert('Asia/Shanghai')),
                  observed_through_beijing=str(observed_end.tz_convert('Asia/Shanghai')),
                  target_end_beijing=str(target_end.tz_convert('Asia/Shanghai')),
                  observed_hours=len(expected), total_horizon_hours=120,
                  remaining_hours=120-len(expected), complete=len(expected)==120,
                  note='One forecast origin; partial until complete=True. No parameter fitting.', assets={})
    aligned = {}
    for asset in ['ETHUSDT', 'BTCUSDT']:
        context = current/(asset+'_context.csv')
        if sha(context) != new['data_snapshot']['assets'][asset]['context_sha256']:
            raise ValueError('Actual data snapshot changed')
        actual = pd.read_csv(context)
        actual['close_time_utc'] = pd.to_datetime(actual.timestamp, utc=True)+pd.Timedelta(hours=1)
        actual = actual.set_index('close_time_utc')
        if actual.index.has_duplicates or not expected.isin(actual.index).all():
            raise ValueError('Actual data does not cover every elapsed forecast hour')
        last = float(old['assets'][asset]['last_close'])
        if anchor in actual.index and not np.isclose(float(actual.loc[anchor, 'close']), last, rtol=0, atol=1e-8):
            raise ValueError('Anchor price differs between snapshots')
        forecast_path = previous/(asset+'_forecast.csv')
        predictions = pd.read_csv(forecast_path)
        predictions['close_time_utc'] = pd.to_datetime(predictions.close_time_utc, utc=True)
        predictions = predictions.set_index('close_time_utc')
        full_times = pd.date_range(anchor+pd.Timedelta(hours=1), periods=120, freq='h')
        if not predictions.index.equals(full_times):
            raise ValueError('Saved forecast has missing or shifted timestamps')
        np.testing.assert_allclose(predictions.flat_baseline, last, rtol=0, atol=1e-8)
        for h, point in old['assets'][asset]['points'].items():
            if abs(predictions.iloc[int(h)-1].forecast_close-point['forecast']) > 1e-7:
                raise ValueError('Saved forecast differs from published points')
        merged = predictions.loc[expected, ['horizon_hours','forecast_close','raw_mean64','flat_baseline']].copy()
        merged['actual_close'] = actual.loc[expected, 'close']
        values = merged.to_numpy(float)
        if not np.isfinite(values).all() or (merged.actual_close <= 0).any():
            raise ValueError('Invalid scored prices')
        metrics = {}
        for name in ['forecast_close','raw_mean64','flat_baseline']:
            ape = np.abs(merged[name].to_numpy()/merged.actual_close.to_numpy()-1)*100
            metrics[name] = dict(path_mape_pct=float(ape.mean()), endpoint_ape_pct=float(ape[-1]))
        end = merged.iloc[-1]
        result['assets'][asset] = dict(anchor_price=last, actual_price=float(end.actual_close),
            predicted_price_same_hour=float(end.forecast_close),
            actual_change_pct=float((end.actual_close/last-1)*100),
            predicted_change_pct_same_hour=float((end.forecast_close/last-1)*100),
            same_hour_direction_correct=bool(np.sign(end.actual_close-last)==np.sign(end.forecast_close-last)),
            metrics=metrics, forecast_csv_sha256=sha(forecast_path), actual_context_sha256=sha(context))
        aligned[asset] = merged
    output.mkdir()
    for asset, merged in aligned.items():
        merged.to_csv(output/(asset+'_aligned.csv'), index_label='close_time_utc')
    (output/'score.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# 已发布预测与真实行情核对', '',
        f'原预测锚点为北京时间 {result["anchor_beijing"]}，核对截至 {result["observed_through_beijing"]}。', '',
        f'已观察 **{len(expected)}/120 小时**。'+('已到期。' if result['complete'] else f'尚有 {120-len(expected)} 小时未收盘，五天终点为 {result["target_end_beijing"]}。'), '',
        '下表预测与实际价格严格对应同一个收盘时刻。', '',
        '| 品种 | 原锚点 | 同时刻原预测 | 同时刻实际 | 原预测变化 | 实际变化 | 已观察路径 MAPE | 平价基线 MAPE |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for asset, item in result['assets'].items():
        lines.append(f'| {asset} | {item["anchor_price"]:,.2f} | {item["predicted_price_same_hour"]:,.2f} | {item["actual_price"]:,.2f} | {item["predicted_change_pct_same_hour"]:+.2f}% | {item["actual_change_pct"]:+.2f}% | {item["metrics"]["forecast_close"]["path_mape_pct"]:.3f}% | {item["metrics"]["flat_baseline"]["path_mape_pct"]:.3f}% |')
    lines += ['', '这是同一预测起点下两个品种的一次实盘行情核对，不能当作多个独立窗口的准确率统计。仅评价已观察时段，未修改模型、参数或旧预测。', '',
              '[完整指标及来源哈希](score.json)']
    (output/'score.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('SAVED', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--actual', type=Path, required=True)
    args = parser.parse_args()
    score(args.previous, args.actual)
