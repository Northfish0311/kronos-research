"""Independent forecast-file audit without importing a model or forecast code."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(root):
    root=root.resolve();folder=Path((root/'LATEST_FORECAST.txt').read_text(encoding='utf-8'))
    summary=read(folder/'summary.json');snapshot=read(folder/'snapshot.json');selection=read(root/'selection.json')
    assert summary['selection_sha256']==sha(root/'selection.json')
    assert summary['data_snapshot']==snapshot
    cutoff=pd.Timestamp(snapshot['issued_after_utc'])
    result={}
    for asset,info in summary['assets'].items():
        context=folder/(asset+'_context.csv');rawfile=folder/(asset+'_raw.json')
        assert sha(context)==snapshot['assets'][asset]['context_sha256']
        assert sha(rawfile)==snapshot['assets'][asset]['raw_sha256']
        raw=read(rawfile);assert len(raw)==400
        d=pd.read_csv(context);forecast=pd.read_csv(folder/(asset+'_forecast.csv'))
        expected=pd.date_range(cutoff-pd.Timedelta(hours=400),cutoff,freq='h',inclusive='left')
        assert pd.DatetimeIndex(pd.to_datetime(d.timestamp,utc=True)).equals(expected)
        assert all(r[6]==r[0]+3_600_000-1 and r[6]<int(cutoff.timestamp()*1000) for r in raw)
        assert (d[['open','high','low','close']].to_numpy()>0).all()
        assert (d[['volume','amount']].to_numpy()>=0).all()
        assert (d.high>=d[['open','low','close']].max(axis=1)).all()
        assert (d.low<=d[['open','high','close']].min(axis=1)).all()
        np.testing.assert_allclose(d.close,[float(r[4]) for r in raw],rtol=0,atol=0)
        np.testing.assert_allclose(d.amount,[float(r[7]) for r in raw],rtol=1e-14)
        assert len(forecast)==120
        expected_y=pd.date_range(cutoff,periods=120,freq='h')
        assert pd.DatetimeIndex(pd.to_datetime(forecast.open_time_utc,utc=True)).equals(expected_y)
        assert pd.DatetimeIndex(pd.to_datetime(forecast.close_time_utc,utc=True)).equals(expected_y+pd.Timedelta(hours=1))
        assert forecast.horizon_hours.tolist()==list(range(1,121))
        with np.load(folder/(asset+'_samples.npz'),allow_pickle=False) as f:paths=f['paths'].astype(float)
        assert paths.shape==(64,120,6) and np.isfinite(paths).all()
        last=float(d.close.iloc[-1]);assert last==info['last_close']
        spec=selection['spec'];pool=paths[:,:,3]
        predictions=dict(mean32=pool[:32].mean(0),mean64=pool.mean(0),median64=np.median(pool,axis=0),trimmed64=np.sort(pool,axis=0)[6:-6].mean(0))
        expected_price=last+(predictions[spec['aggregate']]-last)*np.asarray(spec['scale'])+last*spec.get('drift_at_120',0)*np.arange(1,121)/120
        difference=float(np.max(np.abs(expected_price-forecast.forecast_close.to_numpy())))
        # The inference aggregate sums 64 float32 prices. Check the serialized
        # result exactly at its native precision, and separately record the
        # independent float64 arithmetic difference (a few cents for BTC).
        pool32=pool.astype(np.float32)
        aggregates32=dict(mean32=pool32[:32].mean(0),mean64=pool32.mean(0),median64=np.median(pool32,axis=0),trimmed64=np.sort(pool32,axis=0)[6:-6].mean(0))
        native_return=aggregates32[spec['aggregate']]/last-1
        expected_native=last*(1+native_return*np.asarray(spec['scale'])+spec.get('drift_at_120',0)*np.arange(1,121)/120)
        np.testing.assert_allclose(expected_native,forecast.forecast_close,rtol=2e-14,atol=1e-8)
        expected_raw_native=last*(1+(pool32.mean(0)/last-1))
        np.testing.assert_array_equal(expected_raw_native,forecast.raw_mean64.to_numpy(dtype=np.float32))
        np.testing.assert_allclose(expected_price,forecast.forecast_close,rtol=1e-6,atol=.002)
        raw_double_difference=float(np.max(np.abs(pool.mean(0)-forecast.raw_mean64.to_numpy())))
        for h,point in info['points'].items():
            row=forecast.iloc[int(h)-1]
            assert abs(row.forecast_close-point['forecast'])<1e-7
            assert abs((row.forecast_close/last-1)*100-point['change_pct'])<1e-9
        invalid=((paths[:,:,1]<paths[:,:,[0,2,3]].max(2))|(paths[:,:,2]>paths[:,:,[0,1,3]].min(2)))
        result[asset]=dict(closed_context_bars=400,forecast_steps=120,last_close=last,
                          max_independent_price_difference=difference,max_raw_float64_difference=raw_double_difference,
                          native_float32_arithmetic_matches=True,generated_ohlc_invalid_bars=int(invalid.sum()),
                          sample_bars=int(invalid.size),reported_columns='close statistics only')
    output=dict(passed=True,anchor_utc=str(cutoff),anchor_beijing=str(cutoff.tz_convert('Asia/Shanghai')),
                forecast_end_utc=str(cutoff+pd.Timedelta(hours=120)),assets=result,
                summary_sha256=sha(folder/'summary.json'),selection_sha256=sha(root/'selection.json'))
    (folder/'verification.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
